"""Turning token counts into money, and keeping count.

Prices are data (pricing.toml, plus the user's own), never code. A model with
no price, or a kind of token with no published rate, gives a cost of "unknown"
rather than a guess: a cost tracker that's confidently wrong is worse than
none.
"""

from __future__ import annotations

import logging
import os
import re
import tomllib
from contextlib import aclosing
from dataclasses import dataclass, field, fields
from importlib import resources
from pathlib import Path
from typing import AsyncIterator, Mapping

from golem.messages import MessageStop, Request, StreamEvent, Usage, UsageUpdate
from golem.providers.base import Provider

log = logging.getLogger(__name__)

PER = 1_000_000  # prices are per million tokens
KINDS = ("input", "output", "cache_read", "cache_write")
_DATED = re.compile(r"-(\d{4}-\d{2}-\d{2}|\d{8})$")  # gpt-5-2025-08-07, claude-x-20251001


class PricingError(ValueError):
    pass


@dataclass(frozen=True)
class Rates:
    input: float | None = None
    output: float | None = None
    cache_read: float | None = None
    cache_write: float | None = None


@dataclass(frozen=True)
class Price:
    standard: Rates
    long_context: Rates | None = None
    above: int | None = None  # prompt size beyond which long_context rates apply

    def rates_for(self, usage: Usage) -> Rates:
        prompt = usage.input_tokens + usage.cache_read_tokens + usage.cache_write_tokens
        if self.long_context and self.above is not None and prompt > self.above:
            return self.long_context
        return self.standard


def _tokens(usage: Usage, kind: str) -> int:
    return getattr(usage, "input_tokens" if kind == "input" else f"{kind}_tokens")


@dataclass(frozen=True)
class Cost:
    """Dollars by kind of token. None for a kind that was used but has no price."""

    input: float | None = 0.0
    output: float | None = 0.0
    cache_read: float | None = 0.0
    cache_write: float | None = 0.0

    @property
    def total(self) -> float | None:
        parts = [getattr(self, k) for k in KINDS]
        return None if any(p is None for p in parts) else sum(parts)

    def __add__(self, other: Cost) -> Cost:
        def add(a: float | None, b: float | None) -> float | None:
            return None if a is None or b is None else a + b

        return Cost(*(add(getattr(self, k), getattr(other, k)) for k in KINDS))


def cost_of(price: Price, usage: Usage) -> Cost:
    rates = price.rates_for(usage)
    values = {}
    for kind in KINDS:
        n = _tokens(usage, kind)
        rate = getattr(rates, kind)
        values[kind] = 0.0 if n == 0 else (None if rate is None else n * rate / PER)
    return Cost(**values)


def _parse_price(name: str, data: Mapping) -> Price:
    known = {f.name for f in fields(Rates)}

    def rates(table: Mapping, where: str) -> Rates:
        values = {}
        for k, v in table.items():
            if k in ("long_context", "above"):
                continue
            if k not in known:
                raise PricingError(f"{where}: unknown field {k!r} (expected {', '.join(KINDS)})")
            if not isinstance(v, (int, float)) or isinstance(v, bool) or v < 0:
                raise PricingError(f"{where}: {k} should be a non-negative number")
            values[k] = float(v)
        return Rates(**values)

    standard = rates(data, name)
    long = data.get("long_context")
    if long is None:
        return Price(standard)
    if not isinstance(long.get("above"), int):
        raise PricingError(f"{name}.long_context: needs `above`, a whole number of tokens")
    # Rates not given for long prompts keep their standard value.
    merged = {**{k: v for k, v in vars(standard).items() if v is not None}, **vars(rates(long, f"{name}.long_context"))}
    merged = {k: v for k, v in merged.items() if v is not None}
    return Price(standard, Rates(**merged), long["above"])


class PriceTable:
    def __init__(self, prices: dict[str, dict[str, Price]] | None = None):
        self.prices = prices or {}

    @classmethod
    def load(cls, *extra: Path) -> PriceTable:
        """The packaged table, with each file in `extra` (if it exists) merged over it, model by model."""
        sources = [("pricing.toml (built in)", resources.files("golem").joinpath("pricing.toml").read_text("utf-8"))]
        sources += [(str(p), p.read_text("utf-8")) for p in extra if p.is_file()]
        prices: dict[str, dict[str, Price]] = {}
        for where, text in sources:
            try:
                data = tomllib.loads(text)
            except tomllib.TOMLDecodeError as e:
                raise PricingError(f"{where}: {e}") from e
            for provider, models in data.items():
                if not isinstance(models, dict):
                    raise PricingError(f"{where}: [{provider}] should be a table of models")
                for model, price in models.items():
                    prices.setdefault(provider, {})[model] = _parse_price(f"{where}: {provider}.{model}", price)
        return cls(prices)

    def find(self, provider: str, *models: str) -> Price | None:
        """The price for the first of `models` we know, also trying each without a date suffix."""
        table = self.prices.get(provider, {})
        for model in models:
            for candidate in (model, _DATED.sub("", model)):
                if candidate in table:
                    return table[candidate]
        return None


def user_pricing_path(env: Mapping[str, str] = os.environ) -> Path:
    base = env.get("XDG_CONFIG_HOME") or str(Path(env.get("HOME", "~")).expanduser() / ".config")
    return Path(base) / "golem" / "pricing.toml"


# --- keeping count ---------------------------------------------------------------


@dataclass
class Line:
    """Everything spent on one model."""

    calls: int = 0
    incomplete: int = 0  # calls that failed or were cancelled after usage was reported
    usage: Usage = field(default_factory=Usage)
    cost: Cost = field(default_factory=Cost)

    @property
    def cache_hit_rate(self) -> float | None:
        """The share of prompt tokens read from the cache."""
        return cache_hit_rate(self.usage)


def cache_hit_rate(usage: Usage) -> float | None:
    prompt = usage.input_tokens + usage.cache_read_tokens + usage.cache_write_tokens
    return usage.cache_read_tokens / prompt if prompt else None


# Below this a prompt may simply be too short to cache (the minimum varies by
# model, up to 4,096 tokens), so no hits is no evidence of a problem.
CACHEABLE = 4096


@dataclass
class Meter:
    """Session-wide spend, by model. Feed it every model call's usage via MeteredProvider."""

    prices: PriceTable
    lines: dict[tuple[str, str], Line] = field(default_factory=dict)
    _warned: set[tuple[str, str]] = field(default_factory=set)
    warnings: list[str] = field(default_factory=list)  # for the UI to show, then clear

    def record(self, provider: str, model: str, usage: Usage, *, served_as: str = "", complete: bool = True) -> Cost:
        price = self.prices.find(provider, model, served_as) if served_as else self.prices.find(provider, model)
        if price is None:
            cost = Cost(*(None if _tokens(usage, k) else 0.0 for k in KINDS))
            self._warn(provider, model, f"No price for {provider} model {model!r}: tokens are counted, cost isn't. "
                       f"Add it to {user_pricing_path()} to fix that.")
        else:
            cost = cost_of(price, usage)
            if cost.total is None:
                missing = [k for k in KINDS if getattr(cost, k) is None]
                self._warn(provider, model, f"{provider} model {model!r} has no published rate for "
                           f"{', '.join(k.replace('_', ' ') for k in missing)} tokens; that part isn't costed.")
        line = self.lines.setdefault((provider, model), Line())
        line.calls += 1
        line.incomplete += 0 if complete else 1
        line.usage += usage
        line.cost += cost
        self._check_caching(provider, model, line)
        return cost

    def _check_caching(self, provider: str, model: str, line: Line) -> None:
        """Prompt caching fails silently: the only symptom is cache reads that never come."""
        u = line.usage
        prompt = u.input_tokens + u.cache_read_tokens + u.cache_write_tokens
        if line.calls >= 3 and u.cache_read_tokens == 0 and prompt / line.calls >= CACHEABLE:
            self._warn(provider, f"{model}#cache", f"{line.calls} calls to {model} and no prompt cache hits yet. "
                       "Something in the prompt prefix may be changing between requests.")

    def _warn(self, provider: str, model: str, message: str) -> None:
        if (provider, model) not in self._warned:
            self._warned.add((provider, model))
            self.warnings.append(message)
            log.warning(message)

    def take_warnings(self) -> list[str]:
        out, self.warnings = self.warnings, []
        return out

    @property
    def usage(self) -> Usage:
        return sum((line.usage for line in self.lines.values()), Usage())

    @property
    def cost(self) -> Cost:
        return sum((line.cost for line in self.lines.values()), Cost())

    def snapshot(self) -> tuple[Usage, Cost]:
        return self.usage, self.cost


class MeteredProvider:
    """Records each call's usage, including calls that fail or are cancelled part-way.

    Goes inside RetryingProvider, so every attempt is counted: a retried call
    may well have been billed for the attempt that failed.
    """

    def __init__(self, inner: Provider, meter: Meter):
        self.inner = inner
        self.meter = meter
        self.name = inner.name

    async def stream(self, request: Request) -> AsyncIterator[StreamEvent]:
        latest: UsageUpdate | None = None
        finished = False
        try:
            async with aclosing(self.inner.stream(request)) as events:
                async for event in events:
                    if isinstance(event, UsageUpdate):
                        latest = event  # cumulative, so the last one is the total so far
                        continue
                    if isinstance(event, MessageStop):
                        finished = True
                        r = event.response
                        self.meter.record(self.name, request.model, r.usage, served_as=r.model)
                    yield event
        finally:
            # Failed, cancelled or abandoned after usage was reported: still spent.
            if not finished and latest is not None:
                self.meter.record(self.name, request.model, latest.usage, served_as=latest.model, complete=False)


def format_dollars(amount: float | None) -> str:
    if amount is None:
        return "unknown"
    if amount == 0:
        return "$0.00"
    if amount < 0.01:
        return f"${amount:.4f}"
    return f"${amount:.2f}"

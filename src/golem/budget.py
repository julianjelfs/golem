"""Limits on what a run (one prompt) or a session may spend, in tokens and in money.

"Fix the tests" should not quietly cost twenty quid.

Spend is read from the Meter, so it includes everything billed: failed and
cancelled calls, retries, and the summaries context management asks for.

Tokens are counted as the model's own task budgets count them: what it reads
for the first time (input and cache writes) and what it writes (output).
Cache reads are left out: they're the same history read again on every call,
which would make a token budget mostly a measure of how long the history is.
Money covers everything, cache reads included, at their price.

Checks happen before each model call, never during one, so a run is never cut
off mid-response or between a tool call and its result: the history stays
valid and the session can be resumed. A call can take spending past the limit;
the next one doesn't happen. At `warn_at` (80%) the model is told, so it can
wrap up rather than be stopped mid-task.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from golem.messages import Usage
from golem.pricing import Meter, format_dollars
from golem.window import format_tokens

WARN_AT = 0.8


class BudgetError(ValueError):
    pass


@dataclass(frozen=True)
class Limits:
    tokens: int | None = None
    dollars: float | None = None

    def __bool__(self) -> bool:
        return self.tokens is not None or self.dollars is not None

    def describe(self) -> str:
        parts = []
        if self.dollars is not None:
            parts.append(format_dollars(self.dollars))
        if self.tokens is not None:
            parts.append(f"{format_tokens(self.tokens)} tokens")
        return " or ".join(parts) or "none"


def parse_amount(text: str) -> tuple[str, float]:
    """`$2`, `2.50$`, `2usd` are dollars; `200k`, `1.5M`, `50000` are tokens."""
    s = text.strip().lower().replace(",", "").replace("_", "")
    if m := re.fullmatch(r"\$\s*(\d+(?:\.\d+)?)|(\d+(?:\.\d+)?)\s*(?:\$|usd|dollars?)", s):
        return "dollars", float(m[1] or m[2])
    if m := re.fullmatch(r"(\d+(?:\.\d+)?)\s*([km]?)(?:\s*tokens?)?", s):
        value = float(m[1]) * {"": 1, "k": 1_000, "m": 1_000_000}[m[2]]
        return "tokens", float(int(value))
    raise BudgetError(f"Can't read {text!r} as a budget: use dollars like $2 or tokens like 200k")


def limits_from(dollars: float | None, tokens: int | None, flag: str | None = None) -> Limits:
    """Config values, with a command-line amount (either unit) overriding its own unit."""
    if flag:
        unit, value = parse_amount(flag)
        if unit == "dollars":
            dollars = value
        else:
            tokens = int(value)
    return Limits(tokens=tokens, dollars=dollars)


def counted_tokens(usage: Usage) -> int:
    return usage.input_tokens + usage.cache_write_tokens + usage.output_tokens


@dataclass(frozen=True)
class Spent:
    tokens: int
    dollars: float | None  # None: something was used that has no price

    def __sub__(self, other: Spent) -> Spent:
        dollars = None if self.dollars is None or other.dollars is None else self.dollars - other.dollars
        return Spent(self.tokens - other.tokens, dollars)


@dataclass(frozen=True)
class BudgetEvent:
    """Something for the UI to say: approaching a limit, at one, or unable to enforce one."""

    level: str  # warn | stop | unenforceable
    message: str


@dataclass
class BudgetGuard:
    meter: Meter
    run: Limits = field(default_factory=Limits)
    session: Limits = field(default_factory=Limits)
    warn_at: float = WARN_AT
    task_budget: bool = False  # also tell Anthropic models the run's token budget (task budgets beta)
    _run_start: Spent | None = field(default=None, repr=False)
    _warned: set[str] = field(default_factory=set, repr=False)  # per run
    _unenforceable_said: bool = field(default=False, repr=False)

    def spent(self) -> Spent:
        return Spent(counted_tokens(self.meter.usage), self.meter.cost.total)

    def start_run(self) -> None:
        self._run_start = self.spent()
        self._warned = set()

    def task_budget_tokens(self) -> int | None:
        """The run's token budget, for the API to pace the model by. Its minimum is 20,000."""
        if not self.task_budget or self.run.tokens is None:
            return None
        return max(self.run.tokens, 20_000)

    def check(self) -> list[BudgetEvent]:
        """Before a model call. A `stop` event means: don't make it."""
        now = self.spent()
        run = now - (self._run_start or Spent(0, 0.0))
        events: list[BudgetEvent] = []
        for scope, limits, spent in (("run", self.run, run), ("session", self.session, now)):
            for unit, limit, used in (("dollars", limits.dollars, spent.dollars), ("tokens", limits.tokens, spent.tokens)):
                if limit is None:
                    continue
                if used is None:  # money limit, but a model with no price
                    if not self._unenforceable_said:
                        self._unenforceable_said = True
                        events.append(BudgetEvent("unenforceable",
                            f"The {scope} budget of {format_dollars(limit)} can't be enforced: a model in use has no "
                            "price. Set a token budget too, or add the price to ~/.config/golem/pricing.toml."))
                    continue
                shown = format_dollars(used) if unit == "dollars" else f"{format_tokens(used)} tokens"
                cap = format_dollars(limit) if unit == "dollars" else f"{format_tokens(limit)} tokens"
                if used >= limit:
                    return [BudgetEvent("stop", f"Stopped: {_name(scope)} of {cap} is spent ({shown}). {_after_stop(scope)}")]
                key = f"{scope}-{unit}"
                if used >= limit * self.warn_at and key not in self._warned:
                    self._warned.add(key)
                    events.append(BudgetEvent("warn", f"{shown} of {_name(scope)} of {cap} spent."))
        return events


def _name(scope: str) -> str:
    return "this prompt's budget" if scope == "run" else "the session budget"


def _after_stop(scope: str) -> str:
    if scope == "run":
        return "The conversation is intact: another prompt (say, 'carry on') continues it with a fresh budget."
    return "The conversation is intact: raise the limit (/budget session AMOUNT, or --session-budget) to continue."


NOTE = ("[golem: {detail} When the budget runs out you'll be stopped before your next request, mid-task "
        "if need be. Finish the step you're on, then stop and tell the user where things stand and what's "
        "left to do. Don't start anything new.]")


def note_for_model(event: BudgetEvent) -> str:
    return NOTE.format(detail=event.message)

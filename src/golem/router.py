"""Roles, and falling back from one model to another.

Not every call needs the biggest model. golem's calls each have a role:

    main       the conversation
    fast       quick, cheap work (the default for summarise)
    summarise  summaries when the context window fills up

Each role is a chain: the model to use, then the ones to fall back to, as
"provider:model" (or just "model", on the configured provider):

    [roles]
    main = ["anthropic:claude-opus-5-5", "anthropic:claude-sonnet-5-5", "openai:gpt-6.2-sol"]
    fast = ["anthropic:claude-haiku-5-5"]

    RoutedProvider(chain) -> for each target: RetryingProvider(Metered(RateLimited(raw)))

A call goes to the first model in the chain that isn't benched. It falls back
to the next when the model:

- can't be used at all (401/403: a bad key; 404: no such model, or no access;
  no API key configured). Benched for the session.
- is overloaded (529, 503): straight away, rather than after minutes of
  retries, since there's somewhere else to go. Benched for `cooldown`.
- keeps failing (5xx, 429, network errors) once its own retries give up.
  Benched for `cooldown`.
- refuses. Benched for `cooldown`: the same conversation would likely be
  refused again.

A 400 doesn't fall back: the request is wrong, and would be wrong anywhere.

Switching models mid-conversation has costs, so every switch is announced
(ModelSwitch), including the switch back once the primary's bench ends:

- The prompt cache is per model: the first call on the new one pays full
  price for the whole conversation.
- Provider-specific blocks don't travel. Another provider's adapter drops
  them anyway (Opaque); between models of one provider, golem drops the
  thinking blocks the new model didn't write, since they're signed by the
  model that did.
- If the primary had started answering before it failed or refused, that
  output is withdrawn (StreamReset) and the fallback answers from scratch.

No cleverer routing (by difficulty, by learned cost) until the eval set says
it would help: the difference has to be measurable to be worth the surprise.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import AsyncIterator, Callable
from contextlib import aclosing
from dataclasses import dataclass, replace

import httpx

from golem.credentials import CredentialError
from golem.messages import (
    MessageStop,
    ModelSwitch,
    Opaque,
    RateLimitInfo,
    Request,
    Retrying,
    StopReason,
    StreamEvent,
    StreamReset,
    UsageUpdate,
    Waiting,
)
from golem.providers.base import Provider, ProviderError

log = logging.getLogger("golem.router")

THINKING = ("thinking", "redacted_thinking", "reasoning")  # Anthropic's; OpenAI Responses' reasoning items
FOREVER = math.inf


@dataclass(frozen=True)
class Target:
    provider: str
    model: str

    def __str__(self) -> str:
        return f"{self.provider}:{self.model}"


def parse_target(text: str, default_provider: str) -> Target:
    provider, sep, model = text.strip().partition(":")
    if not sep:
        return Target(default_provider, provider)
    if not provider or not model:
        raise ValueError(f"{text!r}: expected provider:model, or a model")
    return Target(provider, model)


def is_overloaded(error: BaseException) -> bool:
    return isinstance(error, ProviderError) and (
        error.status in (503, 529) or "overloaded" in (error.body or "").lower())


def fallback_reason(error: BaseException) -> tuple[str, float] | None:
    """Why to fall back from this failure, and for how long to bench the model; None: don't."""
    if isinstance(error, CredentialError):
        return "no API key", FOREVER
    if isinstance(error, ProviderError):
        if error.status in (401, 403):
            return f"refused our credentials ({error.status})", FOREVER
        if error.status == 404:
            return "not found, or no access (404)", FOREVER
        if is_overloaded(error):
            return "overloaded", 1.0
        if error.status == 429:
            return "rate limited", 1.0
        if error.status >= 500 or error.status == 0:
            return f"failing ({error.status or 'stream cut off'})", 1.0
        return None
    if isinstance(error, httpx.TransportError):
        return f"unreachable ({type(error).__name__})", 1.0
    return None


class RoutedProvider:
    """A role's chain of models, as one provider."""

    def __init__(self, role: str, chain: list[Target], connect: Callable[[Target, bool], Provider],
                 cooldown: float = 300.0, clock: Callable[[], float] = time.monotonic):
        if not chain:
            raise ValueError(f"role {role!r} has no models")
        self.role = role
        self.chain = chain
        self.connect = connect  # (target, has a fallback after it) -> a provider for it; may raise CredentialError
        self.cooldown = cooldown
        self.clock = clock
        self.serving: Target | None = None  # who answered last
        self.benched: dict[Target, tuple[float, str]] = {}  # until (clock), why
        self._made_by: dict[int, tuple[Target, object]] = {}  # id(message) -> who wrote it (and the message, kept alive)
        self._providers: dict[Target, Provider] = {}

    @property
    def name(self) -> str:
        return (self.serving or self.chain[0]).provider

    def targets(self, model: str) -> list[Target]:
        """The chain for a request. A model other than the primary's (/model) goes first."""
        primary = self.chain[0]
        if model and model not in (primary.model, str(primary)):
            return [parse_target(model, primary.provider), *self.chain[1:]]
        return list(self.chain)

    def _available(self, targets: list[Target]) -> list[Target]:
        now = self.clock()
        ready = [t for t in targets if self.benched.get(t, (0.0, ""))[0] <= now]
        # Everything benched: try them all anyway, in order, rather than fail without asking.
        return ready or targets

    def _bench(self, target: Target, seconds: float, why: str) -> None:
        until = FOREVER if seconds == FOREVER else self.clock() + self.cooldown * seconds
        self.benched[target] = (until, why)

    def _provider(self, target: Target, has_next: bool) -> Provider:
        key = target
        if key not in self._providers:
            self._providers[key] = self.connect(target, has_next)
        return self._providers[key]

    def _messages_for(self, request: Request, target: Target):
        """Drop thinking the target didn't write: it's signed by the model that did."""
        out = []
        for m in request.messages:
            writer = self._made_by.get(id(m))
            if m.role == "assistant" and writer is not None and writer[0] != target and any(
                    isinstance(b, Opaque) and b.data.get("type") in THINKING for b in m.content):
                m = replace(m, content=[b for b in m.content
                                        if not (isinstance(b, Opaque) and b.data.get("type") in THINKING)])
            out.append(m)
        return out

    async def stream(self, request: Request) -> AsyncIterator[StreamEvent]:
        targets = self._available(self.targets(request.model))
        reason = ""
        last_error: BaseException | None = None
        for i, target in enumerate(targets):
            has_next = i < len(targets) - 1
            try:
                provider = self._provider(target, has_next)
            except CredentialError as e:
                if not has_next:
                    raise
                why, bench = fallback_reason(e)  # type: ignore[misc]
                self._bench(target, bench, why)
                reason, last_error = why, e
                continue
            returning = not reason and target in self.benched  # its break is over
            if target != self.serving and (reason or (returning and self.serving is not None)):
                yield ModelSwitch(self.role, str(self.serving) if self.serving else str(self.chain[0]), str(target),
                                  reason or f"{target}'s break is over")
            sent = replace(request, model=target.model, messages=self._messages_for(request, target))
            emitted = False
            try:
                async with aclosing(provider.stream(sent)) as events:
                    async for event in events:
                        if isinstance(event, MessageStop):
                            response = event.response
                            if response.stop_reason is StopReason.REFUSAL and has_next:
                                self._bench(target, 1.0, "refused")
                                if emitted:
                                    yield StreamReset(RuntimeError("refused"), quiet=True)
                                reason = "refused"
                                break
                            self._made_by[id(response.message)] = (target, response.message)
                        emitted = emitted or not isinstance(event, (UsageUpdate, Waiting, Retrying, RateLimitInfo))
                        yield event
                    else:
                        self.serving = target
                        self.benched.pop(target, None)
                        return
                continue  # refused: on to the next
            except Exception as e:  # noqa: BLE001 - filtered just below
                decided = fallback_reason(e)
                if decided is None:
                    raise
                why, bench = decided
                self._bench(target, bench, why)  # the last one too: with everything benched, all get another go
                if not has_next:
                    raise
                log.info("%s: %s %s; falling back", self.role, target, why)
                if emitted:
                    yield StreamReset(e, quiet=True)
                reason, last_error = why, e
        if last_error is not None:
            raise last_error
        raise AssertionError("unreachable: the last target either answers or raises")

    def describe(self) -> str:
        now = self.clock()
        parts = []
        for t in self.chain:
            mark = " (answering)" if t == self.serving else ""
            until, why = self.benched.get(t, (0.0, ""))
            if until > now:
                mark += f" (benched: {why}" + ("" if until == FOREVER else f", {until - now:.0f}s more") + ")"
            parts.append(f"{t}{mark}")
        return f"{self.role}: " + " → ".join(parts)

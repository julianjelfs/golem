"""Client-side rate limiting: don't send what the provider would refuse.

    RetryingProvider(RateLimitedProvider(MeteredProvider(inner), limiter))

Retries deal with a 429 after the fact. With several calls in flight at once
(subagents, batch work) it's better not to provoke them: each 429 is a wasted
round trip, and a crowd of clients all retrying together makes things worse.

Providers limit requests and tokens per minute, per model, and enforce it as a
token bucket: capacity refills continuously, rather than all at once each
minute. So golem keeps the same buckets on its side, one per model and kind:

- requests: one per call.
- input tokens: estimated before sending, from the prompt. Anthropic doesn't
  count cache reads towards this limit, so most of a long conversation's prompt
  costs nothing here; OpenAI counts the lot. Rather than model that, the
  estimate is scaled by what actually counted last time for this model,
  relative to its estimate. That also corrects the characters-per-token guess.
- output tokens: unknowable until the reply is written. Reserving max_tokens
  (64k) per call would stall everything, so golem reserves what calls to this
  model have typically produced, and settles up afterwards.
- tokens: some limits cover input and output together (OpenAI's do).

After each call the reservation is corrected from the usage actually reported,
so an underestimate is paid back by waiting longer next time.

The limits themselves come from the response headers, which report each limit
and what's left of it, for everyone sharing the API key. So nothing is
hard-coded, and other processes' use is accounted for as soon as a response
arrives. Until then the limits are unknown, unless configured. That's what the
concurrency limit is for: it caps how many calls can be in flight on a cold
start, before any response has said what the limits are.

A 429 that gets through anyway pauses every call to that model until the
server's retry-after, so they don't all hammer it at once.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import aclosing
from dataclasses import dataclass, field

from golem.messages import (
    MessageStop,
    RateLimitInfo,
    Request,
    StreamEvent,
    Usage,
    UsageUpdate,
    Waiting,
)
from golem.providers.base import Provider, ProviderError
from golem.window import estimate_tokens

KINDS = ("requests", "input_tokens", "output_tokens", "tokens")
# Refill a little slower than the nominal rate: our clock and the server's don't
# agree exactly, and its remaining count is a snapshot already out of date.
MARGIN = 0.95
DEFAULT_OUTPUT = 1024  # reserved per call until we've seen what this model writes
SAY_WAITING_AFTER = 1.0  # seconds; shorter waits aren't worth mentioning


@dataclass
class Bucket:
    """Capacity that refills continuously, at `capacity` per `window` seconds."""

    capacity: float
    window: float
    level: float
    updated: float

    def refill(self, now: float) -> None:
        rate = self.capacity / self.window * MARGIN
        self.level = min(self.capacity, self.level + (now - self.updated) * rate)
        self.updated = now

    def wait_for(self, amount: float, now: float) -> float:
        """Seconds until `amount` can be taken. A request bigger than the bucket waits for a full one."""
        self.refill(now)
        needed = min(amount, self.capacity) - self.level
        return 0.0 if needed <= 0 else needed / (self.capacity / self.window * MARGIN)


@dataclass
class Reservation:
    model: str
    estimate: int  # prompt tokens, by our estimate
    amounts: dict[str, float]


@dataclass
class RateLimiter:
    """Shared by everything that calls one provider, so concurrent calls see each other."""

    configured: dict[str, int] = field(default_factory=dict)  # per minute, until headers say otherwise
    max_concurrent: int | None = 8
    counts_cache_reads: bool = False  # towards the input limit: Anthropic doesn't, OpenAI does
    window: float = 60.0
    clock: Callable[[], float] = time.monotonic
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep
    _buckets: dict[tuple[str, str], Bucket] = field(default_factory=dict, repr=False)
    _paused_until: dict[str, float] = field(default_factory=dict, repr=False)
    _input_ratio: dict[str, float] = field(default_factory=dict, repr=False)
    _typical_output: dict[str, float] = field(default_factory=dict, repr=False)
    _queue: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)
    _slots: asyncio.Semaphore | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self.max_concurrent:
            self._slots = asyncio.Semaphore(self.max_concurrent)

    # --- before a call ---

    def reserve_for(self, request: Request) -> Reservation:
        estimate = estimate_tokens(request.messages, request.system, request.tools)
        input_tokens = estimate * self._input_ratio.get(request.model, 1.0)
        output = min(request.max_tokens, self._typical_output.get(request.model, DEFAULT_OUTPUT))
        return Reservation(request.model, estimate, {
            "requests": 1, "input_tokens": input_tokens, "output_tokens": output, "tokens": input_tokens + output,
        })

    def wait_for(self, reservation: Reservation) -> tuple[float, str]:
        """How long until this call may go, and which limit it's waiting on."""
        now = self.clock()
        waits = [(self._paused_until.get(reservation.model, 0.0) - now, "the provider asked us to wait")]
        for kind, amount in reservation.amounts.items():
            bucket = self._bucket(reservation.model, kind, now)
            if bucket:
                waits.append((bucket.wait_for(amount, now), kind.replace("_", " ") + " per minute"))
        return max(waits)

    async def acquire(self, reservation: Reservation) -> AsyncIterator[Waiting]:
        """Wait until the call may go, then take its share. Yields a Waiting for each long wait.

        One caller at a time, in turn: otherwise a big request could wait for
        ever while small ones keep taking what's refilled.
        """
        async with self._queue:
            while True:
                wait, reason = self.wait_for(reservation)
                if wait <= 0:
                    break
                if wait >= SAY_WAITING_AFTER:
                    yield Waiting(wait, reason)
                await self.sleep(wait)
            now = self.clock()
            for kind, amount in reservation.amounts.items():
                if bucket := self._bucket(reservation.model, kind, now):
                    bucket.level -= amount

    # --- after a call ---

    def settle(self, reservation: Reservation, usage: Usage | None) -> None:
        """Correct the reservation to what the call really used. None: it never reached the model."""
        counted_input = 0
        output = 0
        if usage is not None:
            counted_input = usage.input_tokens + usage.cache_write_tokens
            if self.counts_cache_reads:
                counted_input += usage.cache_read_tokens
            output = usage.output_tokens
            if reservation.estimate:
                ratio = min(2.0, max(0.01, counted_input / reservation.estimate))
                old = self._input_ratio.get(reservation.model, ratio)
                self._input_ratio[reservation.model] = (old + ratio) / 2
            if output:
                old = self._typical_output.get(reservation.model, output)
                self._typical_output[reservation.model] = (old + output) / 2
        actual = {"input_tokens": counted_input, "output_tokens": output, "tokens": counted_input + output}
        now = self.clock()
        for kind, used in actual.items():
            if bucket := self._bucket(reservation.model, kind, now):
                bucket.level = min(bucket.capacity, bucket.level + reservation.amounts[kind] - used)

    def observe(self, model: str, info: RateLimitInfo) -> None:
        """The provider's own account: believe it over ours."""
        now = self.clock()
        for kind, capacity in info.limits.items():
            if kind not in KINDS or capacity.limit <= 0:
                continue
            bucket = self._buckets.get((model, kind))
            if bucket is None:
                bucket = self._buckets[(model, kind)] = Bucket(capacity.limit, self.window, capacity.remaining, now)
            bucket.refill(now)
            bucket.capacity = capacity.limit
            bucket.level = min(bucket.level, capacity.remaining)

    def pause(self, model: str, seconds: float) -> None:
        self._paused_until[model] = max(self._paused_until.get(model, 0.0), self.clock() + seconds)

    def describe(self, model: str) -> str:
        now = self.clock()
        parts = []
        for kind in KINDS:
            if bucket := self._bucket(model, kind, now):
                bucket.refill(now)
                parts.append(f"{kind.replace('_', ' ')}: {max(0, bucket.level):,.0f} of {bucket.capacity:,.0f}/min")
        return "; ".join(parts) or "not known yet (no response has reported them)"

    def _bucket(self, model: str, kind: str, now: float) -> Bucket | None:
        bucket = self._buckets.get((model, kind))
        if bucket is None and kind in self.configured:
            limit = self.configured[kind]
            bucket = self._buckets[(model, kind)] = Bucket(limit, self.window, limit, now)
        return bucket


class RateLimitedProvider:
    """Holds each call back until the limiter says it may go, and tells it what happened."""

    def __init__(self, inner: Provider, limiter: RateLimiter):
        self.inner = inner
        self.limiter = limiter
        self.name = inner.name

    async def stream(self, request: Request) -> AsyncIterator[StreamEvent]:
        slots = self.limiter._slots
        if slots is not None:
            await slots.acquire()
        try:
            reservation = self.limiter.reserve_for(request)
            async with aclosing(self.limiter.acquire(reservation)) as waits:
                async for waiting in waits:
                    yield waiting
            usage: Usage | None = None
            try:
                async with aclosing(self.inner.stream(request)) as events:
                    async for event in events:
                        if isinstance(event, RateLimitInfo):
                            self.limiter.observe(request.model, event)
                            continue
                        if isinstance(event, UsageUpdate):
                            usage = event.usage
                        elif isinstance(event, MessageStop):
                            usage = event.response.usage
                        yield event
            except ProviderError as e:
                if e.rate_limits:
                    self.limiter.observe(request.model, e.rate_limits)
                if e.status == 429:
                    self.limiter.pause(request.model, e.retry_after if e.retry_after is not None else 1.0)
                raise
            finally:
                self.limiter.settle(reservation, usage)
        finally:
            if slots is not None:
                slots.release()

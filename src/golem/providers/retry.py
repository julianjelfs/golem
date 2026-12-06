"""Retries, as a provider that wraps another provider.

    provider = RetryingProvider(AnthropicProvider())

What gets retried: ProviderErrors that say they're retryable (429, 5xx, 529
overloaded, a stream that ended early) and httpx transport errors (connection
refused or reset, timeouts). Anything else, such as a 400 for a malformed
request, fails at once, because sending it again won't help.

Backoff is exponential with "full jitter": wait a random time between 0 and
base * 2^(attempt-1), capped. The randomness stops many clients that failed
together from retrying together. A server-supplied retry-after wins.

Streams complicate this. If a stream fails before emitting anything, retrying
is invisible to the consumer. If it fails after (say, halfway through a
paragraph), we emit StreamReset so the consumer can discard what it showed,
then start again. The tokens generated before the failure are probably still
billed: retries aren't free.
"""

from __future__ import annotations

import asyncio
import logging
import random
from contextlib import aclosing
from dataclasses import dataclass, field
from typing import AsyncIterator, Awaitable, Callable

import httpx

from golem.messages import Request, Retrying, StreamEvent, StreamReset, UsageUpdate, Waiting
from golem.providers.base import Provider, ProviderError

log = logging.getLogger("golem.retry")


@dataclass
class RetryPolicy:
    max_attempts: int = 6  # including the first
    base_delay: float = 1.0
    max_delay: float = 60.0
    max_total_wait: float = 300.0  # give up rather than sleep beyond this, in total
    retry_mid_stream: bool = True
    # Errors not worth retrying here, even if retryable: there's somewhere better to go (a fallback model).
    give_up: Callable[[BaseException], bool] | None = None
    rng: random.Random = field(default_factory=random.Random, repr=False)

    def backoff(self, attempt: int) -> float:
        """Full-jitter delay after the given failed attempt (counting from 1)."""
        cap = min(self.max_delay, self.base_delay * 2 ** (attempt - 1))
        return self.rng.uniform(0, cap)


def is_retryable(error: BaseException) -> bool:
    if isinstance(error, ProviderError):
        return error.retryable
    # Covers connect/read/write errors, timeouts and servers hanging up mid-response.
    return isinstance(error, httpx.TransportError)


class RetryingProvider:
    def __init__(
        self,
        inner: Provider,
        policy: RetryPolicy | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ):
        self.inner = inner
        self.policy = policy or RetryPolicy()
        self._sleep = sleep

    @property
    def name(self) -> str:
        return self.inner.name

    async def stream(self, request: Request) -> AsyncIterator[StreamEvent]:
        waited = 0.0
        for attempt in range(1, self.policy.max_attempts + 1):
            emitted = False
            try:
                async with aclosing(self.inner.stream(request)) as events:
                    async for event in events:
                        # Usage bookkeeping and rate-limit waits aren't output anyone has seen.
                        emitted = emitted or not isinstance(event, (UsageUpdate, Waiting))
                        yield event
                return
            except Exception as e:  # noqa: BLE001 - filtered just below
                if not is_retryable(e) or attempt == self.policy.max_attempts:
                    raise
                if self.policy.give_up is not None and self.policy.give_up(e):
                    raise
                if emitted and not self.policy.retry_mid_stream:
                    raise
                retry_after = getattr(e, "retry_after", None)
                delay = retry_after if retry_after is not None else self.policy.backoff(attempt)
                if waited + delay > self.policy.max_total_wait:
                    raise
                log.warning(
                    "%s attempt %d failed (%s); retrying in %.1fs",
                    self.name, attempt, _describe(e), delay,
                )
                if emitted:
                    yield StreamReset(e)
                yield Retrying(attempt, delay, e)
                await self._sleep(delay)
                waited += delay


def _describe(error: BaseException) -> str:
    if isinstance(error, ProviderError):
        return f"status {error.status}" if error.status else str(error)
    return type(error).__name__

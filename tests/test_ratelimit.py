"""Client-side rate limiting, down to a burst against a server that enforces its limits."""

import asyncio
import json
import time

import httpx
import pytest
from test_streaming import sse

from golem import Message, Request, Response, StopReason, Text, Usage
from golem.messages import Capacity, MessageStop, RateLimitInfo, Waiting
from golem.providers import (
    AnthropicProvider,
    ProviderError,
    RetryingProvider,
    RetryPolicy,
    ScriptedProvider,
)
from golem.providers.base import rate_limits_from_headers
from golem.ratelimit import MARGIN, Bucket, RateLimitedProvider, RateLimiter


class Clock:
    """Time that only moves when something sleeps."""

    def __init__(self):
        self.now = 0.0
        self.slept = []

    def __call__(self):
        return self.now

    async def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds


def _req(chars=400, max_tokens=4000):
    return Request("m", [Message.user("x" * chars)], max_tokens=max_tokens)


# --- what the providers say --------------------------------------------------------


def test_reads_anthropic_and_openai_headers():
    anthropic = rate_limits_from_headers(httpx.Headers({
        "anthropic-ratelimit-requests-limit": "50", "anthropic-ratelimit-requests-remaining": "49",
        "anthropic-ratelimit-input-tokens-limit": "30000", "anthropic-ratelimit-input-tokens-remaining": "28000",
        "anthropic-ratelimit-output-tokens-limit": "8000", "anthropic-ratelimit-output-tokens-remaining": "8000",
        "anthropic-ratelimit-requests-reset": "2026-12-06T10:00:00Z",
    }))
    assert anthropic.limits == {"requests": Capacity(50, 49), "input_tokens": Capacity(30000, 28000),
                                "output_tokens": Capacity(8000, 8000)}
    openai = rate_limits_from_headers(httpx.Headers({
        "x-ratelimit-limit-requests": "500", "x-ratelimit-remaining-requests": "499",
        "x-ratelimit-limit-tokens": "30000", "x-ratelimit-remaining-tokens": "29000",
        "x-ratelimit-reset-tokens": "2s",
    }))
    assert openai.limits == {"requests": Capacity(500, 499), "tokens": Capacity(30000, 29000)}
    assert rate_limits_from_headers(httpx.Headers({"content-type": "text/plain"})) is None


# --- the bucket and the limiter ----------------------------------------------------


def test_bucket_refills_continuously():
    b = Bucket(capacity=60, window=60, level=0, updated=0)
    assert b.wait_for(10, now=0) == pytest.approx(10 / MARGIN)
    b.refill(now=30)
    assert b.level == pytest.approx(30 * MARGIN)
    assert b.wait_for(1000, now=30) == pytest.approx((60 - 30 * MARGIN) / MARGIN)  # bigger than the bucket: wait for a full one


async def test_requests_are_spaced_out_once_the_limit_is_reached():
    clock = Clock()
    limiter = RateLimiter(configured={"requests": 2}, clock=clock, sleep=clock.sleep)
    for _ in range(3):
        async for _ in limiter.acquire(limiter.reserve_for(_req())):
            pass
    # Two went at once; the third waited for one request's worth of refill.
    assert clock.slept == [pytest.approx(30 / MARGIN)]


async def test_a_long_wait_is_announced():
    clock = Clock()
    limiter = RateLimiter(configured={"requests": 1}, clock=clock, sleep=clock.sleep)
    for _ in range(2):
        waits = [w async for w in limiter.acquire(limiter.reserve_for(_req()))]
    assert waits == [Waiting(pytest.approx(60 / MARGIN), "requests per minute")]


async def _take(limiter, reservation):
    async for _ in limiter.acquire(reservation):
        pass


async def test_settling_corrects_the_reservation_and_learns():
    limiter = RateLimiter(configured={"input_tokens": 10_000, "output_tokens": 10_000}, clock=Clock())
    first = limiter.reserve_for(_req(4000))  # estimated at 1,000 tokens
    assert first.amounts["input_tokens"] == 1000 and first.amounts["output_tokens"] == 1024
    await _take(limiter, first)
    assert limiter._buckets[("m", "input_tokens")].level == 9000
    # Mostly a cache read: only 100 counted against the input limit.
    limiter.settle(first, Usage(input_tokens=50, cache_write_tokens=50, cache_read_tokens=900, output_tokens=200))
    assert limiter._buckets[("m", "input_tokens")].level == 10_000 - 100
    second = limiter.reserve_for(_req(4000))
    assert second.amounts["input_tokens"] == pytest.approx(100)  # it learned what really counts
    assert second.amounts["output_tokens"] == 200


async def test_openai_counts_cache_reads():
    limiter = RateLimiter(configured={"tokens": 10_000}, counts_cache_reads=True, clock=Clock())
    r = limiter.reserve_for(_req(4000))
    await _take(limiter, r)
    limiter.settle(r, Usage(input_tokens=100, cache_read_tokens=900, output_tokens=0))
    assert limiter._buckets[("m", "tokens")].level == 10_000 - 1000


def test_headers_override_what_we_assumed():
    limiter = RateLimiter(configured={"requests": 1000}, clock=Clock())
    limiter.reserve_for(_req())
    limiter.observe("m", RateLimitInfo({"requests": Capacity(50, 3)}))
    assert "requests: 3 of 50/min" in limiter.describe("m")
    assert RateLimiter().describe("m").startswith("not known yet")


async def test_a_429_pauses_every_call_to_that_model():
    clock = Clock()
    limiter = RateLimiter(clock=clock, sleep=clock.sleep)

    class Refuses:
        name = "refuses"

        async def stream(self, request):
            raise ProviderError("refuses", 429, "slow down", retry_after=7.0)
            yield  # pragma: no cover

    with pytest.raises(ProviderError):
        async for _ in RateLimitedProvider(Refuses(), limiter).stream(_req()):
            pass
    async for _ in limiter.acquire(limiter.reserve_for(_req())):
        pass
    assert clock.slept == [7.0]


async def test_the_provider_passes_events_through_and_hides_its_own():
    reply = Response(Message("assistant", [Text("hi")]), StopReason.END_TURN, Usage(10, 5), "m")

    class WithHeaders(ScriptedProvider):
        async def stream(self, request):
            yield RateLimitInfo({"requests": Capacity(5, 4)})
            async for e in super().stream(request):
                yield e

    limiter = RateLimiter()
    events = [e async for e in RateLimitedProvider(WithHeaders([reply]), limiter).stream(_req())]
    assert not any(isinstance(e, RateLimitInfo) for e in events)
    assert isinstance(events[-1], MessageStop)
    assert "requests: 4 of 5/min" in limiter.describe("m")


# --- a burst against a server that enforces its limits -------------------------------


class LimitedServer:
    """Enforces requests and input tokens per window, as a token bucket; says so in its headers."""

    def __init__(self, window, requests, input_tokens):
        self.window = window
        self.limits = {"requests": requests, "input-tokens": input_tokens}
        self.level = dict(self.limits)
        self.updated = time.monotonic()
        self.served = self.refused = 0

    def _refill(self):
        now = time.monotonic()
        for k, cap in self.limits.items():
            self.level[k] = min(cap, self.level[k] + (now - self.updated) * cap / self.window)
        self.updated = now

    def _headers(self):
        h = {}
        for k, cap in self.limits.items():
            h[f"anthropic-ratelimit-{k}-limit"] = str(cap)
            h[f"anthropic-ratelimit-{k}-remaining"] = str(max(0, int(self.level[k])))
        return h

    async def handle(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        tokens = sum(len(b.get("text", "")) for m in body["messages"] for b in m["content"]) // 4
        self._refill()
        if self.level["requests"] < 1 or self.level["input-tokens"] < tokens:
            self.refused += 1
            return httpx.Response(429, headers={**self._headers(), "retry-after": "0.1"},
                                  json={"type": "error", "error": {"type": "rate_limit_error"}})
        self.level["requests"] -= 1
        self.level["input-tokens"] -= tokens
        headers = self._headers()
        await asyncio.sleep(0.02)
        self.served += 1
        return httpx.Response(200, headers={**headers, "content-type": "text/event-stream"}, content=sse([
            ("message_start", {"type": "message_start", "message": {
                "model": "m", "content": [], "usage": {"input_tokens": tokens, "output_tokens": 0}}}),
            ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": "ok"}}),
            ("content_block_stop", {"type": "content_block_stop", "index": 0}),
            ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 1}}),
            ("message_stop", {"type": "message_stop"}),
        ]))


def _provider(server):
    return AnthropicProvider(api_key="k", client=httpx.AsyncClient(transport=httpx.MockTransport(server.handle)))


async def _burst(provider, n=20):
    async def one():
        async for e in provider.stream(_req(400)):  # 100 input tokens each
            if isinstance(e, MessageStop):
                return True

    return await asyncio.gather(*(one() for _ in range(n)), return_exceptions=True)


async def test_a_burst_without_limiting_gets_429s():
    server = LimitedServer(window=0.5, requests=10, input_tokens=600)
    await _burst(_provider(server))
    assert server.refused > 0  # the control: this server really does refuse


async def test_a_burst_learning_the_limits_from_headers_gets_none():
    server = LimitedServer(window=0.5, requests=10, input_tokens=600)
    # Nothing configured: the first replies teach it the limits, and the
    # concurrency cap keeps the cold start below them.
    limiter = RateLimiter(max_concurrent=2, window=0.5)
    results = await _burst(RateLimitedProvider(_provider(server), limiter))
    assert results == [True] * 20
    assert server.refused == 0 and server.served == 20


async def test_a_burst_with_configured_limits_gets_none():
    server = LimitedServer(window=0.5, requests=10, input_tokens=600)
    limiter = RateLimiter(configured={"input_tokens": 600}, max_concurrent=None, window=0.5)
    results = await _burst(RateLimitedProvider(_provider(server), limiter))
    assert results == [True] * 20
    assert server.refused == 0


async def test_retries_and_limiting_together_recover_from_a_surprise():
    # Someone else on the same key has used most of the allowance: the server
    # refuses, the limiter pauses everything, and the retries get through.
    server = LimitedServer(window=0.5, requests=10, input_tokens=600)
    server.level["input-tokens"] = 0
    limiter = RateLimiter(max_concurrent=2, window=0.5)
    provider = RetryingProvider(RateLimitedProvider(_provider(server), limiter), RetryPolicy(max_attempts=10))
    results = await _burst(provider, n=6)
    assert results == [True] * 6
    assert server.refused <= 2  # the first refusals teach it; the rest wait

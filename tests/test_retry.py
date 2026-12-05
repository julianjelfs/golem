import random
from email.utils import format_datetime
from datetime import datetime, timezone

import httpx
import pytest

from golem.messages import (
    Message,
    MessageStop,
    Request,
    Response,
    Retrying,
    StopReason,
    StreamReset,
    Text,
    TextDelta,
    Usage,
)
from golem.providers import AnthropicProvider, ProviderError, RetryingProvider, RetryPolicy, StreamIncomplete
from golem.providers.base import parse_retry_after

REQ = Request("m", [Message.user("hi")])

ANTHROPIC_TEXT_STREAM = b"".join(
    f"event: {e}\ndata: {d}\n\n".encode()
    for e, d in [
        ("message_start", '{"type":"message_start","message":{"model":"m","content":[],"usage":{"input_tokens":1,"output_tokens":0}}}'),
        ("content_block_start", '{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}'),
        ("content_block_delta", '{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hi"}}'),
        ("content_block_stop", '{"type":"content_block_stop","index":0}'),
        ("message_delta", '{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":1}}'),
        ("message_stop", '{"type":"message_stop"}'),
    ]
)
OK = Response(Message.assistant("hello"), StopReason.END_TURN, Usage(1, 1), "m")


class FlakyProvider:
    """Each attempt follows a script: ("fail", exc), ("partial", exc) or ("ok",)."""

    name = "flaky"

    def __init__(self, *script):
        self.script = list(script)
        self.attempts = 0

    async def stream(self, request):
        self.attempts += 1
        kind, *rest = self.script.pop(0)
        if kind == "fail":
            raise rest[0]
        yield TextDelta(0, "hel")
        if kind == "partial":
            raise rest[0]
        yield TextDelta(0, "lo")
        yield MessageStop(OK)


class Sleeps(list):
    async def __call__(self, seconds):
        self.append(seconds)


def retrying(inner, **policy):
    sleeps = Sleeps()
    policy.setdefault("rng", random.Random(0))
    return RetryingProvider(inner, RetryPolicy(**policy), sleep=sleeps), sleeps


async def drain(provider):
    return [e async for e in provider.stream(REQ)]


def err(status, **kw):
    return ProviderError("flaky", status, "boom", **kw)


async def test_retries_429_then_succeeds_honouring_retry_after():
    inner = FlakyProvider(("fail", err(429, retry_after=7.0)), ("ok",))
    provider, sleeps = retrying(inner)
    events = await drain(provider)
    assert inner.attempts == 2
    assert sleeps == [7.0]
    assert isinstance(events[0], Retrying) and events[0].attempt == 1 and events[0].delay == 7.0
    assert isinstance(events[-1], MessageStop)


async def test_overloaded_and_transport_errors_use_backoff():
    inner = FlakyProvider(("fail", err(529)), ("fail", httpx.ConnectError("refused")), ("ok",))
    provider, sleeps = retrying(inner, base_delay=1.0)
    await drain(provider)
    assert inner.attempts == 3
    # Full jitter: each delay is somewhere in [0, base * 2^(attempt-1)].
    assert 0 <= sleeps[0] <= 1.0 and 0 <= sleeps[1] <= 2.0


async def test_non_retryable_fails_immediately():
    inner = FlakyProvider(("fail", err(400)))
    provider, sleeps = retrying(inner)
    with pytest.raises(ProviderError) as exc:
        await drain(provider)
    assert exc.value.status == 400 and inner.attempts == 1 and sleeps == []


async def test_server_can_veto_retry():
    inner = FlakyProvider(("fail", err(500, should_retry=False)))
    provider, _ = retrying(inner)
    with pytest.raises(ProviderError):
        await drain(provider)
    assert inner.attempts == 1


async def test_gives_up_after_max_attempts_with_last_error():
    inner = FlakyProvider(*[("fail", err(503))] * 3)
    provider, sleeps = retrying(inner, max_attempts=3)
    with pytest.raises(ProviderError) as exc:
        await drain(provider)
    assert exc.value.status == 503 and inner.attempts == 3 and len(sleeps) == 2


async def test_gives_up_rather_than_exceed_total_wait():
    inner = FlakyProvider(("fail", err(429, retry_after=500.0)))
    provider, sleeps = retrying(inner, max_total_wait=300)
    with pytest.raises(ProviderError):
        await drain(provider)
    assert sleeps == []


async def test_mid_stream_failure_resets_then_retries():
    inner = FlakyProvider(("partial", StreamIncomplete("flaky", "dropped")), ("ok",))
    provider, _ = retrying(inner)
    kinds = [type(e).__name__ for e in await drain(provider)]
    assert kinds == ["TextDelta", "StreamReset", "Retrying", "TextDelta", "TextDelta", "MessageStop"]


async def test_mid_stream_failure_can_be_made_fatal():
    inner = FlakyProvider(("partial", StreamIncomplete("flaky", "dropped")), ("ok",))
    provider, _ = retrying(inner, retry_mid_stream=False)
    with pytest.raises(StreamIncomplete):
        await drain(provider)
    assert inner.attempts == 1


def test_parse_retry_after():
    now = datetime(2026, 12, 5, 12, 0, 0, tzinfo=timezone.utc)
    later = format_datetime(datetime(2026, 12, 5, 12, 0, 30, tzinfo=timezone.utc), usegmt=True)
    assert parse_retry_after("12") == 12.0
    assert parse_retry_after("1.5") == 1.5
    assert parse_retry_after(later, now=now.timestamp()) == 30.0
    assert parse_retry_after("Tue, 01 Jan 2000 00:00:00 GMT") == 0.0  # in the past
    assert parse_retry_after("soon") is None
    assert parse_retry_after(None) is None


async def test_real_provider_429_then_success_over_http():
    """End to end through the Anthropic adapter: headers parsed, then retried."""
    calls = []

    def handler(request):
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(429, headers={"retry-after": "2", "x-should-retry": "true"}, text="slow down")
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=ANTHROPIC_TEXT_STREAM)

    inner = AnthropicProvider(api_key="k", client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    provider, sleeps = retrying(inner)
    events = await drain(provider)
    assert len(calls) == 2 and sleeps == [2.0]
    assert events[-1].response.message.content == [Text("Hi")]

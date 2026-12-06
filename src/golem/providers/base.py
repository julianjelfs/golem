from __future__ import annotations

import json
import time
from email.utils import parsedate_to_datetime
from typing import AsyncIterator, Protocol

import httpx

from golem.messages import (
    BlockStop,
    Capacity,
    MessageStop,
    Opaque,
    RateLimitInfo,
    Request,
    Response,
    StreamEvent,
    Text,
    TextDelta,
    ToolCall,
    ToolCallDelta,
    ToolCallStart,
)


class ProviderError(Exception):
    """A failed call to a provider, with enough detail to decide whether to retry."""

    def __init__(
        self,
        provider: str,
        status: int,
        body: str,
        retry_after: float | None = None,
        should_retry: bool | None = None,
        rate_limits: RateLimitInfo | None = None,
    ):
        super().__init__(f"{provider} returned {status}: {body[:500]}")
        self.provider = provider
        self.status = status
        self.body = body
        self.retry_after = retry_after
        self.should_retry = should_retry
        self.rate_limits = rate_limits

    @property
    def retryable(self) -> bool:
        # The server can say explicitly (x-should-retry); when it does, believe it.
        if self.should_retry is not None:
            return self.should_retry
        # 408 timeout, 409 conflict (often transient), 429 rate limited,
        # 529 Anthropic overloaded, other 5xx their problem.
        return self.status in (408, 409, 429) or self.status >= 500


class StreamIncomplete(ProviderError):
    """The connection closed before the provider said the message was finished."""

    def __init__(self, provider: str, detail: str):
        super().__init__(provider, 0, detail)

    @property
    def retryable(self) -> bool:
        return True


class Provider(Protocol):
    name: str

    def stream(self, request: Request) -> AsyncIterator[StreamEvent]: ...


async def collect(events: AsyncIterator[StreamEvent]) -> Response:
    """Drain a stream and return the final response."""
    async for event in events:
        if isinstance(event, MessageStop):
            return event.response
    raise StreamIncomplete("unknown", "stream ended without MessageStop")


async def complete(provider: Provider, request: Request) -> Response:
    return await collect(provider.stream(request))


async def events_from_response(response: Response) -> AsyncIterator[StreamEvent]:
    """Replay a finished response as a stream. For tests and scripted providers."""
    for i, block in enumerate(response.message.content):
        match block:
            case Text(text):
                yield TextDelta(i, text)
            case ToolCall(id, name, input):
                yield ToolCallStart(i, id, name)
                yield ToolCallDelta(i, json.dumps(input))
            case Opaque():
                pass
        yield BlockStop(i, block)
    yield MessageStop(response)


def parse_retry_after(value: str | None, now: float | None = None) -> float | None:
    """Seconds to wait, from a retry-after header: either seconds or an HTTP date."""
    if value is None:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(value).timestamp()
    except (TypeError, ValueError):
        return None
    return max(0.0, when - (time.time() if now is None else now))


def _should_retry(value: str | None) -> bool | None:
    return {"true": True, "false": False}.get((value or "").strip().lower())


async def raise_for_status(provider: str, resp: httpx.Response) -> None:
    if resp.is_success:
        return
    await resp.aread()
    raise ProviderError(
        provider,
        resp.status_code,
        resp.text,
        retry_after=parse_retry_after(resp.headers.get("retry-after")),
        should_retry=_should_retry(resp.headers.get("x-should-retry")),
        rate_limits=rate_limits_from_headers(resp.headers),
    )


# Header name -> (our name, field). Anthropic: anthropic-ratelimit-input-tokens-remaining.
# OpenAI: x-ratelimit-remaining-tokens. Anthropic also sends a -reset time for each;
# we don't need it, as the bucket refills continuously.
_LIMIT_HEADERS = {
    **{f"anthropic-ratelimit-{h}-{f}": (n, f) for h, n in (
        ("requests", "requests"), ("tokens", "tokens"),
        ("input-tokens", "input_tokens"), ("output-tokens", "output_tokens"),
    ) for f in ("limit", "remaining")},
    **{f"x-ratelimit-{f}-{h}": (h, f) for h in ("requests", "tokens") for f in ("limit", "remaining")},
}


def rate_limits_from_headers(headers: httpx.Headers) -> RateLimitInfo | None:
    found: dict[str, dict[str, int]] = {}
    for header, (name, field) in _LIMIT_HEADERS.items():
        value = headers.get(header)
        if value is not None and value.strip().isdigit():
            found.setdefault(name, {})[field] = int(value)
    limits = {n: Capacity(f["limit"], f["remaining"]) for n, f in found.items() if len(f) == 2}
    return RateLimitInfo(limits) if limits else None


def parse_tool_arguments(raw: str) -> dict:
    """Parse accumulated tool-call JSON. Bad JSON goes to the tool layer, which tells the model."""
    if not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return {"__invalid_json__": raw}
    return parsed if isinstance(parsed, dict) else {"__invalid_json__": raw}

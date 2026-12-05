from __future__ import annotations

import json
from typing import AsyncIterator, Protocol

import httpx

from golem.messages import (
    BlockStop,
    MessageStop,
    Opaque,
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

    def __init__(self, provider: str, status: int, body: str, retry_after: float | None = None):
        super().__init__(f"{provider} returned {status}: {body[:500]}")
        self.provider = provider
        self.status = status
        self.body = body
        self.retry_after = retry_after

    @property
    def retryable(self) -> bool:
        # 429 = rate limited, 529 = Anthropic overloaded, 5xx = their problem.
        return self.status == 429 or self.status >= 500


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


def parse_retry_after(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except ValueError:
        return None  # Could be an HTTP date; the retries issue (#2) handles that.


async def raise_for_status(provider: str, resp: httpx.Response) -> None:
    if resp.is_success:
        return
    await resp.aread()
    raise ProviderError(
        provider, resp.status_code, resp.text, parse_retry_after(resp.headers.get("retry-after"))
    )


def parse_tool_arguments(raw: str) -> dict:
    """Parse accumulated tool-call JSON. Bad JSON goes to the tool layer, which tells the model."""
    if not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return {"__invalid_json__": raw}
    return parsed if isinstance(parsed, dict) else {"__invalid_json__": raw}

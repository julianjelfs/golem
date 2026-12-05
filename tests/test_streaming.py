"""Streaming tests. As in test_providers.py, the fixtures are hand-written from the
API docs; swap in recorded streams once the trace log (#13) exists."""

import json

import httpx
import pytest

from golem.messages import (
    BlockStop,
    MessageStop,
    Opaque,
    Request,
    StopReason,
    Text,
    TextDelta,
    ToolCall,
    ToolCallDelta,
    ToolCallStart,
    Usage,
    Message,
)
from golem.providers import AnthropicProvider, OpenAIProvider, ProviderError, StreamIncomplete, collect
from golem.providers.anthropic import API_VERSION
from golem.providers.sse import SSEEvent, iter_sse

REQ = Request("some-model", [Message.user("hi")])


def sse(events: list[tuple[str | None, dict | str]]) -> bytes:
    out = []
    for name, data in events:
        payload = data if isinstance(data, str) else json.dumps(data)
        out.append((f"event: {name}\n" if name else "") + f"data: {payload}\n\n")
    return "".join(out).encode()


def chunked(body: bytes, size: int = 7):
    """Deliver the body in awkward fixed-size chunks, splitting lines and UTF-8 alike."""

    async def gen():
        for i in range(0, len(body), size):
            yield body[i : i + size]

    return gen()


def provider_for(cls, body: bytes, status: int = 200, headers: dict | None = None, seen: dict | None = None):
    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen["headers"] = dict(request.headers)
            seen["body"] = json.loads(request.content)
        if status != 200:
            return httpx.Response(status, headers=headers or {}, content=body)
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=chunked(body))

    return cls(api_key="k", client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))


async def drain(stream):
    return [e async for e in stream]


# --- SSE parser ---------------------------------------------------------------


async def test_sse_parser_handles_comments_multiline_data_and_crlf():
    async def lines():
        for line in [": keep-alive", "event: a", "data: one", "data: two", "", "data:no-space\r", "", "", "data: cut off"]:
            yield line

    events = [e async for e in iter_sse(lines())]
    # The last event never got its blank line, so it's incomplete and dropped.
    assert events == [SSEEvent("a", "one\ntwo"), SSEEvent("message", "no-space")]


# --- Anthropic ----------------------------------------------------------------

ANTHROPIC_STREAM = sse(
    [
        ("message_start", {"type": "message_start", "message": {
            "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
            "content": [], "stop_reason": None,
            "usage": {"input_tokens": 100, "output_tokens": 1, "cache_read_input_tokens": 40, "cache_creation_input_tokens": 0},
        }}),
        ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}}),
        ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "hmm"}}),
        ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "SIG"}}),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        ("ping", {"type": "ping"}),
        ("content_block_start", {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}}),
        ("content_block_delta", {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "Looking – "}}),
        ("content_block_delta", {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "now."}}),
        ("content_block_stop", {"type": "content_block_stop", "index": 1}),
        ("content_block_start", {"type": "content_block_start", "index": 2, "content_block": {"type": "tool_use", "id": "tu_1", "name": "read_file", "input": {}}}),
        ("content_block_delta", {"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": '{"pa'}}),
        ("content_block_delta", {"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": 'th": "a.txt"}'}}),
        ("content_block_stop", {"type": "content_block_stop", "index": 2}),
        ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "tool_use", "stop_sequence": None}, "usage": {"output_tokens": 57}}),
        ("message_stop", {"type": "message_stop"}),
    ]
)


async def test_anthropic_stream_events_and_final_response():
    seen = {}
    events = await drain(provider_for(AnthropicProvider, ANTHROPIC_STREAM, seen=seen).stream(REQ))

    assert seen["body"]["stream"] is True
    assert seen["headers"]["anthropic-version"] == API_VERSION
    assert [e for e in events if isinstance(e, TextDelta)] == [TextDelta(1, "Looking – "), TextDelta(1, "now.")]
    assert [e for e in events if isinstance(e, (ToolCallStart, ToolCallDelta))] == [
        ToolCallStart(2, "tu_1", "read_file"),
        ToolCallDelta(2, '{"pa'),
        ToolCallDelta(2, 'th": "a.txt"}'),
    ]
    stops = [e for e in events if isinstance(e, BlockStop)]
    assert stops[0] == BlockStop(0, Opaque("anthropic", {"type": "thinking", "thinking": "hmm", "signature": "SIG"}))
    assert stops[2] == BlockStop(2, ToolCall("tu_1", "read_file", {"path": "a.txt"}))

    assert isinstance(events[-1], MessageStop)
    r = events[-1].response
    assert r.stop_reason is StopReason.TOOL_USE
    assert r.usage == Usage(input_tokens=100, output_tokens=57, cache_read_tokens=40)
    assert r.message.content == [stops[0].block, Text("Looking – now."), stops[2].block]


async def test_anthropic_stream_error_event_is_retryable_when_overloaded():
    body = ANTHROPIC_STREAM.split(b"event: content_block_start")[0] + sse(
        [("error", {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}})]
    )
    with pytest.raises(ProviderError) as exc:
        await drain(provider_for(AnthropicProvider, body).stream(REQ))
    assert exc.value.status == 529 and exc.value.retryable


async def test_anthropic_truncated_stream():
    body = ANTHROPIC_STREAM[: len(ANTHROPIC_STREAM) // 2]
    with pytest.raises(StreamIncomplete):
        await drain(provider_for(AnthropicProvider, body).stream(REQ))


async def test_anthropic_http_error_before_stream():
    p = provider_for(AnthropicProvider, b'{"error": "rate_limit"}', status=429, headers={"retry-after": "12"})
    with pytest.raises(ProviderError) as exc:
        await drain(p.stream(REQ))
    assert exc.value.retryable and exc.value.retry_after == 12.0
    assert "rate_limit" in exc.value.body


# --- OpenAI -------------------------------------------------------------------


def chunk(delta=None, finish=None, usage=None):
    return {
        "id": "c1", "object": "chat.completion.chunk", "model": "some-model",
        "choices": [] if delta is None and finish is None else [{"index": 0, "delta": delta or {}, "finish_reason": finish}],
        **({"usage": usage} if usage else {}),
    }


OPENAI_STREAM = sse(
    [
        (None, chunk({"role": "assistant", "content": ""})),
        (None, chunk({"content": "Two "})),
        (None, chunk({"content": "files."})),
        (None, chunk({"tool_calls": [{"index": 0, "id": "call_a", "type": "function", "function": {"name": "read_file", "arguments": ""}}]})),
        (None, chunk({"tool_calls": [{"index": 0, "function": {"arguments": '{"path":'}}]})),
        (None, chunk({"tool_calls": [{"index": 1, "id": "call_b", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "b"}'}}]})),
        (None, chunk({"tool_calls": [{"index": 0, "function": {"arguments": ' "a"}'}}]})),
        (None, chunk({}, finish="tool_calls")),
        (None, chunk(usage={"prompt_tokens": 50, "completion_tokens": 9, "prompt_tokens_details": {"cached_tokens": 20}})),
        (None, "[DONE]"),
    ]
)


async def test_openai_stream_events_and_final_response():
    seen = {}
    events = await drain(provider_for(OpenAIProvider, OPENAI_STREAM, seen=seen).stream(REQ))

    assert seen["body"]["stream"] is True
    assert seen["body"]["stream_options"] == {"include_usage": True}
    assert seen["headers"]["authorization"] == "Bearer k"
    assert [e.text for e in events if isinstance(e, TextDelta)] == ["Two ", "files."]
    assert [e for e in events if isinstance(e, ToolCallStart)] == [
        ToolCallStart(1, "call_a", "read_file"),
        ToolCallStart(2, "call_b", "read_file"),
    ]
    assert [e for e in events if isinstance(e, BlockStop)] == [
        BlockStop(0, Text("Two files.")),
        BlockStop(1, ToolCall("call_a", "read_file", {"path": "a"})),
        BlockStop(2, ToolCall("call_b", "read_file", {"path": "b"})),
    ]
    r = events[-1].response
    assert r.stop_reason is StopReason.TOOL_USE
    assert r.usage == Usage(input_tokens=30, output_tokens=9, cache_read_tokens=20)


async def test_openai_stream_without_done_is_incomplete():
    body = OPENAI_STREAM.split(b"data: [DONE]")[0]
    with pytest.raises(StreamIncomplete):
        await drain(provider_for(OpenAIProvider, body).stream(REQ))


async def test_openai_error_chunk():
    body = sse([(None, chunk({"content": "x"})), (None, {"error": {"type": "server_error", "message": "boom"}})])
    with pytest.raises(ProviderError) as exc:
        await drain(provider_for(OpenAIProvider, body).stream(REQ))
    assert exc.value.retryable


async def test_collect_returns_final_response():
    r = await collect(provider_for(OpenAIProvider, OPENAI_STREAM).stream(REQ))
    assert len(r.message.tool_calls) == 2

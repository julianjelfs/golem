"""OpenAI Chat Completions over raw HTTP, streamed.

Note how differently OpenAI models the same ideas:
- the system prompt is a message, not a separate field;
- tool calls hang off the assistant message rather than being content blocks;
- tool arguments arrive as a JSON *string* the model may have mangled;
- each tool result is its own message with role "tool", and there's no error flag.
"""

from __future__ import annotations

import json
import os
from typing import Any, AsyncIterator

import httpx

from golem.messages import (
    BlockStop,
    Message,
    Refusal,
    current_effort,
    MessageStop,
    Request,
    Response,
    StopReason,
    StreamEvent,
    Text,
    TextDelta,
    ToolCall,
    ToolCallDelta,
    ToolCallStart,
    ToolResult,
    Usage,
)
from golem.providers.base import (
    ProviderError,
    StreamIncomplete,
    parse_tool_arguments,
    raise_for_status,
    rate_limits_from_headers,
)
from golem.providers.sse import SSEEvent, iter_sse

NAME = "openai"

_STOP_REASONS = {
    "stop": StopReason.END_TURN,
    "tool_calls": StopReason.TOOL_USE,
    "length": StopReason.MAX_TOKENS,
    "content_filter": StopReason.REFUSAL,
}


def messages_to_wire(req: Request) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if req.system:
        out.append({"role": "system", "content": req.system})
    for m in req.messages:
        text = "".join(b.text for b in m.content if isinstance(b, Text))
        if m.role == "assistant":
            msg: dict[str, Any] = {"role": "assistant", "content": text or None}
            if calls := m.tool_calls:
                msg["tool_calls"] = [
                    {
                        "id": c.id,
                        "type": "function",
                        "function": {"name": c.name, "arguments": json.dumps(c.input)},
                    }
                    for c in calls
                ]
            out.append(msg)
            continue
        # User turn: tool results become separate "tool" messages, and must come
        # straight after the assistant message that made the calls.
        for b in m.content:
            if isinstance(b, ToolResult):
                content = f"Error: {b.content}" if b.is_error else b.content
                out.append({"role": "tool", "tool_call_id": b.tool_call_id, "content": content})
        if text:
            out.append({"role": "user", "content": text})
    return out


def request_to_wire(req: Request) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": req.model,
        "max_completion_tokens": req.max_tokens,
        "messages": messages_to_wire(req),
    }
    if level := current_effort(req.messages):
        # Request-level only on Chat Completions, so a change restarts the prompt cache.
        # Which levels a model takes varies; the API says if one doesn't.
        body["reasoning_effort"] = level
    if req.tools:
        body["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.input_schema,
                },
            }
            for t in req.tools
        ]
    return body


def response_from_wire(data: dict[str, Any]) -> Response:
    choice = data["choices"][0]
    msg = choice["message"]
    blocks: list[Any] = []
    if msg.get("content"):
        blocks.append(Text(msg["content"]))
    for c in msg.get("tool_calls") or []:
        fn = c["function"]
        blocks.append(ToolCall(c["id"], fn["name"], parse_tool_arguments(fn.get("arguments", ""))))

    u = data.get("usage") or {}
    cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    raw_stop = choice.get("finish_reason") or ""
    stop = _STOP_REASONS.get(raw_stop, StopReason.OTHER)
    refusal = None
    # The model declining comes back as a `refusal` string with finish_reason "stop";
    # a filter blocking it as finish_reason "content_filter".
    if msg.get("refusal") or stop is StopReason.REFUSAL:
        stop = StopReason.REFUSAL
        refusal = Refusal("content_filter" if raw_stop == "content_filter" else None, msg.get("refusal") or None)
    return Response(
        message=Message("assistant", blocks),
        stop_reason=stop,
        raw_stop_reason=raw_stop,
        refusal=refusal,
        usage=Usage(
            input_tokens=(u.get("prompt_tokens") or 0) - cached,
            output_tokens=u.get("completion_tokens") or 0,
            cache_read_tokens=cached,
        ),
        model=data.get("model", ""),
        raw=data,
    )


def _block_index(tool_index: int) -> int:
    # OpenAI has no content blocks: text is one stream, tool calls are numbered from 0.
    # Neutral indices: text is 0, tool call n is n + 1.
    return tool_index + 1


class _StreamState:
    """Rebuilds a non-streaming response body from chunks, then parses it as usual."""

    def __init__(self) -> None:
        self.model = ""
        self.text: list[str] = []
        self.refusal: list[str] = []
        self.tools: dict[int, dict[str, str]] = {}
        self.finish_reason: str | None = None
        self.usage: dict[str, Any] = {}
        self.done = False

    def feed(self, sse: SSEEvent) -> list[StreamEvent]:
        if sse.data.strip() == "[DONE]":
            return self._finish()
        data = json.loads(sse.data)
        if "error" in data:
            raise _stream_error(data["error"])
        self.model = data.get("model") or self.model
        if data.get("usage"):  # only on the final chunk, with include_usage
            self.usage = data["usage"]

        out: list[StreamEvent] = []
        for choice in data.get("choices") or []:
            if choice.get("index", 0) != 0:
                continue
            delta = choice.get("delta") or {}
            if delta.get("content"):
                self.text.append(delta["content"])
                out.append(TextDelta(0, delta["content"]))
            if delta.get("refusal"):
                self.refusal.append(delta["refusal"])
            for tc in delta.get("tool_calls") or []:
                n = tc["index"]
                fn = tc.get("function") or {}
                if n not in self.tools:
                    self.tools[n] = {"id": tc.get("id", ""), "name": fn.get("name", ""), "arguments": ""}
                    out.append(ToolCallStart(_block_index(n), self.tools[n]["id"], self.tools[n]["name"]))
                if fn.get("arguments"):
                    self.tools[n]["arguments"] += fn["arguments"]
                    out.append(ToolCallDelta(_block_index(n), fn["arguments"]))
            if choice.get("finish_reason"):
                self.finish_reason = choice["finish_reason"]
        return out

    def _finish(self) -> list[StreamEvent]:
        tool_order = sorted(self.tools)
        message: dict[str, Any] = {"role": "assistant", "content": "".join(self.text) or None}
        if self.refusal:
            message["refusal"] = "".join(self.refusal)
        if tool_order:
            message["tool_calls"] = [
                {
                    "id": self.tools[n]["id"],
                    "type": "function",
                    "function": {"name": self.tools[n]["name"], "arguments": self.tools[n]["arguments"]},
                }
                for n in tool_order
            ]
        response = response_from_wire(
            {
                "model": self.model,
                "choices": [{"index": 0, "message": message, "finish_reason": self.finish_reason}],
                "usage": self.usage,
            }
        )
        # response_from_wire puts text (if any) first, then tool calls in order.
        indices = ([0] if self.text else []) + [_block_index(n) for n in tool_order]
        self.done = True
        return [BlockStop(i, b) for i, b in zip(indices, response.message.content)] + [
            MessageStop(response)
        ]


def _stream_error(error: dict[str, Any]) -> ProviderError:
    kind = f"{error.get('type', '')} {error.get('code', '')}"
    status = 429 if "rate_limit" in kind else 500 if "server_error" in kind else 400
    return ProviderError(NAME, status, json.dumps(error))


class OpenAIProvider:
    name = NAME

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str = "https://api.openai.com",
        client: httpx.AsyncClient | None = None,
        timeout: float = 600.0,
    ):
        self._api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self._base_url = base_url.rstrip("/")
        self._client = client or httpx.AsyncClient(timeout=timeout)

    async def stream(self, request: Request) -> AsyncIterator[StreamEvent]:
        if request.compact is not None or request.server_clearing:
            raise ValueError("Chat Completions has no server-side context management; manage context client-side")
        body = request_to_wire(request) | {
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        async with self._client.stream(
            "POST",
            f"{self._base_url}/v1/chat/completions",
            json=body,
            headers={"authorization": f"Bearer {self._api_key}"},
        ) as resp:
            await raise_for_status(NAME, resp)
            if limits := rate_limits_from_headers(resp.headers):
                yield limits
            state = _StreamState()
            async for sse in iter_sse(resp.aiter_lines()):
                for event in state.feed(sse):
                    yield event
            if not state.done:
                raise StreamIncomplete(NAME, "stream ended before [DONE]")

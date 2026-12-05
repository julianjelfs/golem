"""OpenAI Chat Completions over raw HTTP.

Note how differently OpenAI models the same ideas:
- the system prompt is a message, not a separate field;
- tool calls hang off the assistant message rather than being content blocks;
- tool arguments arrive as a JSON *string* the model may have mangled;
- each tool result is its own message with role "tool", and there's no error flag.
"""

from __future__ import annotations

import json
import os
from typing import Any

import httpx

from golem.messages import (
    Message,
    Request,
    Response,
    StopReason,
    Text,
    ToolCall,
    ToolResult,
    Usage,
)
from golem.providers.base import raise_for_status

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


def _parse_arguments(raw: str) -> dict[str, Any]:
    try:
        parsed = json.loads(raw) if raw else {}
    except json.JSONDecodeError:
        # Hand the mess to the tool layer, whose validation will reject it and
        # tell the model what went wrong.
        return {"__invalid_json__": raw}
    return parsed if isinstance(parsed, dict) else {"__invalid_json__": raw}


def response_from_wire(data: dict[str, Any]) -> Response:
    choice = data["choices"][0]
    msg = choice["message"]
    blocks: list[Any] = []
    if msg.get("content"):
        blocks.append(Text(msg["content"]))
    for c in msg.get("tool_calls") or []:
        fn = c["function"]
        blocks.append(ToolCall(c["id"], fn["name"], _parse_arguments(fn.get("arguments", ""))))

    u = data.get("usage") or {}
    cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    return Response(
        message=Message("assistant", blocks),
        stop_reason=_STOP_REASONS.get(choice.get("finish_reason") or "", StopReason.OTHER),
        usage=Usage(
            input_tokens=(u.get("prompt_tokens") or 0) - cached,
            output_tokens=u.get("completion_tokens") or 0,
            cache_read_tokens=cached,
        ),
        model=data.get("model", ""),
        raw=data,
    )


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

    async def complete(self, request: Request) -> Response:
        resp = await self._client.post(
            f"{self._base_url}/v1/chat/completions",
            json=request_to_wire(request),
            headers={"authorization": f"Bearer {self._api_key}"},
        )
        raise_for_status(NAME, resp)
        return response_from_wire(resp.json())

"""Anthropic Messages API over raw HTTP."""

from __future__ import annotations

import os
from typing import Any

import httpx

from golem.messages import (
    Message,
    Opaque,
    Request,
    Response,
    StopReason,
    Text,
    ToolCall,
    ToolResult,
    Usage,
)
from golem.providers.base import raise_for_status

NAME = "anthropic"
API_VERSION = "2026-10-21"

_STOP_REASONS = {
    "end_turn": StopReason.END_TURN,
    "stop_sequence": StopReason.END_TURN,
    "tool_use": StopReason.TOOL_USE,
    "max_tokens": StopReason.MAX_TOKENS,
    "refusal": StopReason.REFUSAL,
}


def block_to_wire(block: Any) -> dict[str, Any] | None:
    match block:
        case Text(text):
            return {"type": "text", "text": text}
        case ToolCall(id, name, input):
            return {"type": "tool_use", "id": id, "name": name, "input": input}
        case ToolResult(tool_call_id, content, is_error):
            return {
                "type": "tool_result",
                "tool_use_id": tool_call_id,
                "content": content,
                "is_error": is_error,
            }
        case Opaque(provider, data):
            return data if provider == NAME else None
    raise TypeError(f"Unknown block: {block!r}")


def request_to_wire(req: Request) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": req.model,
        "max_tokens": req.max_tokens,
        "messages": [
            {
                "role": m.role,
                "content": [w for b in m.content if (w := block_to_wire(b)) is not None],
            }
            for m in req.messages
        ],
    }
    if req.system:
        body["system"] = req.system
    if req.tools:
        body["tools"] = [
            {"name": t.name, "description": t.description, "input_schema": t.input_schema}
            for t in req.tools
        ]
    return body


def block_from_wire(data: dict[str, Any]) -> Text | ToolCall | Opaque:
    match data.get("type"):
        case "text":
            return Text(data["text"])
        case "tool_use":
            return ToolCall(data["id"], data["name"], data.get("input") or {})
        case _:
            # thinking blocks and anything else new: keep verbatim, send back as-is.
            return Opaque(NAME, data)


def response_from_wire(data: dict[str, Any]) -> Response:
    u = data.get("usage") or {}
    return Response(
        message=Message("assistant", [block_from_wire(b) for b in data.get("content", [])]),
        stop_reason=_STOP_REASONS.get(data.get("stop_reason") or "", StopReason.OTHER),
        usage=Usage(
            input_tokens=u.get("input_tokens") or 0,
            output_tokens=u.get("output_tokens") or 0,
            cache_read_tokens=u.get("cache_read_input_tokens") or 0,
            cache_write_tokens=u.get("cache_creation_input_tokens") or 0,
        ),
        model=data.get("model", ""),
        raw=data,
    )


class AnthropicProvider:
    name = NAME

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str = "https://api.anthropic.com",
        client: httpx.AsyncClient | None = None,
        timeout: float = 600.0,
    ):
        self._api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        self._base_url = base_url.rstrip("/")
        self._client = client or httpx.AsyncClient(timeout=timeout)

    async def complete(self, request: Request) -> Response:
        resp = await self._client.post(
            f"{self._base_url}/v1/messages",
            json=request_to_wire(request),
            headers={
                "x-api-key": self._api_key,
                "anthropic-version": API_VERSION,
                "content-type": "application/json",
            },
        )
        raise_for_status(NAME, resp)
        return response_from_wire(resp.json())

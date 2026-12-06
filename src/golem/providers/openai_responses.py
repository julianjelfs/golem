"""OpenAI's Responses API over raw HTTP, streamed: the second OpenAI adapter.

Chat Completions models a conversation as messages. The Responses API models
it as a list of *items*, each with its own type and id:

    input/output items   {"type": "message", "role": ..., "content": [{"type": "input_text"|"output_text", ...}]}
                         {"type": "function_call", "id": "fc_…", "call_id": "call_…", "name": ..., "arguments": "<JSON>"}
                         {"type": "function_call_output", "call_id": "call_…", "output": "..."}
                         {"type": "reasoning", "id": "rs_…", "summary": [...], "encrypted_content": "..."}

So a tool call isn't part of an assistant message: it's an item of its own, as
is its result. And the model's reasoning is an item too, which has to be sent
back on later requests, in place, for the model to keep its train of thought
across tool calls.

golem keeps conversation state itself (store=false), rather than chaining
requests by previous_response_id. The history is already ours (sessions,
summaries, switching models), and stored responses live on OpenAI's servers for
a month. Stateless means the reasoning comes back encrypted (encrypted_content),
and we return it unchanged.

Mapping onto golem's neutral messages:

    message item (assistant)  -> Text (its output_text parts, joined)
    function_call item        -> ToolCall(call_id, name, arguments)
    reasoning item            -> Opaque, sent back verbatim (only to this adapter, only for the model that wrote it)
    refusal part              -> stop reason REFUSAL

What doesn't fit: items have ids (msg_…, fc_…) and messages a `phase`, which
the docs ask to be sent back, and neutral Text and ToolCall blocks have nowhere
to put them. They ride along in one more Opaque block at the end of the message
("golem_item_ids"). Every other adapter ignores it.

Other differences from Chat Completions:
- the system prompt is `instructions`, not a message;
- function tools are flat ({"type": "function", "name": ...}), and strict by
  default, which golem's schemas (with optional parameters) aren't;
- streaming events are typed ("response.output_text.delta", ...), and the
  stream ends with response.completed / incomplete / failed, not [DONE];
- the final response object holds the whole output, so it, not the deltas, is
  what the Response is built from.
"""

from __future__ import annotations

import json
import os
from typing import Any, AsyncIterator

import httpx

from golem.messages import (
    BlockStop,
    Message,
    MessageStop,
    Opaque,
    Refusal,
    Request,
    Response,
    StopReason,
    StreamEvent,
    Text,
    TextDelta,
    ThinkingDelta,
    ToolCall,
    ToolCallDelta,
    ToolCallStart,
    ToolResult,
    Usage,
    current_effort,
)
from golem.providers.base import (
    ProviderError,
    StreamIncomplete,
    parse_tool_arguments,
    raise_for_status,
    rate_limits_from_headers,
)
from golem.providers.sse import SSEEvent, iter_sse

NAME = "openai"  # same account, key, prices and rate limits as Chat Completions
OPAQUE = "openai-responses"  # but its own blocks: Chat Completions can't use them
ITEM_IDS = "golem_item_ids"


# --- requests --------------------------------------------------------------------------------------


def _ids(message: Message) -> dict[str, Any]:
    for b in message.content:
        if isinstance(b, Opaque) and b.provider == OPAQUE and b.data.get("type") == ITEM_IDS:
            return b.data
    return {}


def input_to_wire(req: Request) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for m in req.messages:
        if m.role == "assistant":
            ids = _ids(m)
            texts = iter(ids.get("messages", []))
            for b in m.content:
                match b:
                    case Text(text) if text:
                        item: dict[str, Any] = {"type": "message", "role": "assistant",
                                                "content": [{"type": "output_text", "text": text}]}
                        if (known := next(texts, None)) is not None:
                            msg_id, phase = known
                            item |= {"id": msg_id} if msg_id else {}
                            item |= {"phase": phase} if phase else {}
                        out.append(item)
                    case ToolCall(id, name, args):
                        call = {"type": "function_call", "call_id": id, "name": name, "arguments": json.dumps(args)}
                        if fc_id := ids.get("calls", {}).get(id):
                            call["id"] = fc_id
                        out.append(call)
                    case Opaque(provider, data) if provider == OPAQUE and data.get("type") != ITEM_IDS:
                        out.append(data)  # reasoning: verbatim
            continue
        # A user turn: results first (they answer the calls just before), then anything said.
        text = []
        for b in m.content:
            if isinstance(b, ToolResult):
                content = f"Error: {b.content}" if b.is_error else b.content
                out.append({"type": "function_call_output", "call_id": b.tool_call_id, "output": content})
            elif isinstance(b, Text):
                text.append({"type": "input_text", "text": b.text})
        if text:
            out.append({"type": "message", "role": "user", "content": text})
    return out


def request_to_wire(req: Request) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": req.model,
        "input": input_to_wire(req),
        "max_output_tokens": req.max_tokens,
        "store": False,  # we keep the conversation; see the module docstring
        "include": ["reasoning.encrypted_content"],  # so reasoning can be sent back
    }
    if req.system:
        body["instructions"] = req.system
    reasoning: dict[str, Any] = {}
    if level := current_effort(req.messages):
        reasoning["effort"] = level  # which levels a model takes varies; the API says if one doesn't
    if req.show_thinking:
        reasoning["summary"] = "auto"
    if reasoning:
        body["reasoning"] = reasoning
    if req.tools:
        body["tools"] = [
            {"type": "function", "name": t.name, "description": t.description, "parameters": t.input_schema,
             "strict": False}  # strict is the default here, and needs every property required
            for t in req.tools
        ]
    return body


# --- responses ------------------------------------------------------------------------------------


def _message_text(item: dict[str, Any]) -> tuple[str, str]:
    text = "".join(p.get("text", "") for p in item.get("content") or [] if p.get("type") == "output_text")
    refusal = "".join(p.get("refusal", "") for p in item.get("content") or [] if p.get("type") == "refusal")
    return text, refusal


def block_from_item(item: dict[str, Any]) -> Text | ToolCall | Opaque | None:
    match item.get("type"):
        case "message":
            text, _ = _message_text(item)
            return Text(text) if text else None
        case "function_call":
            return ToolCall(item.get("call_id", ""), item.get("name", ""), parse_tool_arguments(item.get("arguments", "")))
        case "reasoning":
            return Opaque(OPAQUE, item)
    return None  # a hosted tool's item, say: nothing golem asked for


def response_from_wire(data: dict[str, Any]) -> Response:
    output = data.get("output") or []
    blocks: list[Any] = []
    ids: dict[str, Any] = {"type": ITEM_IDS, "messages": [], "calls": {}}
    refusals = []
    for item in output:
        block = block_from_item(item)
        if item.get("type") == "message":
            _, refusal = _message_text(item)
            if refusal:
                refusals.append(refusal)
            if block is not None:
                ids["messages"].append([item.get("id"), item.get("phase")])
        elif item.get("type") == "function_call" and item.get("id"):
            ids["calls"][item.get("call_id", "")] = item["id"]
        if block is not None:
            blocks.append(block)
    if ids["messages"] or ids["calls"]:
        blocks.append(Opaque(OPAQUE, ids))

    status = data.get("status") or ""
    reason = (data.get("incomplete_details") or {}).get("reason") or ""
    refusal = None
    if status == "incomplete":
        stop = {"max_output_tokens": StopReason.MAX_TOKENS, "content_filter": StopReason.REFUSAL}.get(reason, StopReason.OTHER)
        if stop is StopReason.REFUSAL:
            refusal = Refusal("content_filter", None)
    elif status == "completed":
        stop = StopReason.TOOL_USE if any(isinstance(b, ToolCall) for b in blocks) else StopReason.END_TURN
    else:
        stop = StopReason.OTHER
    if refusals:  # the model declining: a refusal part, though the status says completed
        stop, refusal = StopReason.REFUSAL, Refusal(None, "".join(refusals))

    u = data.get("usage") or {}
    cached = (u.get("input_tokens_details") or {}).get("cached_tokens") or 0
    return Response(
        message=Message("assistant", blocks),
        stop_reason=stop,
        raw_stop_reason=reason or status,
        refusal=refusal,
        usage=Usage(
            input_tokens=(u.get("input_tokens") or 0) - cached,  # includes cached tokens; ours doesn't
            output_tokens=u.get("output_tokens") or 0,  # includes reasoning, which is billed as output
            cache_read_tokens=cached,
        ),
        model=data.get("model", ""),
        raw=data,
    )


# --- streaming ------------------------------------------------------------------------------------


def _error(provider_error: dict[str, Any] | None) -> ProviderError:
    e = provider_error or {}
    kind = f"{e.get('type') or ''} {e.get('code') or ''}"
    status = 429 if "rate_limit" in kind else 500 if ("server_error" in kind or not kind.strip()) else 400
    return ProviderError(NAME, status, json.dumps(e))


class _StreamState:
    """Neutral events from typed stream events; the Response from the final response object."""

    def __init__(self) -> None:
        self.done = False

    def feed(self, sse: SSEEvent) -> list[StreamEvent]:
        if sse.data.strip() == "[DONE]":
            return []
        data = json.loads(sse.data)
        # Block indices are output_index: where the item is in the output, so in the message.
        match data.get("type"):
            case "response.output_item.added":
                item = data.get("item") or {}
                if item.get("type") == "function_call":
                    return [ToolCallStart(data["output_index"], item.get("call_id", ""), item.get("name", ""))]
            case "response.output_text.delta":
                return [TextDelta(data["output_index"], data.get("delta", ""))] if data.get("delta") else []
            case "response.function_call_arguments.delta":
                return [ToolCallDelta(data["output_index"], data.get("delta", ""))] if data.get("delta") else []
            case "response.reasoning_summary_text.delta":
                return [ThinkingDelta(data["output_index"], data.get("delta", ""))] if data.get("delta") else []
            case "response.output_item.done":
                block = block_from_item(data.get("item") or {})
                return [BlockStop(data["output_index"], block)] if block is not None else []
            case "response.completed" | "response.incomplete":
                self.done = True
                return [MessageStop(response_from_wire(data.get("response") or {}))]
            case "response.failed":
                self.done = True
                raise _error((data.get("response") or {}).get("error"))
            case "error":
                self.done = True
                raise _error(data)
        return []  # created, in_progress, content parts, the .done twins of deltas: nothing new


class OpenAIResponsesProvider:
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
            raise ValueError("golem doesn't use the Responses API's context management; manage context client-side")
        body = request_to_wire(request) | {"stream": True}
        async with self._client.stream(
            "POST",
            f"{self._base_url}/v1/responses",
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
                if state.done:
                    break
            if not state.done:
                raise StreamIncomplete(NAME, "stream ended before the response was complete")

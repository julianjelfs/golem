"""Anthropic Messages API over raw HTTP, streamed."""

from __future__ import annotations

import json
import os
from typing import Any, AsyncIterator

import httpx

from golem.messages import (
    BlockStop,
    Effort,
    Fallback,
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
    UsageUpdate,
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

NAME = "anthropic"
API_VERSION = "2026-10-21"

_STOP_REASONS = {
    "end_turn": StopReason.END_TURN,
    "stop_sequence": StopReason.END_TURN,
    "tool_use": StopReason.TOOL_USE,
    "max_tokens": StopReason.MAX_TOKENS,
    "refusal": StopReason.REFUSAL,
    "pause_turn": StopReason.PAUSE_TURN,
    "model_context_window_exceeded": StopReason.CONTEXT_WINDOW,
    "compaction": StopReason.COMPACTION,
}

CONTEXT_EDITING_BETA = "context-management-2025-06-27"
COMPACTION_BETA = "compact-2026-09-04"
TASK_BUDGET_BETA = "task-budgets-2026-03-13"
FALLBACK_BETA = "server-side-fallback-2026-07-01"
EFFORT_BETA = "mid-conversation-output-config-2026-07-01"
# Effort and thinking differ by model. From the model docs, 2026-12:
# - these take an effort change part-way through a conversation (a system
#   message in `messages`), which keeps the prompt cache; on the rest, changing
#   the request's effort restarts it
PER_MESSAGE_EFFORT = frozenset({
    "claude-fable-5-2", "claude-mythos-5-2", "claude-fable-5-1", "claude-mythos-5-1",
    "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5", "claude-haiku-5-5",
})
# - these have no xhigh: the nearest below is used
NO_XHIGH = frozenset({"claude-opus-4-6", "claude-sonnet-4-6"})
# - these have neither effort nor adaptive thinking (they take a fixed thinking
#   budget, which golem doesn't use)
NO_EFFORT = frozenset({"claude-haiku-4-5"})
# Models that take server-side refusal fallbacks. Others reject the parameter.
FALLBACK_MODELS = frozenset({"claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5"})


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
        case Effort():
            return None  # sent as a message of its own, or as the request's effort
    raise TypeError(f"Unknown block: {block!r}")


CACHE = {"type": "ephemeral"}  # the default 5-minute lifetime, refreshed by every read


def request_to_wire(
    req: Request, eager_input_streaming: bool = False, cache: bool = False, fallbacks: str | None = None
) -> dict[str, Any]:
    """The Messages API body for `req`.

    With `cache`, two cache breakpoints: one at the end of the system prompt and
    one on the last block of the conversation. The API renders tools, then
    system, then messages, and caches by exact prefix, so the first covers the
    tools and system prompt (identical on every request) and the second the
    whole conversation so far: the next request finds it and pays the cache-read
    price for everything up to there, and only the new turn at full price.
    That relies on everything before the breakpoint being byte-identical from
    one request to the next; see tests/test_caching.py.
    """
    per_message = req.model in PER_MESSAGE_EFFORT
    body: dict[str, Any] = {"model": req.model, "max_tokens": req.max_tokens, "messages": []}
    for m in req.messages:
        if per_message:
            # Each change goes just before the message it applies from, as a system
            # message of its own, and stays there on every later request.
            body["messages"] += [
                {"role": "system", "content": [], "output_config": {"effort": b.level}}
                for b in m.content if isinstance(b, Effort)
            ]
        body["messages"].append(
            {"role": m.role, "content": [w for b in m.content if (w := block_to_wire(b)) is not None]}
        )
    if req.model not in NO_EFFORT:
        # Adaptive: the model decides how much to think, steered by effort. The
        # only mode current models accept (a fixed budget_tokens is a 400), and
        # the one some earlier models need asking for, or they don't think at all.
        body["thinking"] = {"type": "adaptive"} | ({"display": "summarized"} if req.show_thinking else {})
        level = current_effort(req.messages)
        if level and not per_message:
            # A change restarts the prompt cache here, but it's the only way.
            output_config(body)["effort"] = "high" if level == "xhigh" and req.model in NO_XHIGH else level
    if req.system:
        if cache:
            body["system"] = [{"type": "text", "text": req.system, "cache_control": CACHE}]
        else:
            body["system"] = req.system
    if req.tools:
        body["tools"] = [
            {"name": t.name, "description": t.description, "input_schema": t.input_schema}
            | ({"eager_input_streaming": True} if eager_input_streaming else {})
            for t in req.tools
        ]
    if req.server_clearing and not req.compact:  # the API refuses both on one request
        c = req.server_clearing
        body["context_management"] = {"edits": [{
            "type": "clear_tool_uses_20250919",
            "trigger": {"type": "input_tokens", "value": c.trigger},
            "keep": {"type": "tool_uses", "value": c.keep},
            "clear_at_least": {"type": "input_tokens", "value": c.clear_at_least},
        }]}
    if req.task_budget and req.compact is None:
        output_config(body)["task_budget"] = {"type": "tokens", "total": req.task_budget}
    if req.compact is not None:
        body["compaction"] = {"type": "summarize"} | ({"instructions": req.compact} if req.compact else {})
    if uses_fallbacks(req, fallbacks):
        body["fallbacks"] = fallbacks
    if cache:
        _mark_last_block(body["messages"])
    return body


def output_config(body: dict[str, Any]) -> dict[str, Any]:
    return body.setdefault("output_config", {})


def is_compaction(block: Any) -> bool:
    return isinstance(block, Opaque) and block.provider == NAME and block.data.get("type") == "compaction"


def uses_fallbacks(req: Request, fallbacks: str | None) -> bool:
    """Whether to ask for server-side fallbacks: if configured, the model takes them, and it's an ordinary call."""
    return bool(fallbacks) and req.model in FALLBACK_MODELS and req.compact is None


def betas(req: Request, fallbacks: str | None = None) -> list[str]:
    """Beta features the request uses. A compaction block needs its beta on every request that carries it."""
    out = []
    carries_fallback = any(
        isinstance(b, Opaque) and b.provider == NAME and b.data.get("type") == "fallback"
        for m in req.messages for b in m.content
    )
    if uses_fallbacks(req, fallbacks) or carries_fallback:
        out.append(FALLBACK_BETA)
    if req.server_clearing and not req.compact:
        out.append(CONTEXT_EDITING_BETA)
    if req.compact is not None or any(is_compaction(b) for m in req.messages for b in m.content):
        out.append(COMPACTION_BETA)
    if req.task_budget and req.compact is None:
        out.append(TASK_BUDGET_BETA)
    if req.model in PER_MESSAGE_EFFORT and any(isinstance(b, Effort) for m in req.messages for b in m.content):
        out.append(EFFORT_BETA)
    return out


def _mark_last_block(messages: list[dict[str, Any]]) -> None:
    """Put a breakpoint on the conversation's last block (a copy: never mutate preserved blocks)."""
    if not messages or not messages[-1]["content"]:
        return
    content = messages[-1]["content"]
    last = content[-1]
    if last.get("type") == "text" and not last.get("text"):
        return  # the API refuses cache_control on an empty text block
    content[-1] = {**last, "cache_control": CACHE}


def block_from_wire(data: dict[str, Any]) -> Text | ToolCall | Opaque:
    match data.get("type"):
        case "text":
            return Text(data["text"])
        case "tool_use":
            return ToolCall(data["id"], data["name"], data.get("input") or {})
        case _:
            # thinking blocks and anything else new: keep verbatim, send back as-is.
            return Opaque(NAME, data)


def usage_from_wire(u: dict[str, Any]) -> Usage:
    # When the API made more than one model call for a request (compaction), the
    # top-level counts don't cover them all; the iterations do.
    if u.get("iterations"):
        return sum((usage_from_wire({k: v for k, v in i.items() if k != "iterations"}) for i in u["iterations"]), Usage())
    return Usage(
        input_tokens=u.get("input_tokens") or 0,
        output_tokens=u.get("output_tokens") or 0,
        cache_read_tokens=u.get("cache_read_input_tokens") or 0,
        cache_write_tokens=u.get("cache_creation_input_tokens") or 0,
    )


def response_from_wire(data: dict[str, Any]) -> Response:
    raw_stop = data.get("stop_reason") or ""
    stop = _STOP_REASONS.get(raw_stop, StopReason.OTHER)
    details = data.get("stop_details") or {}
    content = data.get("content", [])
    fallbacks = [
        Fallback((b.get("from") or {}).get("model", "?"), (b.get("to") or {}).get("model", "?"))
        for b in content if b.get("type") == "fallback"
    ]
    return Response(
        message=Message("assistant", [block_from_wire(b) for b in _echoable(content)]),
        stop_reason=stop,
        usage=usage_from_wire(data.get("usage") or {}),
        model=data.get("model", ""),
        raw=data,
        raw_stop_reason=raw_stop,
        refusal=Refusal(details.get("category"), details.get("explanation"), details.get("recommended_model"))
        if stop is StopReason.REFUSAL else None,
        fallbacks=fallbacks,
    )


def _echoable(content: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The blocks that may be sent back, after a model declined part-way and another took over.

    The declined model's partial text stays, and so does each `fallback` block,
    exactly where it was: the API uses its position. But thinking, tool calls,
    and server tool calls without their results from before the last switch
    must not be echoed back: the API rejects them. The declined model's tool
    calls were never going to run anyway.
    """
    last = max((i for i, b in enumerate(content) if b.get("type") == "fallback"), default=-1)
    if last < 0:
        return content
    results = {b.get("tool_use_id") for b in content if b.get("type", "").endswith("_tool_result")}
    keep = []
    for i, b in enumerate(content):
        kind = b.get("type", "")
        if i < last and not (
            kind in ("text", "fallback")
            or kind.endswith("_tool_result")
            or (kind == "server_tool_use" and b.get("id") in results)
        ):
            continue
        keep.append(b)
    return keep


class _StreamState:
    """Rebuilds the non-streaming response body from stream events.

    The finished body goes through response_from_wire, so streaming and
    non-streaming share one parser and can't drift apart.
    """

    def __init__(self) -> None:
        self.message: dict[str, Any] = {}
        self.blocks: dict[int, dict[str, Any]] = {}
        self.json_parts: dict[int, list[str]] = {}
        self.done = False

    def feed(self, sse: SSEEvent) -> list[StreamEvent]:
        data = json.loads(sse.data)
        match data.get("type"):
            case "message_start":
                self.message = dict(data["message"])
                return [self._usage()]
            case "content_block_start":
                i, block = data["index"], dict(data["content_block"])
                self.blocks[i] = block
                if block.get("type") == "tool_use":
                    self.json_parts[i] = []
                    return [ToolCallStart(i, block["id"], block["name"])]
                return []
            case "content_block_delta":
                return self._delta(data["index"], data["delta"])
            case "content_block_stop":
                i = data["index"]
                block = self.blocks[i]
                if i in self.json_parts:
                    block["input"] = parse_tool_arguments("".join(self.json_parts.pop(i)))
                return [BlockStop(i, block_from_wire(block))]
            case "message_delta":
                self.message.update(data.get("delta") or {})
                usage = self.message.setdefault("usage", {})
                # message_delta usage is cumulative; null means "unchanged".
                usage.update({k: v for k, v in (data.get("usage") or {}).items() if v is not None})
                return [self._usage()]
            case "message_stop":
                self.message["content"] = [self.blocks[i] for i in sorted(self.blocks)]
                self.done = True
                return [MessageStop(response_from_wire(self.message))]
            case "error":
                raise _stream_error(data.get("error") or {})
            case _:
                return []  # ping, and anything added after this was written

    def _usage(self) -> UsageUpdate:
        return UsageUpdate(usage_from_wire(self.message.get("usage") or {}), self.message.get("model", ""))

    def _delta(self, i: int, delta: dict[str, Any]) -> list[StreamEvent]:
        block = self.blocks[i]
        match delta.get("type"):
            case "text_delta":
                block["text"] = block.get("text", "") + delta["text"]
                return [TextDelta(i, delta["text"])]
            case "input_json_delta":
                self.json_parts[i].append(delta["partial_json"])
                return [ToolCallDelta(i, delta["partial_json"])]
            case "thinking_delta":
                block["thinking"] = block.get("thinking", "") + delta["thinking"]
                return [ThinkingDelta(i, delta["thinking"])] if delta["thinking"] else []
            case "citations_delta":
                block.setdefault("citations", []).append(delta["citation"])
                return []
            case _:
                # thinking_delta, signature_delta and future string deltas: append each
                # field onto the block, so opaque blocks are rebuilt exactly.
                for key, value in delta.items():
                    if key == "type":
                        continue
                    if isinstance(value, str):
                        block[key] = block.get(key, "") + value
                    else:
                        block[key] = value
                return []


_ERROR_STATUS = {"overloaded_error": 529, "rate_limit_error": 429, "api_error": 500}


def _stream_error(error: dict[str, Any]) -> ProviderError:
    status = _ERROR_STATUS.get(error.get("type", ""), 400)
    return ProviderError(NAME, status, json.dumps(error))


class AnthropicProvider:
    name = NAME

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str = "https://api.anthropic.com",
        client: httpx.AsyncClient | None = None,
        timeout: float = 600.0,
        eager_input_streaming: bool = True,
        prompt_caching: bool = True,
        fallbacks: str | None = None,
    ):
        self._cache = prompt_caching
        # Server-side refusal fallbacks: "default" lets the API pick a model to
        # answer, by refusal category, when the one asked declines. None: off.
        self._fallbacks = fallbacks
        # Stream tool inputs as they're generated rather than buffering them
        # server-side; matters when the input is a whole file for write_file.
        # The API stops validating them, which our tool layer already does.
        self._eager = eager_input_streaming
        self._api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        self._base_url = base_url.rstrip("/")
        self._client = client or httpx.AsyncClient(timeout=timeout)

    async def stream(self, request: Request) -> AsyncIterator[StreamEvent]:
        body = request_to_wire(request, self._eager, self._cache, self._fallbacks) | {"stream": True}
        headers = {
            "x-api-key": self._api_key,
            "anthropic-version": API_VERSION,
            "content-type": "application/json",
        }
        if beta := betas(request, self._fallbacks):
            headers["anthropic-beta"] = ",".join(beta)
        async with self._client.stream(
            "POST", f"{self._base_url}/v1/messages", json=body, headers=headers
        ) as resp:
            await raise_for_status(NAME, resp)
            if limits := rate_limits_from_headers(resp.headers):
                yield limits
            state = _StreamState()
            async for sse in iter_sse(resp.aiter_lines()):
                for event in state.feed(sse):
                    yield event
            if not state.done:
                raise StreamIncomplete(NAME, "stream ended before message_stop")

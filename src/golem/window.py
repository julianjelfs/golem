"""Keeping a long conversation inside the context window.

How full is it? The last response's usage says exactly how big that request
was (input, cache reads and cache writes) and the reply adds its output, so
their sum is the start of the next request. Anything appended since (tool
results, a new prompt) is estimated at four characters a token.

What to do as it fills, by `context.strategy`:

  clear      Replace old tool results with a placeholder, keeping the calls so the
             model knows they happened. Old file reads and command output are
             most of a long session's bulk.
  summarise  At the start of a turn, have a model summarise the whole history
             and carry on from the summary alone. Within a turn, clear.
  server     Anthropic only: the API clears old tool results itself on every
             request, and at the start of a turn golem asks it for a summary
             (on-demand compaction) if that wasn't enough.
  auto       summarise. (evals/context_strategies.py is why: offline, it's the
             one that both stays cheap and remembers. server may beat it; that
             needs the --live run.)
  off        Nothing. The conversation fails when it no longer fits.

Two things shape all of them.

Every edit to history throws away the prompt cache from that point on, so
edits are made in batches, well past the trigger, rather than a little each
call: clearing goes down to half the trigger, and not at all if that wouldn't
free at least a fifth of it.

On current Anthropic models a thinking block is tied to the exact history
that produced it ("preserved thinking"). Change an earlier message and every
later thinking block is invalid: the API rejects the request or drops them.
So client-side clearing also removes thinking from the first edited message
onwards (removing a trailing run of thinking is allowed), and summarising
replaces the whole history rather than keeping the recent turns verbatim,
whose thinking would no longer match. Server-side clearing and compaction
don't count as edits, because the history golem sends is unchanged.
"""

from __future__ import annotations

import json
import re
import tomllib
from contextlib import aclosing
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any, Mapping

from golem.messages import (
    Message,
    MessageStop,
    Opaque,
    Request,
    Response,
    ServerClearing,
    StopReason,
    Text,
    ToolCall,
    ToolResult,
    ToolSpec,
    Usage,
)
from golem.providers.base import Provider

STRATEGIES = ("auto", "server", "summarise", "clear", "off")
CHARS_PER_TOKEN = 4  # rough, and deliberately on the generous side for code and JSON
_DATED = re.compile(r"-(\d{4}-\d{2}-\d{2}|\d{8})$")

CLEARED = "[Cleared to save context: this result was {chars:,} characters. Run the tool again if you need it.]"
MIN_CLEARABLE = 1000  # characters; smaller results aren't worth a placeholder

SUMMARY_INSTRUCTIONS = """\
You are summarising a conversation between a user and golem, a coding agent, so that golem \
can carry on the work from your summary alone: the history it replaces will be gone.

Keep:
- the user's goals, and every instruction, constraint or preference they stated
- decisions made, and why
- files read or changed (with paths) and what matters about them
- commands run and their outcomes; errors met and how they were resolved
- what is done, what is in progress, and what comes next
- anything the user asked to be remembered

Quote exact names, paths, values and error messages. Drop pleasantries and anything \
superseded. Write notes for golem, not a reply to the user. Do not call tools; respond \
with the summary only."""

SUMMARY_HEADER = "<summary>\n{summary}\n</summary>\n\n" \
    "The conversation so far was summarised above to save context. Earlier tool output is " \
    "gone: read files again if you need their contents."


def context_size(usage: Usage) -> int:
    """Tokens the next request starts with: this one's prompt plus the reply."""
    return usage.input_tokens + usage.cache_read_tokens + usage.cache_write_tokens + usage.output_tokens


def format_tokens(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.3g}M"
    if n >= 1000:
        return f"{n / 1000:.3g}k"
    return str(n)


# --- windows -----------------------------------------------------------------------------


class ContextWindows:
    def __init__(self, windows: dict[str, dict[str, int]] | None = None):
        self.windows = windows or {}

    @classmethod
    def load(cls, *extra: Path) -> ContextWindows:
        """The packaged table, with each file in `extra` (if it exists) merged over it."""
        sources = [resources.files("golem").joinpath("models.toml").read_text("utf-8")]
        sources += [p.read_text("utf-8") for p in extra if p.is_file()]
        windows: dict[str, dict[str, int]] = {}
        for text in sources:
            for provider, models in tomllib.loads(text).items():
                windows.setdefault(provider, {}).update({k: int(v) for k, v in models.items()})
        return cls(windows)

    def find(self, provider: str, model: str) -> int | None:
        table = self.windows.get(provider, {})
        return table.get(model) or table.get(_DATED.sub("", model))


def user_models_path(env: Mapping[str, str]) -> Path:
    base = env.get("XDG_CONFIG_HOME") or str(Path(env.get("HOME", "~")).expanduser() / ".config")
    return Path(base) / "golem" / "models.toml"


# --- estimating -----------------------------------------------------------------------------


def _block_chars(block: Any) -> int:
    match block:
        case Text(text):
            return len(text)
        case ToolCall(_, name, input):
            return len(name) + len(json.dumps(input))
        case ToolResult(_, content, _):
            return len(content)
        case Opaque(_, data):
            # Thinking text (often empty: it isn't shown by default) or a compaction summary.
            # Signatures are carried, not read, so they don't count.
            return len(data.get("thinking") or data.get("content") or data.get("text") or "")
    return 0


def estimate_tokens(messages: list[Message], system: str | None = None, tools: list[ToolSpec] = ()) -> int:
    chars = len(system or "") + sum(len(t.description) + len(json.dumps(t.input_schema)) for t in tools)
    chars += sum(_block_chars(b) for m in messages for b in m.content)
    return chars // CHARS_PER_TOKEN


@dataclass
class Breakdown:
    """Where the context goes, by estimate: for /context."""

    system: int = 0
    tools: int = 0
    text: int = 0
    tool_calls: int = 0
    tool_results: int = 0
    cleared_results: int = 0  # how many results are placeholders now
    thinking_blocks: int = 0
    summaries: int = 0


def breakdown(messages: list[Message], system: str | None, tools: list[ToolSpec]) -> Breakdown:
    b = Breakdown(system=len(system or "") // CHARS_PER_TOKEN, tools=estimate_tokens([], None, tools))
    for m in messages:
        for block in m.content:
            n = _block_chars(block) // CHARS_PER_TOKEN
            match block:
                case Text():
                    b.text += n
                    b.summaries += block.text.startswith("<summary>")
                case ToolCall():
                    b.tool_calls += n
                case ToolResult():
                    b.tool_results += n
                    b.cleared_results += block.content.startswith("[Cleared to save context")
                case Opaque(_, data) if data.get("type") == "compaction":
                    b.text += n
                    b.summaries += 1
                case Opaque(_, data) if data.get("type") in ("thinking", "redacted_thinking"):
                    b.thinking_blocks += 1
    return b


# --- editing ------------------------------------------------------------------------------


def _is_thinking(block: Any) -> bool:
    return isinstance(block, Opaque) and block.data.get("type") in ("thinking", "redacted_thinking")


def drop_thinking_from(messages: list[Message], start: int) -> list[Message]:
    """Remove thinking blocks from messages[start:]: they were produced from a history that's changed."""
    out = list(messages[:start])
    for m in messages[start:]:
        kept = [b for b in m.content if not _is_thinking(b)]
        out.append(m if len(kept) == len(m.content) else Message(m.role, kept or [Text("(thinking omitted)")]))
    return out


@dataclass(frozen=True)
class Cleared:
    messages: list[Message]
    results: int  # how many were cleared
    tokens: int  # roughly how many tokens that freed


def clear_tool_results(messages: list[Message], keep: int, free: int, at_least: int) -> Cleared | None:
    """Clear the oldest tool results, keeping the newest `keep`, until about `free` tokens are freed.

    None if clearing everything allowed would free less than `at_least`: not
    worth throwing away the cache for.
    """
    positions = [(i, j) for i, m in enumerate(messages) for j, b in enumerate(m.content)
                 if isinstance(b, ToolResult) and not b.content.startswith("[Cleared")]
    candidates = positions[: max(0, len(positions) - keep)]
    chosen, freed = [], 0
    for i, j in candidates:
        result = messages[i].content[j]
        if len(result.content) < MIN_CLEARABLE:
            continue
        chosen.append((i, j))
        freed += (len(result.content) - len(CLEARED)) // CHARS_PER_TOKEN
        if freed >= free:
            break
    if not chosen or freed < at_least:
        return None
    edited = [Message(m.role, list(m.content)) for m in messages]
    for i, j in chosen:
        old = edited[i].content[j]
        edited[i].content[j] = ToolResult(old.tool_call_id, CLEARED.format(chars=len(old.content)), old.is_error)
    return Cleared(drop_thinking_from(edited, chosen[0][0]), len(chosen), freed)


def render_transcript(messages: list[Message], result_chars: int = 20_000) -> str:
    """The conversation as plain text, for a summariser.

    Plain text rather than the messages themselves: the summariser may be a
    different (cheaper) model, which can't read another model's thinking.
    Tool results go in whole, up to the same 20,000 characters tools are
    capped at anyway. Trimming them harder saves little on a cheap model and
    loses whatever was in the middle, which is where the eval's facts were.
    """
    lines = []
    for m in messages:
        for block in m.content:
            match block:
                case Text(text) if text.strip():
                    lines.append(f"{m.role.upper()}: {text}")
                case ToolCall(_, name, input):
                    lines.append(f"TOOL CALL: {name}({json.dumps(input, ensure_ascii=False)})")
                case ToolResult(_, content, is_error):
                    if len(content) > result_chars:
                        half = result_chars // 2
                        content = f"{content[:half]}\n[… {len(content) - result_chars:,} characters …]\n{content[-half:]}"
                    lines.append(f"TOOL {'ERROR' if is_error else 'RESULT'}: {content}")
                case Opaque(_, data) if data.get("type") == "compaction":
                    lines.append(f"EARLIER SUMMARY: {data.get('content', '')}")
    return "\n\n".join(lines)


# --- the manager ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ContextEvent:
    """Context management did something: for the UI to say so."""

    kind: str  # cleared | summarised | compacted | server_cleared | failed
    detail: str
    before: int | None = None  # estimated tokens before and after
    after: int | None = None


async def _complete(provider: Provider, request: Request) -> Response:
    async with aclosing(provider.stream(request)) as events:
        async for event in events:
            if isinstance(event, MessageStop):
                return event.response
    raise RuntimeError("stream ended without a response")


@dataclass
class ContextManager:
    provider: str  # which provider's API: decides what `auto` and `server` mean
    windows: ContextWindows = field(default_factory=ContextWindows)
    strategy: str = "auto"
    trigger: int = 150_000
    keep: int = 4
    window_override: int | None = None
    summary_model: str | None = None  # None: the conversation's own model
    summary_provider: Provider | None = None  # None: the conversation's own provider
    # What we last measured, and for which conversation and how much of it.
    _measured: tuple[int, int, int] | None = field(default=None, repr=False)  # (id, messages, tokens)

    @property
    def effective(self) -> str:
        if self.strategy == "auto":
            return "summarise"
        if self.strategy == "server" and self.provider != "anthropic":
            return "clear"  # nothing server-side to use; the closest client-side equivalent
        return self.strategy

    def window(self, model: str) -> int | None:
        return self.window_override or self.windows.find(self.provider, model)

    def trigger_for(self, model: str) -> int:
        window = self.window(model)
        return min(self.trigger, int(window * 0.8)) if window else self.trigger

    # -- measuring

    def observe(self, messages: list[Message], response: Response) -> list[ContextEvent]:
        """Record the size of a request that just completed (its reply already appended)."""
        self._measured = (id(messages), len(messages), context_size(response.usage))
        events = []
        cm = response.raw.get("context_management") if isinstance(response.raw, dict) else None
        for edit in (cm or {}).get("applied_edits") or []:
            if edit.get("type") == "clear_tool_uses_20250919":
                events.append(ContextEvent(
                    "server_cleared",
                    f"the API cleared {edit.get('cleared_tool_uses', 0)} old tool results "
                    f"({edit.get('cleared_input_tokens', 0):,} tokens) before the model read them"))
        return events

    def size(self, messages: list[Message], system: str | None = None, tools: list[ToolSpec] = ()) -> tuple[int, bool]:
        """Tokens in a request made now, and whether that's measured (True) or only estimated."""
        if self._measured and self._measured[0] == id(messages) and self._measured[1] <= len(messages):
            _, counted, tokens = self._measured
            return tokens + estimate_tokens(messages[counted:]), counted == len(messages)
        return estimate_tokens(messages, system, tools), False

    def gauge(self, messages: list[Message], model: str, system: str | None = None, tools: list[ToolSpec] = ()) -> str:
        """`context 45k of 1M (5%)`, for the footer; `≈` when it's only an estimate."""
        tokens, measured = self.size(messages, system, tools)
        window = self.window(model)
        text = f"context {'' if measured else '≈'}{format_tokens(tokens)}"
        return text + (f" of {format_tokens(window)} ({tokens / window:.0%})" if window else "")

    def forget(self) -> None:
        self._measured = None

    # -- acting

    def server_clearing(self, model: str) -> ServerClearing | None:
        if self.effective != "server":
            return None
        trigger = self.trigger_for(model)
        return ServerClearing(trigger=trigger, keep=self.keep, clear_at_least=trigger // 5)

    def before_call(self, conversation, model: str, system: str | None, tools: list[ToolSpec]) -> list[ContextEvent]:
        """Called before every model call: clear old tool results if we're past the trigger.

        With `summarise`, the summary at the next turn boundary is the plan, so
        clearing waits until it's needed to stay inside the window: halfway
        from the trigger to the window. Clearing at the trigger would keep every
        turn under it and the summary would never happen.
        """
        if self.effective not in ("clear", "summarise"):
            return []
        trigger = self.trigger_for(model)
        size, _ = self.size(conversation.messages, system, tools)
        if self.effective == "summarise":
            window = self.window(model)
            if size <= (trigger + window) // 2 if window else size <= trigger * 3 // 2:
                return []
        elif size <= trigger:
            return []
        cleared = clear_tool_results(conversation.messages, self.keep, free=size - trigger // 2, at_least=trigger // 5)
        if cleared is None:
            return []
        conversation.rewrite(cleared.messages)
        self._measured = (id(conversation.messages), len(conversation.messages), size - cleared.tokens)
        return [ContextEvent("cleared", f"cleared {cleared.results} old tool results", size, size - cleared.tokens)]

    async def at_turn_start(
        self, conversation, provider: Provider, model: str, system: str | None, tools: list[ToolSpec]
    ) -> list[ContextEvent]:
        """Called when a new prompt has just been added: summarise if we're past the trigger.

        Only between complete turns: the history before the new prompt must end
        with a reply, not a tool call still waiting for its result.
        """
        if self.effective not in ("summarise", "server"):
            return []
        messages = conversation.messages
        size, _ = self.size(messages, system, tools)
        if size <= self.trigger_for(model) or not _at_boundary(messages):
            return []
        history, prompt = messages[:-1], messages[-1]
        if self.effective == "server":
            return await self._compact(conversation, provider, model, system, tools, history, prompt, size)
        return await self._summarise(conversation, provider, model, history, prompt, size)

    async def _summarise(self, conversation, provider, model, history, prompt, size) -> list[ContextEvent]:
        request = Request(
            model=self.summary_model or model,
            system=SUMMARY_INSTRUCTIONS,
            messages=[Message.user(render_transcript(history))],
            max_tokens=16000,
        )
        try:
            response = await _complete(self.summary_provider or provider, request)
        except Exception as e:  # noqa: BLE001 - carry on unsummarised; clearing still applies
            return [ContextEvent("failed", f"couldn't summarise the conversation ({e}); carrying on without")]
        summary = response.message.text.strip()
        if response.stop_reason is not StopReason.END_TURN or not summary:
            return [ContextEvent("failed", f"the summary didn't come back ({response.stop_reason.value}); carrying on without")]
        new = [Message("user", [Text(SUMMARY_HEADER.format(summary=summary)), *prompt.content])]
        conversation.rewrite(new)
        self.forget()
        after = estimate_tokens(new)
        return [ContextEvent("summarised", f"summarised {len(history)} messages", size, after)]

    async def _compact(self, conversation, provider, model, system, tools, history, prompt, size) -> list[ContextEvent]:
        from golem.providers.anthropic import is_compaction

        # Same model, system prompt and tools as the conversation: the summary is
        # written in its context, and the API checks they match.
        request = Request(model=model, system=system, tools=tools, messages=history,
                          max_tokens=16000, compact=SUMMARY_INSTRUCTIONS)
        try:
            response = await _complete(provider, request)
        except Exception as e:  # noqa: BLE001
            return [ContextEvent("failed", f"compaction failed ({e}); carrying on without")]
        blocks = [b for b in response.message.content if is_compaction(b)]
        if response.stop_reason is not StopReason.COMPACTION or not blocks:
            reason = response.raw.get("stop_reason", "?") if isinstance(response.raw, dict) else "?"
            return [ContextEvent("failed", f"compaction returned no summary ({reason}); carrying on without")]
        new = [Message("assistant", [blocks[0]]), prompt]
        conversation.rewrite(new)
        self.forget()
        return [ContextEvent("compacted", f"the API summarised {len(history)} messages", size, estimate_tokens(new))]


def _at_boundary(messages: list[Message]) -> bool:
    if len(messages) < 2:
        return False
    prompt, before = messages[-1], messages[-2]
    return (prompt.role == "user" and not any(isinstance(b, ToolResult) for b in prompt.content)
            and before.role == "assistant" and not before.tool_calls)


def describe(manager: ContextManager, messages: list[Message], model: str,
             system: str | None, tools: list[ToolSpec]) -> str:
    """The context window section of /context."""
    tokens, measured = manager.size(messages, system, tools)
    window = manager.window(model)
    b = breakdown(messages, system, tools)
    strategy = manager.strategy if manager.strategy == manager.effective else f"{manager.strategy} ({manager.effective})"
    lines = [
        f"Context: {format_tokens(tokens)} tokens{'' if measured else ' (estimated)'}"
        + (f" of {format_tokens(window)} ({tokens / window:.0%})" if window else ", window unknown (set context.window)"),
        f"Strategy: {strategy}; acts at {format_tokens(manager.trigger_for(model))} tokens, keeps the last {manager.keep} tool results",
        "Roughly (at 4 characters a token):",
        f"  system prompt {format_tokens(b.system)}, tool definitions {format_tokens(b.tools)}",
        f"  conversation text {format_tokens(b.text)}, tool calls {format_tokens(b.tool_calls)}, "
        f"tool results {format_tokens(b.tool_results)}",
    ]
    extras = []
    if b.thinking_blocks:
        extras.append(f"{b.thinking_blocks} thinking blocks (their size isn't visible)")
    if b.cleared_results:
        extras.append(f"{b.cleared_results} tool results cleared")
    if b.summaries:
        extras.append(f"{b.summaries} summary of earlier conversation")
    if extras:
        lines.append("  " + "; ".join(extras))
    return "\n".join(lines)

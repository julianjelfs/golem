"""Turns agent events into terminal output.

Streaming markdown: re-rendering the whole response on every token is slow and,
once it's taller than the screen, garbled. Instead, finished blocks (everything
before the last blank line outside a code fence) are printed permanently, and only
the block still being written lives in a small redrawn region at the bottom.
"""

from __future__ import annotations

import json
import re
from contextlib import contextmanager
from typing import Any, Callable, Iterator

from rich.console import Console, Group, RenderableType
from rich.live import Live
from rich.markdown import Markdown
from rich.spinner import Spinner
from rich.syntax import Syntax
from rich.text import Text

from golem.agent import (
    LoopNotice,
    RunDone,
    ToolDenied,
    ToolFinished,
    ToolProgress,
    ToolStarted,
)
from golem.budget import BudgetEvent
from golem.messages import (
    MessageStop,
    ModelSwitch,
    Retrying,
    StopReason,
    StreamReset,
    TextDelta,
    ThinkingDelta,
    ToolCall,
    ToolCallStart,
    ToolResult,
    Waiting,
)
from golem.pricing import Meter, format_dollars
from golem.redact import redact
from golem.window import ContextEvent, format_tokens

_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")


def split_markdown(text: str, max_lines: int = 40) -> tuple[str, str]:
    """Split streamed markdown into (finished blocks, the part still forming).

    The last line is never considered complete, since more may be appended to it.
    A code block longer than max_lines is split by closing the fence and reopening
    it in the remainder, so the live region stays small.
    """
    lines = text.split("\n")
    fence: tuple[str, str] | None = None  # (marker, opening line)
    safe = 0  # the remainder starts at this line
    for i, line in enumerate(lines[:-1]):
        m = _FENCE.match(line)
        if m and fence is None:
            fence = (m.group(1), line)
        elif m and fence and m.group(1)[0] == fence[0][0] and len(m.group(1)) >= len(fence[0]) and not m.group(2).strip():
            fence = None
        elif fence is None and not line.strip():
            safe = i + 1
    if fence is not None and len(lines) - safe > max_lines:
        marker, opener = fence
        return "\n".join(lines[:-1]) + "\n" + marker, opener + "\n" + lines[-1]
    return "\n".join(lines[:safe]).strip("\n"), "\n".join(lines[safe:])


def _summarise_args(args: dict[str, Any], limit: int = 100) -> str:
    parts = [f"{k}={json.dumps(v, ensure_ascii=False)}" for k, v in args.items()]
    text = ", ".join(parts)
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _summarise_result(content: str, limit: int = 100) -> str:
    lines = content.strip().splitlines() or [""]
    first = lines[0] if len(lines[0]) <= limit else lines[0][: limit - 1] + "…"
    return first + (f"  (+{len(lines) - 1} lines)" if len(lines) > 1 else "")


def notice(event: object) -> tuple[str, str] | None:
    """(style, text) for an event that's a line of news rather than content: shared by every UI."""
    match event:
        case StreamReset(quiet=False):
            return "yellow", "[connection lost; restarting this response]"
        case ModelSwitch(role=role, from_model=old, to_model=new, reason=reason):
            where = "" if role == "main" else f" for {role}"
            return "yellow", (f"[switched{where} from {old} to {new}: {reason}. The new model starts with a "
                              "cold prompt cache, so its first call costs more]")
        case Retrying(attempt=attempt, delay=delay, error=error):
            return "dim yellow", f"[attempt {attempt} failed: {type(error).__name__}; retrying in {delay:.1f}s]"
        case Waiting(seconds=seconds, reason=reason):
            return "dim yellow", f"[waiting {seconds:.0f}s to stay inside the rate limit: {reason}]"
        case BudgetEvent(level=level, message=message):
            if level == "warn":
                message += " The model has been told to wrap up."
            return ("bold yellow" if level == "stop" else "yellow"), f"[budget: {message}]"
        case LoopNotice(kind=kind, message=message):
            return ("dim yellow" if kind == "fallback" else "yellow"), f"[{message}]"
        case ContextEvent(kind=kind, detail=detail, before=before, after=after):
            sizes = f" ({format_tokens(before)} → {format_tokens(after)} tokens)" if before and after else ""
            return ("yellow" if kind == "failed" else "dim cyan"), f"[context: {detail}{sizes}]"
    return None


def run_summary(result, cost: str | None = None, gauge: str | None = None) -> str:
    """The line after a run: calls, tokens, cost, how full the context is, and why it stopped if unusual."""
    u = result.usage
    parts = [f"{result.turns} model call{'s' if result.turns != 1 else ''}", f"{u.input_tokens:,} in", f"{u.output_tokens:,} out"]
    if u.cache_read_tokens:
        parts.append(f"{u.cache_read_tokens:,} cached")
    if cost:
        parts.append(cost)
    if gauge:
        parts.append(gauge)
    if result.stop_reason not in (StopReason.END_TURN,):
        parts.append(f"stopped: {getattr(result.stop_reason, 'value', result.stop_reason)}")
    return " · ".join(parts)


class TurnRenderer:
    """Renders one run of the agent. Use as a context manager."""

    def __init__(
        self,
        console: Console,
        chrome: Console | None = None,
        markdown: bool | None = None,
        meter: Meter | None = None,
        gauge: Callable[[], str | None] | None = None,
    ):
        self.console = console
        self.meter = meter
        self.gauge = gauge  # how full the context window is, for the footer
        self._cost_at_start = meter.cost if meter else None
        self.chrome = chrome or console  # tool calls, notices, footer
        self.markdown = console.is_terminal if markdown is None else markdown
        self.pending = ""
        self.status: str | None = "Thinking"
        self.tool_results: list[tuple[ToolCall, ToolResult]] = []
        self._live: Live | None = None
        self._announced: set[str] = set()  # tool calls already shown (e.g. when asking permission)
        self._previewed: set[str] = set()  # calls whose diff was shown in the permission prompt
        self._printed_blocks = False
        self._raw_at_line_start = True
        self._thinking = ""  # summarised reasoning, printed dimmed once the thinking block ends
        self.progress: dict[str, str] = {}  # running tools' latest progress (subagents), by call id

    # --- lifecycle ---

    def __enter__(self) -> TurnRenderer:
        self._start_live()
        return self

    def _start_live(self) -> None:
        if self.markdown:
            self._live = Live(
                self._renderable(),
                console=self.console,
                transient=True,  # the live region vanishes; permanent output was printed above it
                refresh_per_second=12,
                redirect_stdout=False,
                redirect_stderr=False,
            )
            self._live.start()

    @contextmanager
    def suspended(self) -> Iterator[None]:
        """Step aside so something else (a permission prompt) can use the terminal."""
        self._flush_text()
        self._stop_live()
        try:
            yield
        finally:
            self._start_live()

    def announce(self, call: ToolCall) -> None:
        """Show a tool call, once, however many events mention it."""
        if call.id in self._announced:
            return
        self._announced.add(call.id)
        self._flush_text()
        self._line(Text.assemble(("● ", "cyan"), (call.name, "bold"), (f"({_summarise_args(call.input)})", "dim")))

    def show_diff(self, diff: str, call_id: str | None = None, lexer: str = "diff") -> None:
        if call_id:
            self._previewed.add(call_id)
        if not self.markdown:
            self.chrome.print(Text(diff))
            return
        self.chrome.print(Syntax(diff, lexer, theme="ansi_dark", background_color="default", word_wrap=True))

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        self._flush_thinking()
        self._flush_text()
        self.status = None
        if self._live:
            self._stop_live()
        elif not self._raw_at_line_start:
            self.console.file.write("\n")
            self._raw_at_line_start = True

    def _stop_live(self) -> None:
        if self._live:
            # Empty the live region first: the text it held has been printed
            # permanently, and stopping redraws whatever it last showed.
            self._live.update(Text(""), refresh=True)
            self._live.stop()
            self._live = None

    # --- events ---

    def handle(self, event: object) -> None:
        if self._thinking and not isinstance(event, ThinkingDelta):
            self._flush_thinking()
        match event:
            case ThinkingDelta(text=text):
                self._flush_text()
                self._thinking += text
                self.status = "Thinking"
            case TextDelta(text=text):
                self.status = None
                self._add_text(text)
            case ToolCallStart(name=name):
                self._flush_text()
                self.status = f"Preparing {name}"
            case ToolStarted(call=call):
                self.announce(call)
                self.status = f"Running {call.name}"
            case ToolProgress(call=call, text=text):
                # Only in the live region, replaced as it changes: a running subagent is one line, not a flood.
                label = call.input.get("description") if isinstance(call.input.get("description"), str) else None
                self.progress[call.id] = f"{call.name}{f' · {label}' if label else ''}: {text}"
            case ToolDenied(call=call, reason=reason):
                self.progress.pop(call.id, None)
                self.announce(call)
                self._line(Text("  ⎿  " + _summarise_result(reason), style="red"))
            case ToolFinished(call=call, result=result):
                self.progress.pop(call.id, None)
                self.tool_results.append((call, result))
                style = "red" if result.is_error else "dim"
                self._line(Text("  ⎿  " + redact(_summarise_result(result.content)), style=style))
                if result.display and call.id not in self._previewed:
                    self.show_diff(redact(result.display))
                self.status = "Thinking"
            case StreamReset(quiet=quiet):
                # The beauty of the live region: unfinished text can simply vanish.
                self.pending = ""
                if not quiet:
                    style, message = notice(event)  # type: ignore[misc]
                    self._line(Text(message, style=style))
            case MessageStop():
                self._flush_text()
            case ModelSwitch() | Retrying() | Waiting() | BudgetEvent() | LoopNotice() | ContextEvent():
                self._flush_text()
                style, message = notice(event)  # type: ignore[misc]
                self._line(Text(message, style=style))
                if isinstance(event, Retrying):
                    self.status = "Waiting to retry"
                elif isinstance(event, Waiting):
                    self.status = "Waiting for the rate limit"
            case RunDone(result=result):
                self._flush_text()
                self.status = None
                cost = self._cost_summary() if self.meter is not None else None
                self._line(Text(run_summary(result, cost, self.gauge() if self.gauge else None), style="dim"))
                for warning in self.meter.take_warnings() if self.meter else []:
                    self._line(Text(warning, style="yellow"))
        self._refresh()

    def _cost_summary(self) -> str:
        """This turn's cost, plus the session's once there's been more than one turn."""
        assert self.meter is not None and self._cost_at_start is not None
        before, now = self._cost_at_start.total, self.meter.cost.total
        turn = "cost unknown" if before is None or now is None else format_dollars(now - before)
        if before == 0 or now is None:
            return turn
        return f"{turn} (session {format_dollars(now)})"

    def cancelled(self) -> None:
        self._flush_text()
        self.status = None
        # A cancelled turn has usually cost something already.
        spent = f" · {self._cost_summary()}" if self.meter is not None else ""
        self._line(Text("[cancelled]", style="yellow") + Text(spent, style="dim"))

    def error(self, message: str) -> None:
        self._flush_text()
        self.status = None
        self._line(Text(redact(message), style="red"))

    # --- internals ---

    def _add_text(self, text: str) -> None:
        if not self.markdown:
            self.console.file.write(text)
            self.console.file.flush()
            self._raw_at_line_start = text.endswith("\n")
            return
        self.pending += text
        done, self.pending = split_markdown(self.pending, max_lines=max(10, self.console.height - 8))
        if done:
            self._print_block(done)

    def _flush_text(self) -> None:
        if self.markdown and self.pending.strip():
            self._print_block(self.pending)
        self.pending = ""
        if not self.markdown and not self._raw_at_line_start:
            self.console.file.write("\n")
            self._raw_at_line_start = True

    def _flush_thinking(self) -> None:
        if self._thinking.strip():
            self._line(Text(self._thinking.strip(), style="dim italic"))
        self._thinking = ""

    def _print_block(self, text: str) -> None:
        if self._printed_blocks:
            self.console.print()
        self.console.print(Markdown(text))
        self._printed_blocks = True

    def _line(self, text: Text) -> None:
        if not self.markdown and not self._raw_at_line_start:
            self.console.file.write("\n")
            self._raw_at_line_start = True
        self.chrome.print(text)
        self._printed_blocks = False  # tool lines separate text blocks already

    def _renderable(self) -> RenderableType:
        if self.pending:
            return Markdown(self.pending)
        if self.status:
            spinner = Spinner("dots", Text(self.status, style="dim"))
            if not self.progress:
                return spinner
            lines = [Text(f"  ↳ {line}", style="dim", no_wrap=True, overflow="ellipsis") for line in self.progress.values()]
            return Group(spinner, *lines)
        return Text("")

    def _refresh(self) -> None:
        if self._live:
            self._live.update(self._renderable())

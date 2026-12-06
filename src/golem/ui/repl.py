"""The interactive session.

Enter sends; Esc then Enter (or Alt-Enter) adds a newline; pasting multi-line
text works as you'd hope. Ctrl-C cancels the running turn (or clears the input
line), Ctrl-D exits.
"""

from __future__ import annotations

import asyncio
import os
import shlex
import signal
import webbrowser
from pathlib import Path
from typing import Callable, Protocol

import httpx
from prompt_toolkit import PromptSession
from prompt_toolkit.history import FileHistory
from prompt_toolkit.key_binding import KeyBindings
from rich.console import Console
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

from golem.agent import Agent, RunDone, RunResult
from golem.context import SystemPrompt, describe_context
from golem.budget import BudgetError, Limits, parse_amount
from golem.conversation import Conversation
from golem.messages import EFFORT_LEVELS, Message, MessageStop, StopReason, ToolCall, ToolResult, Usage, current_effort
from golem.pricing import KINDS, Meter, cache_hit_rate, format_dollars
from golem.providers import ProviderError
from golem.providers.anthropic import PER_MESSAGE_EFFORT
from golem.redact import redact
from golem.sessions import Journal, SessionInfo
from golem.ui.approve import TerminalApprover
from golem.mcp import McpError
from golem.memory import Memory
from golem.memory import edit as edit_memory
from golem.ui.render import TurnRenderer
from golem.ui.terminal import no_echo
from golem.window import describe as describe_window

COMMANDS = {
    "/help": "show this",
    "/exit": "leave (or Ctrl-D)",
    "/clear": "start a new conversation",
    "/model [id]": "show or change the model (provider:model for another provider), and the fallbacks",
    "/tools": "show the full output of the last turn's tool calls",
    "/cost": "tokens and money spent this session, by model (also /usage)",
    "/permissions": "show permission rules, including this session's approvals",
    "/context": "show the system prompt, its sources, and how full the context window is",
    "/budget": "show spending limits; /budget run|session AMOUNT|off sets one ($2, 200k)",
    "/effort [level]": "show or set how hard the model thinks and works: low, medium, high, xhigh, max",
    "/memory": "notes kept across sessions; /memory edit [project|user] opens one in $EDITOR",
    "/mcp": "MCP servers: /mcp [restart|login|logout NAME], resources, prompts, prompt SERVER NAME a=b",
}


# Sent when you ask for a cut-off reply to be continued. Prefilling the reply
# would be neater, but current Anthropic models don't allow it.
CONTINUE = "[Your last reply was cut off by the output limit. Carry on from exactly where it stopped, without repeating anything.]"


class Prompter(Protocol):
    async def prompt_async(self, message: str) -> str: ...


def history_path() -> Path:
    base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    path = Path(base) / "golem" / "history"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def make_prompt_session() -> PromptSession:
    bindings = KeyBindings()

    @bindings.add("escape", "enter")
    def _newline(event) -> None:
        event.current_buffer.insert_text("\n")

    return PromptSession(history=FileHistory(str(history_path())), key_bindings=bindings)


class Repl:
    def __init__(
        self,
        agent: Agent,
        console: Console,
        prompter: Prompter | None = None,
        approval_prompter: Prompter | None = None,
        prompt: SystemPrompt | None = None,
        meter: Meter | None = None,
        conversation: Conversation | None = None,
        new_conversation: Callable[[], Conversation] = Conversation,
        resumed: SessionInfo | None = None,
        memory: Memory | None = None,
    ):
        self.prompt = prompt
        self.memory = memory
        self.new_conversation = new_conversation
        self.resumed = resumed
        self.meter = meter
        self.agent = agent
        self.console = console
        self.prompter = prompter or make_prompt_session()
        self._renderer: TurnRenderer | None = None
        # A separate prompt session for yes/no questions, so "y" and "n" don't fill the input history.
        self.questions = approval_prompter or PromptSession()
        if agent.approver is None:
            agent.approver = TerminalApprover(
                console, _Rearming(self.questions, self._rearm_sigint), lambda: self._renderer
            )
        self._sigint: _on_sigint | None = None
        self.conversation = conversation if conversation is not None else new_conversation()
        self.usage = Usage()
        self.last_tools: list[tuple[ToolCall, ToolResult]] = []
        self.current_task: asyncio.Task | None = None

    async def run(self) -> None:
        self.console.print(
            Text.assemble(
                ("golem", "bold"),
                (f" · {self.agent.provider.name} · {self.agent.model}\n", "dim"),
                ("Enter sends, Esc-Enter for a newline, Ctrl-C cancels, Ctrl-D exits, /help for more", "dim"),
            )
        )
        if self.resumed:
            self._show_resumed(self.resumed)
        try:
            await self._loop()
        finally:
            self._say_how_to_resume()

    def _show_resumed(self, info: SessionInfo) -> None:
        """Enough of where we left off to pick up the thread."""
        self.console.print(Text(f"Resumed session {info.id}, started {info.created[:16].replace('T', ' ')}.", style="dim"))
        if Path(info.cwd) != Path.cwd().resolve():
            self.console.print(Text(f"It was started in {info.cwd}; tools now work in {Path.cwd()}.", style="yellow"))
        # The last thing you typed: not tool results, or notes golem added to them.
        last_user = next((m for m in reversed(self.conversation.messages)
                          if m.role == "user" and m.text.strip() and not any(isinstance(b, ToolResult) for b in m.content)),
                         None)
        last_reply = next((m for m in reversed(self.conversation.messages) if m.role == "assistant" and m.text.strip()), None)
        for label, message in (("you", last_user), ("golem", last_reply)):
            if message:
                lines = message.text.strip().splitlines()
                shown = "\n".join(lines[:6]) + ("\n…" if len(lines) > 6 else "")
                self.console.print(Text.assemble((f"{label}: ", "bold dim"), (redact(shown), "dim")))
        self.console.print()

    def _say_how_to_resume(self) -> None:
        journal = self.conversation.journal
        if isinstance(journal, Journal) and not journal.failed and journal.path.exists():
            try:
                self.console.print(Text(f"Session saved: golem --resume {journal.id}", style="dim"))
            except OSError:
                pass  # the terminal has gone (we were hung up on): nobody to tell

    async def _loop(self) -> None:
        while True:
            try:
                line = await self.prompter.prompt_async("› ")
            except KeyboardInterrupt:
                continue  # clears the line, as in a shell
            except EOFError:
                break
            line = line.strip()
            if not line:
                continue
            if line.startswith("/mcp"):
                await self._mcp_command(line.partition(" ")[2].strip())
                continue
            if line.startswith("/"):
                if not self.command(line):
                    break
                continue
            await self.turn(line)

    async def turn(self, text: str) -> None:
        before = list(self.conversation.messages)
        self.conversation.add_user_text(text, await self._mentioned(text))
        sent = list(self.conversation.messages)
        continuing = False
        while (result := await self._run(continuing)) is not None:
            if result.stop_reason is StopReason.REFUSAL:
                self._forget_refused_prompt(before, sent)
                return
            question = self._offer_to_continue(result)
            if question is None or not await self._confirm(question):
                return
            if result.stop_reason is StopReason.MAX_TOKENS:
                self.conversation.add_user_text(CONTINUE)
            continuing = True

    async def _mentioned(self, text: str) -> list:
        """Resources mentioned as @server:uri, read, to send with the prompt."""
        manager = getattr(self.agent.tools, "mcp", None)
        if manager is None:
            return []
        blocks, problems = await manager.expand_mentions(text)
        for problem in problems:
            self.console.print(Text(problem, style="yellow"))
        for block in blocks:
            self.console.print(Text(f"[attached {block.text.splitlines()[0]}]", style="dim"))
        return blocks

    async def _run(self, continuing: bool) -> RunResult | None:
        """One run of the agent. None if it was cancelled or failed."""
        loop = asyncio.get_running_loop()
        renderer = self._renderer = TurnRenderer(self.console, meter=self.meter, gauge=self._gauge)
        self._result = None
        try:
            with no_echo(), renderer:
                self.current_task = asyncio.create_task(self._drive(renderer, continuing))
                self._sigint = _on_sigint(loop, self.current_task.cancel)
                try:
                    await self.current_task
                finally:
                    self._sigint.remove()
                    self._sigint = None
        except asyncio.CancelledError:
            self.conversation.repair()  # saved, so a resumed session knows it was cut short
            task = asyncio.current_task()
            if task and task.cancelling():
                raise  # we're being cancelled ourselves (e.g. the terminal closed), not just the turn
            renderer.cancelled()
            return None
        except (ProviderError, httpx.TransportError) as e:
            self.conversation.repair(note=None)
            renderer.error(f"Request failed: {e}. Your message is kept; send another to retry.")
            return None
        finally:
            self.current_task = None
            self._renderer = None
            self.last_tools = renderer.tool_results
        return self._result

    def _offer_to_continue(self, result: RunResult) -> str | None:
        if result.stop_reason == "max_turns":
            n = self.agent.max_turns
            return f"That's {n} model calls, the most for one prompt (max_turns). Carry on for another {n}?"
        if result.stop_reason is StopReason.MAX_TOKENS:
            return f"The reply was cut off at the output limit ({self.agent.max_tokens:,} tokens). Continue it?"
        return None

    async def _confirm(self, question: str) -> bool:
        try:
            answer = await self.questions.prompt_async(f"{question} [y/N] ")
        except (EOFError, KeyboardInterrupt):
            return False
        return answer.strip().lower() in ("y", "yes")

    def _forget_refused_prompt(self, before: list[Message], sent: list[Message]) -> None:
        """If the very first reply to a prompt was declined, take the prompt back out.

        Otherwise it stays at the end of the history, and the next thing you type
        is sent along with it, to be declined again. Only when nothing else has
        changed since it was added: taking back the last message is safe, where
        rewriting earlier ones would not be.
        """
        if self.conversation.messages == sent:
            self.conversation.rewrite(before)
            self.console.print(Text("Your message has been taken out of the conversation, so it won't be sent "
                                    "again. Rephrase it, or try another model with /model.", style="dim"))

    async def _mcp_command(self, arg: str) -> None:
        manager = getattr(self.agent.tools, "mcp", None)
        say = lambda line: self.console.print(Text(line, style="dim"))  # noqa: E731
        if manager is None:
            say("No MCP servers configured ([mcp.servers.NAME] in user config).")
            return
        sub, _, rest = arg.partition(" ")
        rest = rest.strip()
        try:
            match sub:
                case "restart":
                    say(await manager.restart(rest))
                case "login":
                    say(await manager.login(rest, webbrowser.open, self.console.print))
                case "logout":
                    say(f"Logged out of {rest}." if manager.logout(rest) else f"Not logged in to {rest}.")
                case "resources":
                    await manager.prepare()
                    for line in manager.resource_lines(rest or None):
                        say(line)
                case "prompts":
                    await manager.prepare()
                    for line in manager.prompt_lines():
                        say(line)
                case "prompt":
                    server, _, rest = rest.partition(" ")
                    name, _, args = rest.strip().partition(" ")
                    if not name:
                        say("Usage: /mcp prompt SERVER NAME [arg=value ...]")
                        return
                    arguments = dict(a.split("=", 1) for a in shlex.split(args) if "=" in a)
                    await manager.prepare()
                    text = await manager.prompt_text(server, name, arguments)
                    self.console.print(Text(text, style="cyan"))
                    await self.turn(text)
                case "":
                    for line in manager.describe():
                        say(line)
                    mcp_tools = [n for n in self.agent.tools.names if n.startswith("mcp__")]
                    if mcp_tools:
                        say("Tools: " + ", ".join(mcp_tools))
                case _:
                    say("/mcp [restart|login|logout NAME] [resources [NAME]] [prompts] [prompt SERVER NAME arg=value...]")
        except (McpError, ValueError) as e:
            self.console.print(Text(str(e), style="yellow"))

    def _effort_command(self, arg: str) -> None:
        if arg:
            if arg not in EFFORT_LEVELS:
                self.console.print(Text(f"Effort is one of {', '.join(EFFORT_LEVELS)}.", style="yellow"))
                return
            self.agent.effort = arg
        now = current_effort(self.conversation.messages)
        text = f"Effort: {self.agent.effort or 'the model default'}"
        if self.agent.effort and self.agent.effort != now:
            text += " from your next message"
            if not (self.agent.provider.name == "anthropic" and self.agent.model in PER_MESSAGE_EFFORT) \
                    and self.conversation.messages:
                text += (". This model can only change it for the whole request, so the next one "
                         "re-reads the conversation at the full, uncached price")
        self.console.print(Text(text + ".", style="dim"))

    def _budget_command(self, arg: str) -> None:
        budget = self.agent.budget
        if budget is None:
            self.console.print(Text("Budgets need cost tracking, which is off here.", style="dim"))
            return
        if arg:
            scope, _, amount = arg.partition(" ")
            if scope not in ("run", "session") or not amount:
                self.console.print(Text("Usage: /budget run|session AMOUNT|off, e.g. /budget run $2", style="yellow"))
                return
            if amount.strip() == "off":
                limits = Limits()
            else:
                try:
                    unit, value = parse_amount(amount)
                except BudgetError as e:
                    self.console.print(Text(str(e), style="yellow"))
                    return
                current = getattr(budget, scope)
                limits = (Limits(current.tokens, value) if unit == "dollars" else Limits(int(value), current.dollars))
            setattr(budget, scope, limits)
        spent = budget.spent()
        self.console.print(Text(
            f"Per prompt: {budget.run.describe()}. Per session: {budget.session.describe()}.\n"
            f"Spent this session: {format_dollars(spent.dollars)}, {spent.tokens:,} tokens "
            "(read for the first time or written; cache reads count toward dollars only).",
            style="dim"))

    def _gauge(self) -> str | None:
        if self.agent.context is None:
            return None
        return self.agent.context.gauge(self.conversation.messages, self.agent.model, self.agent.system, self.agent.tools.specs)

    def _rearm_sigint(self) -> None:
        if self._sigint:
            self._sigint.install()

    async def _drive(self, renderer: TurnRenderer, continuing: bool = False) -> None:
        async for event in self.agent.stream(self.conversation, continuing=continuing):
            if isinstance(event, RunDone):
                self._result = event.result
            if isinstance(event, MessageStop):
                # Counted per response, so cancelled turns still count what was spent.
                self.usage += event.response.usage
            renderer.handle(event)

    def command(self, line: str) -> bool:
        """Run a slash command. Returns False to exit."""
        name, _, arg = line.partition(" ")
        arg = arg.strip()
        match name:
            case "/exit" | "/quit":
                return False
            case "/help":
                for cmd, desc in COMMANDS.items():
                    self.console.print(Text.assemble((f"{cmd:<14}", "bold"), (desc, "dim")))
            case "/clear":
                self._say_how_to_resume()
                self.conversation = self.new_conversation()
                if self.agent.context:
                    self.agent.context.forget()
                self.agent.tools.reset()  # e.g. which files the model has read
                self.last_tools = []
                self.console.print(Text("New conversation.", style="dim"))
            case "/model":
                if arg:
                    self.agent.model = arg  # provider:model to use another provider; the fallbacks stay
                self.console.print(Text(f"Model: {self.agent.model}", style="dim"))
                routes = [self.agent.provider, getattr(self.agent.context, "summary_provider", None)]
                for router in routes:
                    if hasattr(router, "describe"):
                        self.console.print(Text(router.describe(), style="dim"))
            case "/tools":
                if not self.last_tools:
                    self.console.print(Text("No tool calls in the last turn.", style="dim"))
                for call, result in self.last_tools:
                    self.console.print(Rule(f"{call.name} {call.input}", align="left", style="dim"))
                    self.console.print(Text(redact(result.content), style="red" if result.is_error else ""))
            case "/cost" | "/usage":
                if self.meter is not None:
                    self.console.print(cost_table(self.meter))
                else:  # no metering: tokens from completed calls are all we know
                    u = self.usage
                    self.console.print(
                        Text(
                            f"{u.input_tokens:,} in · {u.output_tokens:,} out · "
                            f"{u.cache_read_tokens:,} cache read · {u.cache_write_tokens:,} cache write",
                            style="dim",
                        )
                    )
            case "/budget":
                self._budget_command(arg)
            case "/effort":
                self._effort_command(arg)
            case "/permissions":
                self.console.print(Text(self.agent.permissions.describe(), style="dim"))
            case "/memory":
                self._memory(arg)
            case "/context":
                self.console.print(Text(describe_context(self.agent.system or "", self.prompt)))
                if self.agent.context:
                    self.console.print()
                    self.console.print(Text(describe_window(
                        self.agent.context, self.conversation.messages, self.agent.model,
                        self.agent.system, self.agent.tools.specs)))
            case _:
                self.console.print(Text(f"Unknown command {name}; /help lists them.", style="yellow"))
        return True


    def _memory(self, arg: str) -> None:
        if self.memory is None:
            self.console.print(Text("Memory is off (memory.enabled = false).", style="dim"))
            return
        action, _, scope = arg.partition(" ")
        if action == "edit":
            scope = scope.strip() or "project"
            try:
                path = self.memory.ensure(scope)
            except ValueError as e:
                self.console.print(Text(str(e), style="yellow"))
                return
            if problem := edit_memory(path):
                self.console.print(Text(problem, style="yellow"))
            else:
                self.console.print(Text("Saved. Changes reach the model from the next session.", style="dim"))
        elif action:
            self.console.print(Text("/memory, or /memory edit [project|user]", style="yellow"))
        else:
            self.console.print(Text(self.memory.describe()))
            self.console.print(Text("The model saw these as they were when the session started; notes saved since "
                                    "reach it from the next session.", style="dim"))


def _percent(rate: float | None) -> str:
    return "-" if rate is None else f"{rate:.0%}"


def cost_table(meter: Meter) -> Table | Text:
    """/cost: tokens and dollars by model and kind of token."""
    if not meter.lines:
        return Text("Nothing spent yet.", style="dim")
    labels = {"input": "input", "output": "output", "cache_read": "cache read", "cache_write": "cache write"}
    table = Table(box=None, pad_edge=False, header_style="bold")
    table.add_column("model")
    table.add_column("calls", justify="right")
    for kind in KINDS:
        table.add_column(labels[kind], justify="right")
    table.add_column("total", justify="right")
    table.add_column("cache hits", justify="right")
    for (provider, model), line in sorted(meter.lines.items()):
        u = line.usage
        tokens = {"input": u.input_tokens, "output": u.output_tokens,
                  "cache_read": u.cache_read_tokens, "cache_write": u.cache_write_tokens}
        calls = f"{line.calls}" + (f" ({line.incomplete} incomplete)" if line.incomplete else "")
        cells = [f"{tokens[k]:,}\n{format_dollars(getattr(line.cost, k))}" for k in KINDS]
        table.add_row(f"{provider}/{model}", calls, *cells, format_dollars(line.cost.total), _percent(line.cache_hit_rate))
    if len(meter.lines) > 1:
        table.add_row("total", "", *[""] * len(KINDS), format_dollars(meter.cost.total),
                      _percent(cache_hit_rate(meter.usage)), style="bold")
    return table


class _on_sigint:
    """Route Ctrl-C to `callback` while a turn runs. Unix only; on Windows Ctrl-C ends the session."""

    def __init__(self, loop: asyncio.AbstractEventLoop, callback):
        self.loop = loop
        self.callback = callback
        self.installed = False
        self.install()

    def install(self) -> None:
        try:
            self.loop.add_signal_handler(signal.SIGINT, self.callback)
            self.installed = True
        except (NotImplementedError, RuntimeError):
            self.installed = False

    def remove(self) -> None:
        if self.installed:
            self.loop.remove_signal_handler(signal.SIGINT)


class _Rearming:
    """A prompter that puts our Ctrl-C handler back afterwards.

    prompt_toolkit installs its own SIGINT handler on the event loop while it
    prompts, and on the way out removes it: removing ours with it. Without this,
    Ctrl-C did nothing for the rest of any turn that had asked for permission.
    """

    def __init__(self, inner: Prompter, rearm):
        self.inner = inner
        self.rearm = rearm

    async def prompt_async(self, message: str) -> str:
        try:
            return await self.inner.prompt_async(message)
        finally:
            self.rearm()

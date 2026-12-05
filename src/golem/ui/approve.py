"""Asking the user whether a tool call may run."""

from __future__ import annotations

import asyncio
from typing import Callable, Protocol

from rich.console import Console
from rich.text import Text

from golem.messages import ToolCall
from golem.permissions import Answer, Approval, Verdict
from golem.redact import redact
from golem.tools import Tool
from golem.ui.render import TurnRenderer

CHOICES = {
    "y": Approval.ONCE,
    "a": Approval.ALWAYS_EXACT,
    "t": Approval.ALWAYS_TOOL,
    "n": Approval.DENY,
}


class Prompter(Protocol):
    async def prompt_async(self, message: str) -> str: ...


class TerminalApprover:
    def __init__(self, console: Console, prompter: Prompter, renderer: Callable[[], TurnRenderer | None]):
        self.console = console
        self.prompter = prompter
        self.renderer = renderer  # the current turn's renderer, which must step aside

    async def __call__(self, call: ToolCall, tool: Tool, verdict: Verdict) -> Answer:
        renderer = self.renderer()
        if renderer:
            renderer.announce(call)
            with renderer.suspended():
                if verdict.preview:
                    renderer.show_diff(redact(verdict.preview), call.id, tool.preview_lexer)
                return await self._ask(call, tool, verdict)
        if verdict.preview:
            self.console.print(Text(redact(verdict.preview)))
        return await self._ask(call, tool, verdict)

    async def _ask(self, call: ToolCall, tool: Tool, verdict: Verdict) -> Answer:
        exact = f"{tool.spec.name}({verdict.subject})" if verdict.subject else tool.spec.name
        self.console.print(
            Text.assemble(
                ("  Allow? ", "bold yellow"),
                (f"({verdict.reason})\n", "dim"),
                ("  [y] ", "bold"), "yes, once  ",
                ("[a] ", "bold"), (f"always {exact}", ""), "  ",
                ("[t] ", "bold"), f"any {tool.spec.name} this session  ",
                ("[n] ", "bold"), "no",
            )
        )
        while True:
            try:
                reply = (await self.prompter.prompt_async("  › ")).strip().lower()
            except (KeyboardInterrupt, EOFError):
                # Ctrl-C at a permission prompt means stop, not "no and carry on".
                raise asyncio.CancelledError()
            if reply in CHOICES:
                break
            self.console.print(Text("  Please answer y, a, t or n.", style="dim"))
        approval = CHOICES[reply]
        if approval is not Approval.DENY:
            return Answer(approval)
        try:
            reason = await self.prompter.prompt_async("  Anything to tell the model? (Enter to skip) › ")
        except (KeyboardInterrupt, EOFError):
            raise asyncio.CancelledError()
        return Answer(Approval.DENY, reason.strip() or None)

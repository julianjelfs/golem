"""Subagents: handing a research task to a fresh agent, and getting back only its report.

Exploring a codebase fills the context with files that were only needed
briefly. The `task` tool runs a separate Agent, with its own conversation, on a
prompt the model writes; the main conversation receives only its final reply.

    main agent ── task(description, prompt) ──▶ subagent: fresh conversation, read-only tools
               ◀── its final reply ────────────┘   (dozens of file reads stay over there)

What a subagent gets:

- **Read-only tools only**: list_dir, glob, grep, read_file, plus whatever else
  the main agent has that only reads (recall, read-only MCP tools). No shell,
  no edits, and no `task` (no subagents of subagents). It can't ask the user
  anything, so a call a rule says to ask about is refused.
- **The same permission rules**: a deny rule applies to subagents too.
- **Its own model**: the `subagent` role (golem.router), by default the `fast`
  one (Haiku 5.5 on Anthropic). Research rarely needs the biggest model.
- **Its own system prompt**: prompts/subagent.md, the project's GOLEM.md files
  and the environment, but not memory.
- **The session's meter and budget**: its calls go through the same providers,
  so they share the rate limiter and show in /cost, and the main run's budget
  covers what subagents spend.

Several task calls in one response run at once (the agent runs every tool call
in a response in parallel), at most `subagents.max_parallel` at a time. While
one runs, the UI shows a line of progress for it: how many tool calls, and the
latest.
"""

from __future__ import annotations

import asyncio
import copy
from collections.abc import Callable
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path

from golem.agent import Agent, RunDone, ToolDenied, ToolFinished, ToolStarted
from golem.budget import BudgetEvent, BudgetGuard
from golem.context import SystemPrompt, environment, find_instructions
from golem.messages import StopReason, ToolCall
from golem.tools import Tool, ToolRegistry, report_progress


def subagent_prompt(root: Path) -> str:
    base = resources.files("golem").joinpath("prompts/subagent.md").read_text(encoding="utf-8").strip()
    return SystemPrompt(base, find_instructions(root), environment(root)).render()


def read_only_tools(parent: ToolRegistry, own: ToolRegistry) -> ToolRegistry:
    """`own`'s read-only tools (fresh ones, so their state is the subagent's), then the parent's other read-only ones."""
    tools = ToolRegistry(timeout=parent.timeout, max_output_chars=parent.max_output_chars)
    for registry in (own, parent):
        for name in registry.names:
            tool = registry.get(name)
            if tool and not tool.mutating and name != "task" and tools.get(name) is None:
                tools.add(tool)
    return tools


@dataclass
class SharedBudget:
    """The main run's budget, seen from a subagent: it can stop the subagent, but doesn't restart or use up the run."""

    parent: BudgetGuard

    def start_run(self) -> None:
        pass  # the main run's start is the one that counts

    def task_budget_tokens(self) -> int | None:
        return None

    def check(self) -> list[BudgetEvent]:
        # On a copy: a warning the subagent got shouldn't stop the main agent getting its own.
        view = copy.copy(self.parent)
        view._warned = set(self.parent._warned)
        return view.check()


def _short(call: ToolCall) -> str:
    args = ", ".join(f"{v}" for v in call.input.values() if isinstance(v, (str, int)))
    text = f"{call.name}({args})"
    return text if len(text) <= 70 else text[:67] + "…"


@dataclass
class Subagents:
    """The `task` tool. `make_agent(tools)` builds a subagent's Agent around its tools."""

    make_agent: Callable[[ToolRegistry], Agent]
    make_tools: Callable[[], ToolRegistry]
    max_parallel: int = 4
    timeout: float = 900.0
    _slots: asyncio.Semaphore | None = field(default=None, repr=False)

    def register(self, registry: ToolRegistry) -> None:
        registry.add(Tool.from_function(self.task, subject=lambda args: args.get("description", ""),
                                        timeout=self.timeout))

    async def task(self, description: str, prompt: str) -> str:
        """Hand a research task to a subagent, which works in its own context and returns only its report.

        Use it for questions that need many files searched or read but only a
        conclusion kept: "find every caller of X and summarise how it's used", "how
        does auth work here", "which tests cover Y". The files it reads don't fill
        this conversation. Don't use it for a file you already know to read, or a
        single grep: do those yourself.

        The subagent can search and read the project but not change anything or run
        commands. It sees nothing of this conversation, so `prompt` must stand alone:
        what to find out, what you already know, and what to report back (e.g. "list
        each call site as path:line with a one-line note"). Several task calls in one
        response run at the same time. `description` is a few words for the user to
        see while it runs.

        Returns the subagent's final report. Check anything you're about to rely on
        for an edit: it's a summary, not the code.
        """
        if self._slots is None:
            self._slots = asyncio.Semaphore(max(1, self.max_parallel))
        if self._slots.locked():
            report_progress("waiting for a free slot")
        async with self._slots:
            agent = self.make_agent(self.make_tools())
            calls = 0
            report_progress("starting")
            result = None
            async for event in agent.stream(prompt):
                match event:
                    case ToolStarted(call=call):
                        calls += 1
                        report_progress(f"{calls} tool call{'s' if calls != 1 else ''} · {_short(call)}")
                    case ToolFinished() | ToolDenied():
                        pass
                    case RunDone(result=result):
                        pass
        assert result is not None
        said = [m.text.strip() for m in result.messages if m.role == "assistant" and m.text.strip()]
        report = said[-1] if said else "(The subagent finished without a report.)"
        if result.stop_reason is not StopReason.END_TURN:
            why = getattr(result.stop_reason, "value", result.stop_reason)
            report += (f"\n\n[The subagent stopped before finishing ({why}) after {result.turns} model calls and "
                       f"{calls} tool calls: the report may be incomplete.]")
        return report

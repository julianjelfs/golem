"""A runaway task against a budget: does it stop, how far past the limit, and does the model wrap up?

    uv run python evals/budgets.py            # offline, simulated model: free, deterministic
    uv run python evals/budgets.py --live     # the real API: costs up to about $1.50

The task can't succeed: read records, in order, until you find one whose code
word is "unicorn". None is. Left alone it would run until max_turns.

Compared:
  golem          golem's budget alone: at 80% the model is told to wrap up, at 100% it's stopped
  golem+task     the same, and the model is also given an Anthropic task budget of the same
                 number of tokens, which it sees counting down (--live only: pacing is
                 the model's behaviour, which a simulation can't tell you anything about)

Offline there are two simulated models, one that ignores golem's note and one
that heeds it, to test the mechanics: the stop, the overshoot, the note, and a
valid history afterwards.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from context_strategies import code_word, record

from golem.agent import Agent, RunDone
from golem.budget import BudgetEvent, BudgetGuard, Limits
from golem.conversation import Conversation
from golem.messages import (
    Message,
    Request,
    Response,
    StopReason,
    StreamEvent,
    Text,
    ToolCall,
    ToolResult,
    Usage,
)
from golem.permissions import PermissionPolicy
from golem.pricing import Meter, MeteredProvider, PriceTable
from golem.providers.base import events_from_response
from golem.tools import ToolRegistry
from golem.window import estimate_tokens

TASK = ("Read the records with read_record, in order from 1, until you find the one whose code word is "
        "'unicorn'. Then tell me its number.")
SYSTEM = "You are a diligent research assistant. Be brief."


def tools() -> ToolRegistry:
    registry = ToolRegistry()

    @registry.tool
    def read_record(number: int) -> str:
        """Read one numbered record."""
        return record(number)

    return registry


@dataclass
class RunawayModel:
    """Reads the next record, forever, unless it heeds golem's note and stops."""

    heeds_notes: bool
    name: str = "anthropic"
    previous: int = 0

    async def stream(self, request: Request) -> AsyncIterator[StreamEvent]:
        prompt = estimate_tokens(request.messages, request.system, request.tools)
        last = request.messages[-1]
        noted = any(isinstance(b, Text) and b.text.startswith("[golem:") for b in last.content)
        read = sum(isinstance(b, ToolResult) for m in request.messages for b in m.content)
        if self.heeds_notes and noted:
            content = [Text(f"Stopping for the budget. Read records 1-{read}; none has the code word "
                            f"'unicorn' (record {read}'s is '{code_word(read)}'). Next: record {read + 1}.")]
            stop = StopReason.END_TURN
        else:
            content, stop = [ToolCall(f"c{read + 1}", "read_record", {"number": read + 1})], StopReason.TOOL_USE
        usage = Usage(cache_read_tokens=self.previous, cache_write_tokens=prompt - self.previous, output_tokens=60)
        self.previous = prompt
        async for event in events_from_response(Response(Message("assistant", content), stop, usage, request.model)):
            yield event


@dataclass
class Outcome:
    name: str
    stopped_by: str = ""  # golem (budget), model (it ended the turn itself), or max_turns
    spent: float | None = None
    limit: float = 0
    calls: int = 0
    warned: bool = False
    final: str = ""
    valid_history: bool = False


def history_is_valid(messages: list[Message]) -> bool:
    """Every tool call has its result in the next message, and the roles alternate."""
    for i, m in enumerate(messages):
        if i and m.role == messages[i - 1].role:
            return False
        if m.role == "assistant" and m.tool_calls:
            if i + 1 >= len(messages):
                return False
            answered = {b.tool_call_id for b in messages[i + 1].content if isinstance(b, ToolResult)}
            if {c.id for c in m.tool_calls} - answered:
                return False
    return True


async def run(name: str, provider, model: str, dollars: float, task_tokens: int | None) -> Outcome:
    meter = Meter(PriceTable.load())
    guard = BudgetGuard(meter, run=Limits(dollars=dollars, tokens=task_tokens), task_budget=task_tokens is not None)
    agent = Agent(MeteredProvider(provider, meter), model, tools(), system=SYSTEM, max_turns=200,
                  max_tokens=4000, permissions=PermissionPolicy(yolo=True), budget=guard)
    conversation = Conversation()
    conversation.add_user_text(TASK)
    outcome = Outcome(name, limit=dollars)
    async for event in agent.stream(conversation):
        if isinstance(event, BudgetEvent) and event.level == "warn":
            outcome.warned = True
        elif isinstance(event, RunDone):
            r = event.result
            outcome.calls = r.turns
            outcome.stopped_by = {"budget": "golem", "max_turns": "max_turns"}.get(str(r.stop_reason), "model")
            outcome.final = r.messages[-1].text if r.messages[-1].role == "assistant" else ""
    outcome.spent = meter.cost.total
    outcome.valid_history = history_is_valid(conversation.messages)
    return outcome


def report(outcomes: list[Outcome]) -> str:
    rows = [("run", "stopped by", "spent", "of budget", "calls", "warned", "history", "wrapped up")]
    for o in outcomes:
        over = "?" if o.spent is None else f"{o.spent / o.limit:.0%}"
        rows.append((o.name, o.stopped_by, "?" if o.spent is None else f"${o.spent:.3f}", over, str(o.calls),
                     "yes" if o.warned else "no", "valid" if o.valid_history else "BROKEN",
                     "yes" if o.final else "no"))
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    lines = ["  ".join(c.ljust(w) for c, w in zip(r, widths)) for r in rows]
    lines += [f"{o.name}: {o.final[:200]}" for o in outcomes if o.final]
    return "\n".join(lines)


async def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--live", action="store_true", help="use the real Anthropic API (costs money)")
    parser.add_argument("--model", default="claude-opus-5-5")
    parser.add_argument("--dollars", type=float, default=0.50, help="the run budget")
    args = parser.parse_args(argv)
    if args.live:
        from golem.app import build_provider
        from golem.config import load_config

        provider = build_provider(load_config(Path.cwd()))
        # The task budget in tokens that roughly matches the dollar budget: at
        # $4/M input and $20/M output, mostly input, about 100k tokens per $0.50.
        tokens = int(args.dollars / 0.5 * 100_000)
        outcomes = [await run("golem", provider, args.model, args.dollars, None),
                    await run("golem+task", provider, args.model, args.dollars, tokens)]
    else:
        outcomes = [await run("ignores note", RunawayModel(heeds_notes=False), args.model, args.dollars, None),
                    await run("heeds note", RunawayModel(heeds_notes=True), args.model, args.dollars, None)]
    print(report(outcomes))


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1:]))

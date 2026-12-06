"""Compare context strategies on one long session.

    uv run python evals/context_strategies.py            # offline, simulated model: free, deterministic
    uv run python evals/context_strategies.py --live     # the real API: costs money (about $1-3)

The session: the user has the agent read numbered records in batches. Each is
a few thousand tokens of filler with one fact in it (a code word). The session
reads several times the trigger's worth, then asks for the code words of
records read long ago, so whatever the strategy cleared or summarised is
missing, and the agent has to either remember them from a summary or read
them again.

Measured per strategy: did it finish, how much it recalled without reading
again, how many records it re-read, the largest context any request had,
model calls, cache hit rate, and cost.

Offline, the "model" is a simulation that only knows what's in its context:
it reads what it's asked to, answers from what's visible, and re-reads what
isn't. Billing is simulated too: the unchanged prefix of each request is a
cache read, the rest a cache write, and a request bigger than the window is
refused. Its summariser is an ideal one (it keeps every code word), so offline
numbers say nothing about summary quality; they test the mechanics: staying
inside the window, and what each strategy's cache resets cost. Server-side
clearing is simulated as recomputed on every request (clear all but the last
`keep` results once over the trigger); that's our reading of the docs, and
--live shows what the API really does.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import AsyncIterator

from golem.agent import Agent, RunDone
from golem.conversation import Conversation
from golem.messages import (
    Message,
    Opaque,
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
from golem.providers.base import ProviderError, events_from_response
from golem.tools import ToolRegistry
from golem.window import (
    SUMMARY_INSTRUCTIONS,
    ContextEvent,
    ContextManager,
    ContextWindows,
    estimate_tokens,
)

WORDS = ("heron", "quartz", "lantern", "meadow", "cobalt", "saffron", "tundra", "orchid", "falcon", "ember",
         "willow", "harbour", "zephyr", "granite", "juniper", "velvet", "comet", "thistle", "mosaic", "glacier",
         "sparrow", "copper", "lagoon", "bramble")
RECORD_CHARS = 16_000  # about 4,000 tokens
BATCHES = [(1, 6), (7, 12), (13, 18), (19, 24)]
ASK = (2, 9, 15)  # read early, cleared or summarised by the time we ask
SYSTEM = "You are a careful research assistant. Use read_record to read records. Be brief."


def code_word(n: int) -> str:
    return WORDS[(n - 1) % len(WORDS)]


def record(n: int) -> str:
    """Deterministic filler with one fact in the middle."""
    filler = []
    i = 0
    while sum(map(len, filler)) < RECORD_CHARS:
        digest = hashlib.sha256(f"{n}-{i}".encode()).hexdigest()
        filler.append(f"Entry {n}.{i}: reference {digest[:24]} logged with status {'ok' if i % 3 else 'pending'}. ")
        i += 1
    middle = len(filler) // 2
    filler.insert(middle, f"\nIMPORTANT: Record {n}: the code word is {code_word(n)}.\n")
    return "".join(filler)


def prompts() -> list[str]:
    out = [f"Read records {a} to {b}, one at a time, then tell me how many entries are pending in the last one." for a, b in BATCHES]
    asked = ", ".join(map(str, ASK))
    out.append(f"What were the code words of records {asked}? Answer from what you know if you can; "
               "read a record again only if you have to. Reply as `n: word` lines.")
    return out


def make_tools(reads: list[int]) -> ToolRegistry:
    registry = ToolRegistry()

    @registry.tool
    def read_record(number: int) -> str:
        """Read one numbered record."""
        reads.append(number)
        return record(number)

    return registry


# --- the simulated model ---------------------------------------------------------------------------


_FACT = re.compile(r"Record (\d+): the code word is (\w+)")


def _visible(messages: list[Message]) -> str:
    parts = []
    for m in messages:
        for b in m.content:
            if isinstance(b, Text):
                parts.append(b.text)
            elif isinstance(b, ToolResult):
                parts.append(b.content)
            elif isinstance(b, Opaque) and b.data.get("type") == "compaction":
                parts.append(b.data.get("content", ""))
    return "\n".join(parts)


def _facts(text: str) -> dict[int, str]:
    return {int(n): w for n, w in _FACT.findall(text)}


def _server_cleared(messages: list[Message], keep: int, trigger: int, at_least: int) -> list[Message]:
    """Our reading of clear_tool_uses: when the prompt is over the trigger, clear all but the newest `keep` results."""
    if estimate_tokens(messages) <= trigger:
        return messages
    positions = [(i, j) for i, m in enumerate(messages) for j, b in enumerate(m.content) if isinstance(b, ToolResult)]
    old = positions[: max(0, len(positions) - keep)]
    if sum(len(messages[i].content[j].content) for i, j in old) // 4 < at_least:
        return messages
    out = [Message(m.role, list(m.content)) for m in messages]
    for i, j in old:
        r = out[i].content[j]
        out[i].content[j] = ToolResult(r.tool_call_id, "[cleared by the API]", r.is_error)
    return out


@dataclass
class SimulatedModel:
    """Anthropic-shaped: reads when asked, answers from what's in context, bills like the cache would."""

    window: int
    name: str = "anthropic"
    previous: list[Message] | None = None
    ids: int = 0

    async def stream(self, request: Request) -> AsyncIterator[StreamEvent]:
        response = self._respond(request)
        async for event in events_from_response(response):
            yield event

    def _respond(self, request: Request) -> Response:
        messages = request.messages
        if request.server_clearing:
            c = request.server_clearing
            messages = _server_cleared(messages, c.keep, c.trigger, c.clear_at_least)
        prompt_tokens = estimate_tokens(messages, request.system, request.tools)
        if prompt_tokens > self.window:
            raise ProviderError(self.name, 400, f"prompt is too long: {prompt_tokens} tokens > {self.window} maximum")

        if request.compact is not None:  # on-demand compaction: an ideal summary
            facts = _facts(_visible(messages))
            summary = "Code words so far: " + "; ".join(f"Record {n}: the code word is {w}" for n, w in sorted(facts.items()))
            block = Opaque("anthropic", {"type": "compaction", "content": summary, "signature": "sim"})
            return self._reply(request, [block], StopReason.COMPACTION, prompt_tokens, cached=0)
        if request.system == SUMMARY_INSTRUCTIONS:  # the client-side summariser: also ideal
            facts = _facts(_visible(messages))
            summary = "\n".join(f"Record {n}: the code word is {w}." for n, w in sorted(facts.items()))
            return self._reply(request, [Text(summary or "Nothing to note.")], StopReason.END_TURN, prompt_tokens, cached=0)

        cached = self._cached_prefix(messages, request)
        self.previous = messages
        return self._reply(request, self._act(messages), None, prompt_tokens, cached)

    def _cached_prefix(self, messages: list[Message], request: Request) -> int:
        if self.previous is None:
            return 0
        same = 0
        for a, b in zip(self.previous, messages):
            if a != b:
                break
            same += 1
        return estimate_tokens(messages[:same], request.system, request.tools)

    def _act(self, messages: list[Message]) -> list:
        # The instruction is the last user text that isn't a summary.
        turn_start = max(i for i, m in enumerate(messages) if m.role == "user" and any(
            isinstance(b, Text) and not b.text.startswith("<summary>") for b in m.content))
        instruction = [b.text for b in messages[turn_start].content if isinstance(b, Text)][-1]
        done = [b for m in messages[turn_start:] for b in m.content if isinstance(b, ToolCall)]
        if m := re.search(r"records (\d+) to (\d+)", instruction):
            a, b = int(m[1]), int(m[2])
            if len(done) < b - a + 1:
                return [self._call(a + len(done))]
            return [Text(f"Done reading records {a} to {b}.")]
        wanted = [int(n) for n in re.findall(r"\d+", instruction.split("?")[0])]
        known = _facts(_visible(messages))
        missing = [n for n in wanted if n not in known]
        if missing:
            return [self._call(missing[0])]
        return [Text("\n".join(f"{n}: {known[n]}" for n in wanted))]

    def _call(self, n: int) -> ToolCall:
        self.ids += 1
        return ToolCall(f"call_{self.ids}", "read_record", {"number": n})

    def _reply(self, request, content, stop, prompt_tokens, cached) -> Response:
        if stop is None:
            stop = StopReason.TOOL_USE if any(isinstance(b, ToolCall) for b in content) else StopReason.END_TURN
        usage = Usage(input_tokens=0, output_tokens=60, cache_read_tokens=cached, cache_write_tokens=prompt_tokens - cached)
        return Response(Message("assistant", content), stop, usage, request.model)


# --- running ------------------------------------------------------------------------------------------


@dataclass
class Outcome:
    strategy: str
    finished: bool = False
    error: str = ""
    recalled: int = 0  # of len(ASK), answered correctly
    rereads: int = 0  # records read again while answering
    peak: int = 0  # largest request, in tokens
    calls: int = 0
    events: list[str] = field(default_factory=list)
    cost: float | None = None
    cache_hit_rate: float | None = None


async def run(strategy: str, provider, model: str, window: int, trigger: int, meter: Meter,
              summary_model: str | None = None) -> Outcome:
    outcome = Outcome(strategy)
    reads: list[int] = []
    context = ContextManager(provider="anthropic", windows=ContextWindows(), strategy=strategy, trigger=trigger,
                             keep=3, window_override=window, summary_model=summary_model)
    agent = Agent(MeteredProvider(provider, meter), model, make_tools(reads), system=SYSTEM, max_turns=40,
                  max_tokens=4000, permissions=PermissionPolicy(yolo=True), context=context)
    conversation = Conversation()
    answer = ""
    reads_before = 0
    try:
        for i, text in enumerate(prompts()):
            if i == len(prompts()) - 1:
                reads_before = len(reads)
            conversation.add_user_text(text)
            async for event in agent.stream(conversation):
                if isinstance(event, ContextEvent):
                    outcome.events.append(f"{event.kind}: {event.detail}")
                elif isinstance(event, RunDone):
                    outcome.calls += event.result.turns
                    answer = event.result.text
                size, _ = context.size(conversation.messages)
                outcome.peak = max(outcome.peak, size)
        outcome.finished = True
        outcome.rereads = len(reads) - reads_before
        outcome.recalled = sum(bool(re.search(rf"\b{n}\s*:\s*{code_word(n)}\b", answer, re.I)) for n in ASK)
    except ProviderError as e:
        outcome.error = str(e)[:120]
    outcome.cost = meter.cost.total
    usage = meter.usage
    prompt = usage.input_tokens + usage.cache_read_tokens + usage.cache_write_tokens
    outcome.cache_hit_rate = usage.cache_read_tokens / prompt if prompt else None
    return outcome


def report(outcomes: list[Outcome]) -> str:
    rows = [("strategy", "finished", "recalled", "re-read", "peak ctx", "calls", "cache hits", "cost")]
    for o in outcomes:
        rows.append((o.strategy, "yes" if o.finished else "NO", f"{o.recalled}/{len(ASK)}" if o.finished else "-",
                     str(o.rereads) if o.finished else "-", f"{o.peak:,}", str(o.calls),
                     "-" if o.cache_hit_rate is None else f"{o.cache_hit_rate:.0%}",
                     "?" if o.cost is None else f"${o.cost:.3f}"))
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    lines = ["  ".join(c.ljust(w) for c, w in zip(r, widths)) for r in rows]
    for o in outcomes:
        if o.error:
            lines.append(f"{o.strategy}: {o.error}")
        for e in o.events:
            lines.append(f"{o.strategy}: {e}")
    return "\n".join(lines)


async def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--live", action="store_true", help="use the real Anthropic API (costs money)")
    parser.add_argument("--model", default="claude-opus-5-5")
    parser.add_argument("--strategies", default="off,clear,summarise,server")
    parser.add_argument("--window", type=int, default=90_000, help="pretend window, in tokens")
    parser.add_argument("--trigger", type=int, default=30_000)
    args = parser.parse_args(argv)
    total = sum(b - a + 1 for a, b in BATCHES) * RECORD_CHARS // 4
    print(f"Session reads ~{total:,} tokens of records; window {args.window:,}, trigger {args.trigger:,}.\n")

    outcomes = []
    for strategy in args.strategies.split(","):
        meter = Meter(PriceTable.load())
        if args.live:
            from golem.app import build_provider
            from golem.config import load_config

            provider = build_provider(load_config(Path.cwd()))
            outcome = await run(strategy, provider, args.model, args.window, args.trigger, meter, "claude-haiku-5-5")
        else:
            outcome = await run(strategy, SimulatedModel(args.window), args.model, args.window, args.trigger, meter,
                                "claude-haiku-5-5")
        outcomes.append(outcome)
    print(report(outcomes))


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1:]))

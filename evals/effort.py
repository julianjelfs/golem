"""The same task at each effort level: what it costs, in tokens, money and time.

    uv run python evals/effort.py                          # Opus 5.5, low and high, one task
    uv run python evals/effort.py --levels low,medium,high,xhigh --runs 3
    uv run python evals/effort.py --model gpt-6.2-sol      # with provider = "openai" in config

Live only, and it costs money (a few cents a run at low, more at the top):
how much a model thinks at each level is its behaviour, which a simulation
can't tell you anything about. Each run is a fresh conversation, with the
same tools golem normally has, read-only, in this repository.

Output tokens include thinking, which is billed as output even when you
can't see it. That's the number effort moves most.
"""

from __future__ import annotations

import argparse
import asyncio
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from golem.agent import Agent
from golem.app import build_provider
from golem.builtin_tools import register_builtins
from golem.config import load_config
from golem.permissions import PermissionPolicy
from golem.pricing import Meter, MeteredProvider, PriceTable
from golem.tools import ToolRegistry

TASK = (
    "In this repository, how does golem stop a runaway agent loop? Name every mechanism, "
    "the file each lives in, and what triggers it. Be brief: a list, one line each."
)
READ_ONLY = ("list_dir", "glob", "grep", "read_file")


@dataclass
class Run:
    level: str
    output_tokens: int
    input_tokens: int
    calls: int
    dollars: float | None
    seconds: float
    answer: str


async def run_once(provider, model: str, level: str, task: str, root: Path) -> Run:
    meter = Meter(PriceTable.load())
    tools = ToolRegistry()
    register_builtins(tools, root)
    tools._tools = {name: t for name, t in tools._tools.items() if name in READ_ONLY}  # nothing that writes
    agent = Agent(MeteredProvider(provider, meter), model, tools, system="You are a careful engineer.",
                  max_turns=30, permissions=PermissionPolicy(yolo=True), effort=level)
    start = time.monotonic()
    result = await agent.run(task)
    u = meter.usage
    return Run(level, u.output_tokens, u.input_tokens + u.cache_read_tokens + u.cache_write_tokens,
               result.turns, meter.cost.total, time.monotonic() - start, result.text)


def report(runs: list[Run], per_level: int) -> str:
    rows = [("effort", "output tokens", "prompt tokens", "calls", "cost", "seconds")]
    for level in dict.fromkeys(r.level for r in runs):
        mine = [r for r in runs if r.level == level]

        def mid(xs):
            return statistics.median(xs)

        cost = None if any(r.dollars is None for r in mine) else mid([r.dollars for r in mine])
        rows.append((level, f"{mid([r.output_tokens for r in mine]):,.0f}", f"{mid([r.input_tokens for r in mine]):,.0f}",
                     f"{mid([r.calls for r in mine]):.0f}", "?" if cost is None else f"${cost:.3f}",
                     f"{mid([r.seconds for r in mine]):.0f}"))
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    table = "\n".join("  ".join(c.ljust(w) for c, w in zip(r, widths)) for r in rows)
    answers = "\n\n".join(f"--- {r.level}:\n{r.answer}" for r in runs[::per_level])
    return f"{table}\n(medians of {per_level} run(s) each)\n\n{answers}"


async def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", default="claude-opus-5-5")
    parser.add_argument("--levels", default="low,high")
    parser.add_argument("--runs", type=int, default=1, help="runs per level; take medians")
    parser.add_argument("--task", default=TASK)
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parent.parent
    provider = build_provider(load_config(root))
    runs = []
    for level in args.levels.split(","):
        for _ in range(args.runs):
            runs.append(await run_once(provider, args.model, level.strip(), args.task, root))
            print(f"{level}: {runs[-1].output_tokens:,} output tokens", file=sys.stderr)
    print(report(runs, args.runs))


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1:]))

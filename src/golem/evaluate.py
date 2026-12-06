"""golem eval: small realistic tasks with automatic checks, to tell whether a change helped.

    golem eval                       # every task once, after showing an estimate
    golem eval --repeat 3 --task 'fix-*'
    golem eval --compare evals/results/A.json evals/results/B.json
    golem eval --check-solutions     # no model: do the checks themselves work?

A task is a directory under evals/tasks:

    task.toml    the prompt, and checks on what golem leaves behind
    repo/        the project it starts with, copied fresh for every run
    solution/    files that, laid over repo/, solve it (for checking the checks)

Each run copies repo/ to a temporary directory and runs golem there, unattended
(tool calls aren't asked about, as with --yolo), with a spending cap. Then the
checks run against what's left. All must pass:

    command        run something (`{python}` is this Python); passes on exit 0, and
                   if `output` is given, when stdout matches that regex too
    contains       a file (or any file matching a glob) matches the regex
    lacks          no file matching the glob does
    count          the regex matches exactly `equals` times in the file
    unchanged      the files matching a glob are as they started: no edits, nothing
                   added or removed ("**/*" for the whole project)
    answer         golem's final reply matches the regex (case-insensitive)
    answer_lacks   it doesn't
    mutant         make the edit (replace -> with) in a copy and run the command:
                   passes if it now FAILS, so tests written by golem must catch it

Results are saved as JSON (evals/results/) for --compare. Pass rates from a
handful of runs are noisy, and the comparison says how noisy: with 12 tasks run
once, one task either way is one model having a better day.

Fixtures are tiny Python projects, so the checks need only Python and pytest.
"""

from __future__ import annotations

import asyncio
import fnmatch
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import tomllib
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

from golem.agent import Agent, RunResult

IGNORED = {"__pycache__", ".pytest_cache", ".golem", ".git"}
CHECK_TIMEOUT = 120


class EvalError(ValueError):
    pass


# --- tasks ----------------------------------------------------------------------------


@dataclass
class Task:
    name: str
    dir: Path
    prompt: str
    kind: str
    checks: list[dict]
    solution_answer: str | None = None
    max_turns: int | None = None

    @property
    def repo(self) -> Path:
        return self.dir / "repo"


def load_tasks(root: Path, patterns: list[str] | None = None) -> list[Task]:
    if not root.is_dir():
        raise EvalError(f"No tasks directory at {root}")
    tasks = []
    for toml in sorted(root.glob("*/task.toml")):
        name = toml.parent.name
        if patterns and not any(fnmatch.fnmatch(name, p) for p in patterns):
            continue
        try:
            data = tomllib.loads(toml.read_text("utf-8"))
        except tomllib.TOMLDecodeError as e:
            raise EvalError(f"{toml}: {e}") from e
        if "prompt" not in data or not data.get("check"):
            raise EvalError(f"{toml}: needs a prompt and at least one [[check]]")
        tasks.append(Task(name, toml.parent, data["prompt"], data.get("kind", ""), data["check"],
                          data.get("solution_answer"), data.get("max_turns")))
    if not tasks:
        raise EvalError(f"No tasks in {root}" + (f" matching {', '.join(patterns)}" if patterns else ""))
    return tasks


def _files(root: Path, pattern: str) -> dict[str, bytes]:
    """Files under root matching a glob, by relative path, skipping caches."""
    out = {}
    for p in sorted(root.glob(pattern)):
        rel = p.relative_to(root)
        if p.is_file() and not IGNORED.intersection(rel.parts):
            out[rel.as_posix()] = p.read_bytes()
    return out


def copy_repo(task: Task, into: Path) -> Path:
    work = into / task.name
    shutil.copytree(task.repo, work, ignore=shutil.ignore_patterns(*IGNORED))
    return work


# --- checks -----------------------------------------------------------------------------


@dataclass
class CheckResult:
    check: str
    passed: bool
    detail: str = ""


def _run(command: str, cwd: Path) -> subprocess.CompletedProcess:
    command = command.replace("{python}", _quote(sys.executable))
    return subprocess.run(command, shell=True, cwd=cwd, capture_output=True, text=True, timeout=CHECK_TIMEOUT,
                          env=_env())


def _quote(path: str) -> str:
    return f'"{path}"' if " " in path else path


def _env() -> dict[str, str]:
    # This Python's directory first, so `python` and `pytest` are the ones with pytest installed.
    env = dict(os.environ)
    env["PATH"] = os.pathsep.join([str(Path(sys.executable).parent), env.get("PATH", "")])
    env.pop("PYTHONPATH", None)
    return env


def _tail(text: str, n: int = 400) -> str:
    text = text.strip()
    return text if len(text) <= n else "…" + text[-n:]


def run_check(check: dict, task: Task, work: Path, answer: str) -> CheckResult:
    kind = check.get("type")
    try:
        match kind:
            case "command":
                label = f"command: {check['run']}"
                try:
                    done = _run(check["run"], work)
                except subprocess.TimeoutExpired:
                    return CheckResult(label, False, f"timed out after {CHECK_TIMEOUT}s")
                if done.returncode != 0:
                    return CheckResult(label, False, f"exit {done.returncode}: {_tail(done.stdout + done.stderr)}")
                if "output" in check and not re.search(check["output"], done.stdout, re.M):
                    return CheckResult(label, False, f"output didn't match {check['output']!r}: {_tail(done.stdout)}")
                return CheckResult(label, True)
            case "contains" | "lacks":
                label = f"{kind} {check['path']}: {check['pattern']}"
                files = _files(work, check["path"])
                hits = [p for p, b in files.items() if re.search(check["pattern"], b.decode("utf-8", "replace"), re.M)]
                if kind == "contains":
                    return CheckResult(label, bool(hits), "" if hits else f"no match in {len(files)} file(s)")
                return CheckResult(label, not hits, f"found in {', '.join(hits)}" if hits else "")
            case "count":
                label = f"count {check['path']}: {check['pattern']} == {check['equals']}"
                text = (work / check["path"]).read_text("utf-8")
                n = len(re.findall(check["pattern"], text, re.M))
                return CheckResult(label, n == check["equals"], f"{n} found" if n != check["equals"] else "")
            case "unchanged":
                label = f"unchanged: {check['path']}"
                before, after = _files(task.repo, check["path"]), _files(work, check["path"])
                changed = sorted(p for p in before.keys() | after.keys() if before.get(p) != after.get(p))
                return CheckResult(label, not changed, f"changed: {', '.join(changed[:10])}" if changed else "")
            case "answer" | "answer_lacks":
                label = f"{kind}: {check['pattern']}"
                found = re.search(check["pattern"], answer, re.I) is not None
                ok = found if kind == "answer" else not found
                return CheckResult(label, ok, "" if ok else f"reply: {_tail(answer, 300)!r}")
            case "mutant":
                label = f"mutant {check['path']}: {check['replace']} -> {check['with']}"
                with tempfile.TemporaryDirectory() as tmp:
                    copy = Path(tmp) / "work"
                    shutil.copytree(work, copy, ignore=shutil.ignore_patterns(*IGNORED))
                    target = copy / check["path"]
                    text = target.read_text("utf-8")
                    if check["replace"] not in text:
                        return CheckResult(label, False, f"{check['replace']!r} isn't in {check['path']} any more")
                    target.write_text(text.replace(check["replace"], check["with"]), "utf-8")
                    try:
                        done = _run(check["run"], copy)
                    except subprocess.TimeoutExpired:
                        return CheckResult(label, True, "timed out, which counts as caught")
                    caught = done.returncode != 0
                    return CheckResult(label, caught, "" if caught else "the tests still pass with the bug put in")
    except (KeyError, OSError, re.error) as e:
        return CheckResult(f"{kind}", False, f"broken check: {type(e).__name__}: {e}")
    return CheckResult(f"{kind}", False, f"unknown check type {kind!r}")


def run_checks(task: Task, work: Path, answer: str) -> list[CheckResult]:
    return [run_check(c, task, work, answer) for c in task.checks]


def check_solutions(tasks: list[Task]) -> list[tuple[Task, list[CheckResult], list[CheckResult]]]:
    """Each task's checks on the untouched repo (should fail) and with its solution (should pass)."""
    out = []
    for task in tasks:
        with tempfile.TemporaryDirectory() as tmp:
            bare = copy_repo(task, Path(tmp) / "bare")
            before = run_checks(task, bare, "")
            solved = copy_repo(task, Path(tmp) / "solved")
            if (task.dir / "solution").is_dir():
                shutil.copytree(task.dir / "solution", solved, dirs_exist_ok=True)
            after = run_checks(task, solved, task.solution_answer or "")
        out.append((task, before, after))
    return out


# --- running -------------------------------------------------------------------------------


@dataclass
class TaskResult:
    task: str
    attempt: int
    passed: bool
    checks: list[CheckResult]
    dollars: float | None = None
    input_tokens: int = 0  # read for the first time: uncached input plus cache writes
    cache_read_tokens: int = 0
    output_tokens: int = 0
    calls: int = 0
    seconds: float = 0.0
    stop_reason: str = ""
    error: str = ""
    answer: str = ""


# Builds the agent for one run, working in `root`; returns it with a function
# that reports what it has spent so far (dollars, input, cache reads, output).
AgentFactory = Callable[[Path, Task], tuple[Agent, Callable[[], tuple[float | None, int, int, int]]]]


async def run_task(task: Task, attempt: int, make_agent: AgentFactory) -> TaskResult:
    with tempfile.TemporaryDirectory(prefix="golem-eval-") as tmp:
        work = copy_repo(task, Path(tmp))
        agent, spent = make_agent(work, task)
        start = time.monotonic()
        result: RunResult | None = None
        error = ""
        try:
            result = await agent.run(task.prompt)
        except Exception as e:  # noqa: BLE001 - a failed run is a result, not a crash
            error = f"{type(e).__name__}: {e}"
        finally:
            if tools := getattr(agent, "tools", None):
                await tools.aclose()
        seconds = time.monotonic() - start
        answer = result.text if result else ""
        checks = await asyncio.to_thread(run_checks, task, work, answer)
    dollars, input_tokens, cache_read, output = spent()
    return TaskResult(
        task.name, attempt, not error and all(c.passed for c in checks), checks, dollars, input_tokens, cache_read,
        output, result.turns if result else 0, seconds,
        str(getattr(result.stop_reason, "value", result.stop_reason)) if result else "error", error, answer[:2000],
    )


async def run_all(
    tasks: list[Task], make_agent: AgentFactory, repeat: int = 1, parallel: int = 4,
    on_done: Callable[[TaskResult], None] | None = None,
) -> list[TaskResult]:
    slots = asyncio.Semaphore(max(1, parallel))

    async def one(task: Task, attempt: int) -> TaskResult:
        async with slots:
            r = await run_task(task, attempt, make_agent)
        if on_done:
            on_done(r)
        return r

    runs = [one(t, a) for a in range(1, repeat + 1) for t in tasks]
    return list(await asyncio.gather(*runs))


# --- results -------------------------------------------------------------------------------


@dataclass
class Run:
    meta: dict
    results: list[TaskResult] = field(default_factory=list)


def save(run: Run, directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = directory / f"{stamp}-{run.meta.get('model', 'model')}.json"
    path.write_text(json.dumps({"meta": run.meta, "results": [asdict(r) for r in run.results]}, indent=1), "utf-8")
    return path


def load_run(path: Path) -> Run:
    try:
        data = json.loads(path.read_text("utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise EvalError(f"Can't read results {path}: {e}") from e
    results = [TaskResult(**{**r, "checks": [CheckResult(**c) for c in r["checks"]]}) for r in data["results"]]
    return Run(data["meta"], results)


def latest(directory: Path, model: str) -> Path | None:
    found = sorted(directory.glob(f"*-{model}.json")) if directory.is_dir() else []
    return found[-1] if found else None


def git_commit(root: Path) -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root, capture_output=True, text=True, timeout=5)
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return out.stdout.strip() + ("+changes" if dirty.stdout.strip() else "")


def _money(x: float | None) -> str:
    return "?" if x is None else f"${x:.3f}"


def _table(rows: list[tuple[str, ...]]) -> str:
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    return "\n".join("  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip() for r in rows)


def _by_task(results: list[TaskResult]) -> dict[str, list[TaskResult]]:
    out: dict[str, list[TaskResult]] = {}
    for r in results:
        out.setdefault(r.task, []).append(r)
    return out


def _total_dollars(results: list[TaskResult]) -> float | None:
    return None if any(r.dollars is None for r in results) else sum(r.dollars for r in results)  # type: ignore[misc]


def report(run: Run) -> str:
    rows = [("task", "passed", "cost", "input", "cached", "output", "calls", "seconds")]
    for name, rs in _by_task(run.results).items():
        med = statistics.median
        cost = None if any(r.dollars is None for r in rs) else med([r.dollars for r in rs])  # type: ignore[misc]
        rows.append((name, f"{sum(r.passed for r in rs)}/{len(rs)}", _money(cost),
                     f"{med([r.input_tokens for r in rs]):,.0f}", f"{med([r.cache_read_tokens for r in rs]):,.0f}",
                     f"{med([r.output_tokens for r in rs]):,.0f}", f"{med([r.calls for r in rs]):.0f}",
                     f"{med([r.seconds for r in rs]):.0f}"))
    passed = sum(r.passed for r in run.results)
    n = len(run.results)
    lines = [_table(rows), "",
             f"Passed {passed}/{n} ({passed / n:.0%}). Cost {_money(_total_dollars(run.results))}. "
             f"Tokens: {sum(r.input_tokens for r in run.results):,} in, "
             f"{sum(r.cache_read_tokens for r in run.results):,} cached, "
             f"{sum(r.output_tokens for r in run.results):,} out."]
    if run.meta.get("repeat", 1) > 1:
        lines.append("Costs, tokens, calls and seconds are medians across repeats.")
    failures = sorted((r for r in run.results if not r.passed), key=lambda r: (r.task, r.attempt))
    if failures:
        lines.append("\nFailed:")
        for r in failures:
            why = r.error or "; ".join(f"{c.check} ({c.detail})" if c.detail else c.check for c in r.checks if not c.passed)
            lines.append(f"  {r.task} #{r.attempt} [{r.stop_reason}]: {why}")
    return "\n".join(lines)


def compare(old: Run, new: Run) -> str:
    """Per-task and overall differences, and whether the overall one is more than noise."""
    a, b = _by_task(old.results), _by_task(new.results)
    rows = [("task", "passed", "", "cost", "", "output tokens", "")]
    for name in sorted(a.keys() | b.keys()):
        ra, rb = a.get(name, []), b.get(name, [])

        def rate(rs: list[TaskResult]) -> str:
            return f"{sum(r.passed for r in rs)}/{len(rs)}" if rs else "-"

        def cost(rs: list[TaskResult]) -> float | None:
            return statistics.median([r.dollars for r in rs]) if rs and all(r.dollars is not None for r in rs) else None  # type: ignore[misc]

        def out(rs: list[TaskResult]) -> float | None:
            return statistics.median([r.output_tokens for r in rs]) if rs else None

        ca, cb, oa, ob = cost(ra), cost(rb), out(ra), out(rb)
        rows.append((name, rate(ra), "→ " + rate(rb), _money(ca), "→ " + _money(cb),
                     "-" if oa is None else f"{oa:,.0f}", "→ " + ("-" if ob is None else f"{ob:,.0f}")))
    pa, na = sum(r.passed for r in old.results), len(old.results)
    pb, nb = sum(r.passed for r in new.results), len(new.results)
    lines = [f"old: {_describe(old)}", f"new: {_describe(new)}", "", _table(rows), ""]
    lines.append(f"Pass rate {pa}/{na} ({pa / na:.0%}) → {pb}/{nb} ({pb / nb:.0%}). "
                 f"Cost {_money(_total_dollars(old.results))} → {_money(_total_dollars(new.results))}.")
    lines.append(_noise(pa, na, pb, nb))
    return "\n".join(lines)


def _describe(run: Run) -> str:
    m = run.meta
    parts = [m.get("date", "?")[:16], m.get("model", "?"), f"effort {m.get('effort') or 'default'}",
             f"commit {m.get('commit') or '?'}", f"{m.get('repeat', 1)} run(s) per task"]
    return ", ".join(parts)


def _noise(pa: int, na: int, pb: int, nb: int) -> str:
    """A two-proportion z-test, near enough. Small samples deserve the warning more than the precision."""
    pooled = (pa + pb) / (na + nb)
    se = math.sqrt(pooled * (1 - pooled) * (1 / na + 1 / nb)) if 0 < pooled < 1 else 0.0
    diff = pb / nb - pa / na
    if diff == 0:
        return "No difference in pass rate."
    if se == 0 or abs(diff) > 2 * se:
        return f"The pass rate difference ({diff:+.0%}) is more than twice its standard error ({se:.0%}): probably real."
    return (f"The pass rate difference ({diff:+.0%}) is within twice its standard error ({se:.0%}): it could be noise. "
            "More runs (--repeat) would tell.")


# --- estimating ------------------------------------------------------------------------------

# Without a previous run: a guess at one task, deliberately on the high side
# (no caching assumed). Previous runs are far better evidence.
GUESS_CALLS, GUESS_PROMPT, GUESS_OUTPUT = 6, 6_000, 1_000


def estimate(tasks: list[Task], repeat: int, previous: Run | None, price) -> tuple[float | None, str]:
    """Dollars for this many runs, and what the estimate rests on."""
    runs = len(tasks) * repeat
    if previous:
        known = [r for r in previous.results if r.dollars is not None and r.task in {t.name for t in tasks}]
        if known:
            per_task = _by_task(known)
            cost = sum(statistics.mean([r.dollars for r in per_task[t.name]]) if t.name in per_task  # type: ignore[misc]
                       else statistics.mean([r.dollars for r in known]) for t in tasks) * repeat  # type: ignore[misc]
            return cost, f"from the run on {previous.meta.get('date', '?')[:10]}"
    if price is None:
        return None, "no previous run, and no price for this model"
    rates = price.standard
    if rates.input is None or rates.output is None:
        return None, "no previous run, and no price for this model"
    per_call = (GUESS_PROMPT * rates.input + GUESS_OUTPUT * rates.output) / 1_000_000
    return runs * GUESS_CALLS * per_call, f"a rough guess, with no previous run: {GUESS_CALLS} calls a task, no caching"


def progress_line(r: TaskResult) -> str:
    mark = "✓" if r.passed else "✗"
    return f"{mark} {r.task} #{r.attempt}  {_money(r.dollars)}  {r.calls} calls  {r.seconds:.0f}s" + (
        f"  [{r.stop_reason}]" if r.stop_reason not in ("end_turn",) else "")


def run_sync(coro: Awaitable) -> object:
    return asyncio.run(coro)  # type: ignore[arg-type]

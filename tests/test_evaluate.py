"""The eval set: its checks, running tasks in parallel, saving, comparing and estimating."""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from golem import Agent, Message, Response, StopReason, Text, Usage
from golem import evaluate as ev
from golem.agent import RunResult
from golem.pricing import Meter, MeteredProvider, PriceTable
from golem.providers import ScriptedProvider

ROOT = Path(__file__).resolve().parent.parent
TASKS = ROOT / "evals" / "tasks"


# --- the shipped tasks ------------------------------------------------------------------


def test_every_task_fails_as_given_and_passes_with_its_solution():
    # The eval set is only worth something if its checks can tell solved from not.
    tasks = ev.load_tasks(TASKS)
    assert 10 <= len(tasks) <= 20
    for task, before, after in ev.check_solutions(tasks):
        assert not all(c.passed for c in before), f"{task.name}: passes with no change at all"
        assert all(c.passed for c in after), f"{task.name}: {[(c.check, c.detail) for c in after if not c.passed]}"


def test_task_selection():
    assert [t.name for t in ev.load_tasks(TASKS, ["fix-*"])] == ["fix-failing-test", "fix-from-traceback"]
    with pytest.raises(ev.EvalError, match="No tasks"):
        ev.load_tasks(TASKS, ["nothing-like-this"])


# --- checks, one type at a time ------------------------------------------------------------


def _task(tmp_path: Path, checks: list[dict], files: dict[str, str] | None = None) -> ev.Task:
    repo = tmp_path / "t" / "repo"
    for name, text in (files or {"app.py": "X = 1\n"}).items():
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text(text)
    return ev.Task("t", tmp_path / "t", "do it", "test", checks)


def _check(tmp_path, check, files=None, edit=None, answer=""):
    tmp_path = Path(tempfile.mkdtemp(dir=tmp_path))  # each call its own
    task = _task(tmp_path, [check], files)
    work = ev.copy_repo(task, tmp_path / "work")
    for name, text in (edit or {}).items():
        if text is None:
            (work / name).unlink()
        else:
            (work / name).write_text(text)
    return ev.run_check(check, task, work, answer)


def test_command_check(tmp_path):
    assert _check(tmp_path, {"type": "command", "run": "{python} app.py"}).passed
    failed = _check(tmp_path, {"type": "command", "run": "{python} -c 'raise SystemExit(3)'"})
    assert not failed.passed and "exit 3" in failed.detail
    assert _check(tmp_path, {"type": "command", "run": "{python} -c 'print(42)'", "output": "^42$"}).passed
    assert not _check(tmp_path, {"type": "command", "run": "{python} -c 'print(41)'", "output": "^42$"}).passed


def test_contains_lacks_and_count(tmp_path):
    files = {"a.py": "x = 1\nx = 2\n", "b/c.py": "y = 1\n"}
    assert _check(tmp_path, {"type": "contains", "path": "**/*.py", "pattern": "^y ="}, files).passed
    lacked = _check(tmp_path, {"type": "lacks", "path": "**/*.py", "pattern": "^x ="}, files)
    assert not lacked.passed and "a.py" in lacked.detail
    assert _check(tmp_path, {"type": "count", "path": "a.py", "pattern": "^x =", "equals": 2}, files).passed
    assert not _check(tmp_path, {"type": "count", "path": "a.py", "pattern": "^x =", "equals": 1}, files).passed


def test_unchanged(tmp_path):
    check = {"type": "unchanged", "path": "**/*"}
    assert _check(tmp_path, check).passed
    assert not _check(tmp_path, check, edit={"app.py": "X = 2\n"}).passed
    added = _check(tmp_path, check, edit={"new.py": ""})
    assert not added.passed and "new.py" in added.detail
    assert not _check(tmp_path, check, edit={"app.py": None}).passed


def test_answers(tmp_path):
    assert _check(tmp_path, {"type": "answer", "pattern": r"\bPORT\b"}, answer="the port is 8471").passed
    assert not _check(tmp_path, {"type": "answer_lacks", "pattern": "8080"}, answer="8080 or 8471").passed


def test_mutant_passes_only_when_the_tests_catch_it(tmp_path):
    files = {"calc.py": "def double(x):\n    return x * 2\n",
             "check.py": "from calc import double\nassert double(3) == 6\n"}
    check = {"type": "mutant", "path": "calc.py", "replace": "x * 2", "with": "x + 2", "run": "{python} check.py"}
    assert _check(tmp_path, check, files).passed
    weak = {**files, "check.py": "from calc import double\nassert double(2) == 4\n"}  # 2 + 2 is 4 too
    assert not _check(tmp_path, check, weak).passed


def test_a_broken_check_fails_rather_than_crashing(tmp_path):
    assert "broken check" in _check(tmp_path, {"type": "contains", "path": "*.py"}).detail
    assert "unknown check type" in _check(tmp_path, {"type": "vibes"}).detail


# --- running --------------------------------------------------------------------------------


class Solver:
    """Stands in for the agent: lays the task's solution over the repo, or doesn't."""

    running = 0
    most = 0

    def __init__(self, work: Path, task: ev.Task, solve: bool):
        self.work, self.task, self.solve = work, task, solve

    async def run(self, prompt):
        import asyncio

        Solver.running += 1
        Solver.most = max(Solver.most, Solver.running)
        await asyncio.sleep(0.01)
        Solver.running -= 1
        if self.solve and (self.task.dir / "solution").is_dir():
            shutil.copytree(self.task.dir / "solution", self.work, dirs_exist_ok=True)
        answer = self.task.solution_answer or "done" if self.solve else "no idea"
        return RunResult([Message("assistant", [Text(answer)])], Usage(), 3, StopReason.END_TURN)


async def test_runs_in_parallel_up_to_the_limit_and_repeats():
    tasks = ev.load_tasks(TASKS, ["rename-*", "find-*", "fix-*"])
    solve = {"rename-function", "find-default-port"}
    Solver.most = 0
    done = []
    results = await ev.run_all(
        tasks, lambda work, task: (Solver(work, task, task.name in solve), lambda: (0.01, 100, 50, 10)),
        repeat=2, parallel=2, on_done=done.append)
    assert len(results) == len(done) == 8
    assert Solver.most == 2
    assert {(r.task, r.attempt) for r in results} == {(t.name, a) for t in tasks for a in (1, 2)}
    assert {r.task for r in results if r.passed} == solve
    assert all(r.calls == 3 and r.dollars == 0.01 and r.stop_reason == "end_turn" for r in results)


async def test_an_agent_that_blows_up_is_a_failed_result():
    class Explodes:
        async def run(self, prompt):
            raise RuntimeError("bang")

    [r] = await ev.run_all(ev.load_tasks(TASKS, ["rename-*"]), lambda w, t: (Explodes(), lambda: (None, 0, 0, 0)))
    assert not r.passed and r.error == "RuntimeError: bang" and r.stop_reason == "error"


async def test_a_real_agent_is_metered_per_run():
    reply = Response(Message("assistant", [Text("No idea.")]), StopReason.END_TURN,
                     Usage(input_tokens=1000, output_tokens=50, cache_read_tokens=4000), "claude-opus-5-5")

    def make(work, task):
        meter = Meter(PriceTable.load())
        provider = ScriptedProvider([reply])
        provider.name = "anthropic"
        agent = Agent(MeteredProvider(provider, meter), "claude-opus-5-5")
        u = lambda: meter.usage  # noqa: E731
        return agent, lambda: (meter.cost.total, u().input_tokens, u().cache_read_tokens, u().output_tokens)

    [r] = await ev.run_all(ev.load_tasks(TASKS, ["find-*"]), make)
    assert not r.passed and r.answer == "No idea."
    assert (r.input_tokens, r.cache_read_tokens, r.output_tokens, r.calls) == (1000, 4000, 50, 1)
    assert r.dollars and r.dollars > 0


# --- saving, reporting, comparing ---------------------------------------------------------------


def _result(task, passed, attempt=1, dollars=0.1, output=100):
    return ev.TaskResult(task, attempt, passed, [ev.CheckResult("answer: x", passed, "" if passed else "reply: 'y'")],
                         dollars, 1000, 500, output, 4, 12.0, "end_turn")


def _run(passes: dict[str, list[bool]], **meta) -> ev.Run:
    results = [_result(t, p, i + 1) for t, ps in passes.items() for i, p in enumerate(ps)]
    return ev.Run({"date": "2026-12-06T10:00:00", "model": "m", "repeat": len(next(iter(passes.values()))), **meta},
                  results)


def test_save_and_load_round_trip(tmp_path):
    run = _run({"a": [True, False]})
    path = ev.save(run, tmp_path)
    assert ev.load_run(path) == run
    assert ev.latest(tmp_path, "m") == path and ev.latest(tmp_path, "other") is None


def test_report():
    text = ev.report(_run({"a": [True, True], "b": [False, True]}))
    assert "Passed 3/4 (75%). Cost $0.400." in text
    assert "medians across repeats" in text
    assert "b #1 [end_turn]: answer: x (reply: 'y')" in text


def test_compare_says_when_a_difference_could_be_noise():
    old = _run({"a": [True], "b": [False], "c": [True]})
    new = _run({"a": [True], "b": [True], "c": [True]})
    text = ev.compare(old, new)
    assert "Pass rate 2/3 (67%) → 3/3 (100%)" in text
    assert "could be noise" in text
    many_old = _run({t: [False] * 5 for t in "abcdefgh"})
    many_new = _run({t: [True] * 5 for t in "abcdefgh"})
    assert "probably real" in ev.compare(many_old, many_new)
    assert "No difference" in ev.compare(old, old)


# --- estimating ---------------------------------------------------------------------------------


def test_estimate_uses_the_previous_run_where_it_can():
    tasks = ev.load_tasks(TASKS, ["rename-*", "find-*"])
    previous = ev.Run({"date": "2026-12-01"}, [_result("rename-function", True, dollars=0.2),
                                               _result("rename-function", True, dollars=0.4)])
    dollars, basis = ev.estimate(tasks, 2, previous, None)
    # rename-function averaged $0.30; find-default-port wasn't run, so it's taken as the average too.
    assert dollars == pytest.approx((0.3 + 0.3) * 2)
    assert "2026-12-01" in basis


def test_estimate_without_a_previous_run_is_a_guess_from_prices():
    tasks = ev.load_tasks(TASKS, ["rename-*"])
    price = PriceTable.load().find("anthropic", "claude-opus-5-5")
    dollars, basis = ev.estimate(tasks, 1, None, price)
    expected = ev.GUESS_CALLS * (ev.GUESS_PROMPT * price.standard.input + ev.GUESS_OUTPUT * price.standard.output) / 1e6
    assert dollars == pytest.approx(expected) and "guess" in basis
    assert ev.estimate(tasks, 1, None, None) == (None, "no previous run, and no price for this model")


# --- the command line ----------------------------------------------------------------------------


def _golem(*args, cwd=ROOT):
    return subprocess.run([sys.executable, "-m", "golem", "eval", *args], cwd=cwd, capture_output=True, text=True,
                          input="", timeout=300)


def test_cli_check_solutions_and_dry_run():
    done = _golem("--check-solutions", "--task", "rename-*")
    assert done.returncode == 0 and "ok  rename-function" in done.stdout
    dry = _golem("--dry-run", "--task", "fix-*", "--repeat", "3", "--model", "claude-opus-5-5")
    assert dry.returncode == 0, dry.stderr
    assert "2 task(s) x 3 = 6 run(s) on claude-opus-5-5" in dry.stdout and "Estimated cost: $" in dry.stdout


def test_cli_refuses_to_spend_without_asking():
    done = _golem("--task", "fix-*", "--model", "claude-opus-5-5")
    assert done.returncode == 1 and "--yes" in done.stderr


def test_cli_compare(tmp_path):
    old = ev.save(_run({"a": [False]}), tmp_path)
    new = tmp_path / "new-m.json"
    new.write_text(old.read_text().replace('"passed": false', '"passed": true'))
    done = _golem("--compare", str(old), str(new))
    assert done.returncode == 0 and "Pass rate 0/1 (0%) → 1/1 (100%)" in done.stdout

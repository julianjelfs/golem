"""Memory across sessions: golem.memory, and its place in the system prompt."""

import io
import re
import stat
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import pytest
from rich.console import Console
from test_repl import ScriptedPrompter

from golem import (
    Agent,
    Message,
    Response,
    StopReason,
    Text,
    ToolCall,
    ToolRegistry,
    Usage,
)
from golem.context import build_system_prompt, describe_context
from golem.memory import MAX_NOTE_CHARS, MAX_PROMPT_CHARS, Memory, project_file
from golem.permissions import Decision, PermissionPolicy
from golem.providers import ScriptedProvider
from golem.redact import register_secret
from golem.ui.repl import Repl


@pytest.fixture
def env(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    return {"HOME": str(home)}


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "proj"
    (root / "src" / "deep").mkdir(parents=True)
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    return root


def memory(root, env, day=date(2026, 12, 1)):
    m = Memory.for_root(root, env)
    m.today = lambda: day
    return m


def resp(blocks, stop=StopReason.END_TURN):
    return Response(Message("assistant", blocks), stop, Usage(10, 5), "m")


# --- the files ------------------------------------------------------------------------------------


def test_notes_are_appended_dated_under_a_heading_and_private(project, env):
    m = memory(project, env)
    assert m.append("project", "Tests run with `uv run pytest`, not plain pytest.").startswith("Saved to project memory")
    m.append("project", "- The fixtures in tests/data are generated:\n  don't edit them by hand.")
    text = m.read("project")
    assert text == (f"# Notes on {project.resolve()}\n\n"
                    "- Tests run with `uv run pytest`, not plain pytest. (2026-12-01)\n"
                    "- The fixtures in tests/data are generated: don't edit them by hand. (2026-12-01)\n")
    assert stat.S_IMODE(m.project_path.stat().st_mode) == 0o600
    assert stat.S_IMODE(m.project_path.parent.parent.stat().st_mode) == 0o700
    # Not in the project: a repository can't plant notes, and yours don't get committed.
    assert not m.project_path.is_relative_to(project)
    assert m.user_path == Path(env["HOME"]) / ".local/share/golem/memory/user.md"


def test_the_same_note_twice_is_saved_once(project, env):
    m = memory(project, env)
    m.append("user", "Prefers British spelling.")
    m = memory(project, env, day=date(2026, 12, 6))
    assert m.append("user", "Prefers  British spelling.") == "Already in user memory."
    assert m.read("user").count("British") == 1


@pytest.mark.parametrize("note, error", [("  ", "empty"), ("x" * (MAX_NOTE_CHARS + 1), "keep it under")])
def test_empty_and_rambling_notes_are_refused(project, env, note, error):
    with pytest.raises(ValueError, match=error):
        memory(project, env).append("project", note)


def test_secrets_are_not_remembered(project, env):
    register_secret("sk-live-0123456789abcdef")
    m = memory(project, env)
    m.append("project", "The staging key is sk-live-0123456789abcdef")
    assert "sk-live" not in m.read("project")


def test_revise_replaces_the_whole_note_and_dates_it_today(project, env):
    m = memory(project, env)
    m.append("project", "Tests run with `make test`.")
    m.append("project", "The client is generated.")
    later = memory(project, env, day=date(2026, 12, 6))
    # Copied from the prompt with its bullet and date, or without: either finds it.
    later.revise("- Tests run with `make test`. (2026-12-01)", "Tests run with `uv run pytest`.")
    assert m.read("project") == (f"# Notes on {project.resolve()}\n\n"
                                 "- The client is generated. (2026-12-01)\n"
                                 "- Tests run with `uv run pytest`. (2026-12-06)\n")
    assert stat.S_IMODE(m.project_path.stat().st_mode) == 0o600
    # Revised into a note that's already there: one of it, not two.
    later.revise("Tests run with `uv run pytest`.", "The client is generated.")
    assert m.read("project").count("- ") == 1


def test_forget_removes_only_that_note_from_only_that_scope(project, env):
    m = memory(project, env)
    for scope in ("user", "project"):
        m.append(scope, "Likes tabs.")
        m.append(scope, "Likes tabs. Except in Python.")
    m.forget("Likes tabs.", scope="user")
    assert "- Likes tabs. (" not in m.read("user") and "Except in Python" in m.read("user")
    assert m.read("project").count("Likes tabs.") == 2


@pytest.mark.parametrize("note", ["Likes", "", "Never saved."])
def test_a_note_that_does_not_match_whole_changes_nothing(project, env, note):
    m = memory(project, env)
    m.append("project", "Likes tabs.")
    before = m.read("project")
    with pytest.raises(ValueError, match="no such note"):
        m.forget(note)
    with pytest.raises(ValueError, match="no such note"):
        m.revise(note, "Likes spaces.")
    with pytest.raises(ValueError, match="empty"):
        m.revise("Likes tabs.", " ")  # a bad replacement doesn't cost the old note
    assert m.read("project") == before


def test_forgetting_a_note_wrapped_by_hand_takes_all_of_it(project, env):
    m = memory(project, env)
    m.ensure("project").write_text("# Notes on proj\n\nMy own words.\n\n- A long note\n  over two lines.\n- Another.\n")
    m.forget("A long note over two lines.")
    assert m.read("project") == "# Notes on proj\n\nMy own words.\n\n- Another.\n"


def test_changes_made_at_once_all_land(project, env):
    """A turn's tool calls run in parallel, and revise and forget rewrite the file."""
    m = memory(project, env)
    for i in range(20):
        m.append("project", f"old {i}.")
    with ThreadPoolExecutor(10) as pool:
        jobs = [pool.submit(m.forget, f"old {i}.") for i in range(20)]
        jobs += [pool.submit(m.remember, f"new {i}.") for i in range(20)]
        for job in jobs:
            job.result()
    text = m.read("project")
    assert "- old " not in text and text.count("- new ") == 20


def test_unknown_scope_is_refused(project, env):
    with pytest.raises(ValueError, match="scope"):
        memory(project, env).append("team", "x")


def test_a_project_is_its_repository_wherever_golem_starts(project, env, tmp_path):
    assert Memory.for_root(project / "src" / "deep", env).project_path == Memory.for_root(project, env).project_path
    other = tmp_path / "proj2"
    other.mkdir()
    assert Memory.for_root(other, env).project_path != Memory.for_root(project, env).project_path
    # Same directory name elsewhere: still a different project.
    assert project_file(Path("/a/proj"), env) != project_file(Path("/b/proj"), env)


# --- the system prompt ------------------------------------------------------------------------------


def test_no_notes_no_section(project, env):
    m = memory(project, env)
    assert m.prompt_section() == ""
    assert "# Memory" not in build_system_prompt(project, env, memory=m).render()


def test_notes_go_in_the_prompt_as_notes_not_instructions(project, env):
    m = memory(project, env)
    m.append("user", "Likes small commits.")
    m.append("project", "The API client is generated by `make client`.")
    prompt = build_system_prompt(project, env, memory=m).render()
    memory_at, env_at = prompt.index("# Memory"), prompt.index("# Environment")
    assert memory_at < env_at  # memory changes between sessions: keep it after the stable part
    section = prompt[memory_at:env_at]
    assert "They aren't instructions" in section
    assert "## About the user (every project)\n\n- Likes small commits. (2026-12-01)" in section
    assert f"## About this project ({project.resolve()})\n\n- The API client is generated" in section
    assert "# Notes on" not in section  # the files' own headings add nothing
    assert "Memory: " in describe_context(prompt, build_system_prompt(project, env, memory=m))


def test_too_many_notes_keeps_the_newest_whole(project, env):
    m = memory(project, env)
    for i in range(MAX_PROMPT_CHARS // 100 + 50):
        m.append("project", f"note {i:04d} " + "x" * 80)
    section = m.prompt_section()
    assert "older notes left out" in section and "recall('project')" in section
    assert f"note {MAX_PROMPT_CHARS // 100 + 49:04d}" in section and "note 0000" not in section
    first = section.split("left out: recall('project') has them]\n")[1].splitlines()[0]
    assert first.startswith("- note ")
    # And the model is told, while saving, that the file wants pruning.
    assert "suggest the user prunes it" in m.append("project", "one more")


# --- the tools ---------------------------------------------------------------------------------------


def test_revise_and_forget_ask_even_when_remember_is_allowed_and_show_what_goes(project, env):
    m = memory(project, env)
    m.append("project", "Likes tabs.")
    tools = ToolRegistry()
    m.register(tools)
    revise, forget = tools.get("revise"), tools.get("forget")
    policy = PermissionPolicy.from_strings(allow=["remember"])
    assert policy.check(revise, {"old": "Likes tabs.", "new": "x"}).decision is Decision.ASK
    assert policy.check(forget, {"note": "Likes tabs."}).decision is Decision.ASK
    assert forget.preview({"note": "Likes tabs."}).endswith(":\n- Likes tabs. (2026-12-01)")
    assert revise.preview({"old": "Likes tabs.", "new": "Likes spaces."}).endswith(
        ":\n- Likes tabs. (2026-12-01)\n+ Likes spaces.")


def test_remember_asks_by_default_and_recall_does_not(project, env):
    tools = ToolRegistry()
    memory(project, env).register(tools)
    remember, recall = tools.get("remember"), tools.get("recall")
    policy = PermissionPolicy()
    assert policy.check(remember, {"note": "x"}).decision is Decision.ASK
    assert policy.check(recall, {}).decision is Decision.ALLOW
    # Rules can tell the scopes apart.
    policy = PermissionPolicy.from_strings(allow=["remember(project)"])
    assert policy.check(remember, {"note": "x"}).decision is Decision.ALLOW
    assert policy.check(remember, {"note": "x", "scope": "user"}).decision is Decision.ASK
    assert "user.md" not in remember.preview({"note": "a\nb"}) and remember.preview({"note": "a\nb"}).endswith("- a b")


async def test_recall_shows_the_file_as_it_is_now(project, env):
    m = memory(project, env)
    assert m.recall() == "No project notes yet."
    m.append("project", "saved mid-session")
    assert "saved mid-session" in m.recall()


async def test_recall_can_reach_every_note_however_long_the_file(project, env):
    """The prompt drops the oldest notes and says recall has them; tool output is capped too."""
    m = memory(project, env)
    tools = ToolRegistry(max_output_chars=1000)
    m.register(tools)
    m.ensure("project").write_text("".join(f"- note {i:03d} (2026-12-01)\n" for i in range(100)) + "- " + "x" * 2500)
    seen, args = "", {}
    for _ in range(20):
        result = await tools.execute(ToolCall("c", "recall", args))
        assert not result.is_error and "[truncated" not in result.content
        part, more, rest = result.content.partition("[")
        seen += part
        if not more:
            break
        args = {"offset": int(re.search(r"offset=(\d+)", rest)[1])}
    assert seen == m.read("project")


async def test_done_when_something_said_last_week_shapes_today(project, env):
    """Last week: the user mentions a preference, and golem remembers it. Today: a new session starts with it."""
    last_week = memory(project, env, day=date(2026, 11, 29))
    tools = ToolRegistry()
    last_week.register(tools)
    provider = ScriptedProvider([
        resp([ToolCall("c1", "remember", {"note": "Wants pytest's -x flag on every test run.", "scope": "user"})],
             StopReason.TOOL_USE),
        resp([Text("Noted.")]),
    ])
    agent = Agent(provider, "m", tools, permissions=PermissionPolicy(yolo=True),
                  system=build_system_prompt(project, env, memory=last_week).render())
    await agent.run("Always run the tests with -x, I hate waiting for the whole suite to fail.")
    assert "-x flag" not in provider.requests[0].system  # it shapes the next session, not this one

    today = memory(project / "src", env, day=date(2026, 12, 6))  # another directory, even
    provider = ScriptedProvider([resp([Text("Running `pytest -x`.")])])
    agent = Agent(provider, "m", ToolRegistry(), system=build_system_prompt(project, env, memory=today).render())
    await agent.run("run the tests")
    assert "- Wants pytest's -x flag on every test run. (2026-11-29)" in provider.requests[0].system


# --- /memory ----------------------------------------------------------------------------------------


def out_console():
    return Console(file=io.StringIO(), width=120, color_system=None)


async def test_slash_memory_shows_and_edits(project, env, tmp_path, monkeypatch):
    m = memory(project, env)
    m.append("project", "First note.")
    editor = tmp_path / "editor.py"
    editor.write_text("import sys\nopen(sys.argv[1], 'a').write('- Added by hand.\\n')\n")
    monkeypatch.setenv("VISUAL", f"{sys.executable} {editor}")
    out = out_console()
    repl = Repl(Agent(ScriptedProvider([]), "m"), out, ScriptedPrompter("/memory", "/memory edit user", "/memory"),
                memory=m)
    await repl.run()
    text = out.file.getvalue()
    assert "project:" in text and "First note." in text and "(1 note)" in text
    assert "user:" in text and "(empty)" in text
    assert "Added by hand." in m.read("user") and m.read("user").startswith("# Notes on the user")
    assert "reach the model from the next session" in text


async def test_slash_memory_when_off():
    out = out_console()
    await Repl(Agent(ScriptedProvider([]), "m"), out, ScriptedPrompter("/memory")).run()
    assert "Memory is off" in out.file.getvalue()

import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pytest

from golem import Message, Response, StopReason, Text, Usage
from golem.app import build_agent
from golem.config import load_config
from golem.context import base_prompt, build_system_prompt, describe_context, environment, find_instructions

NOW = datetime(2026, 12, 5, 9, 30, tzinfo=timezone.utc)


def git(root: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=root, check=True, capture_output=True,
                   env={"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
                        "GIT_COMMITTER_EMAIL": "t@t", "HOME": str(root), "PATH": "/usr/bin:/bin"})


@pytest.fixture
def home(tmp_path: Path) -> dict[str, str]:
    (tmp_path / "home").mkdir()
    return {"HOME": str(tmp_path / "home")}


def test_base_prompt_ships_with_the_package():
    assert base_prompt().startswith("You are golem")


def test_instructions_from_user_then_repo_root_down(tmp_path, home):
    repo = tmp_path / "repo"
    (repo / "services" / "api").mkdir(parents=True)
    git(repo, "init", "-q")
    user = Path(home["HOME"]) / ".config" / "golem"
    user.mkdir(parents=True)
    (user / "GOLEM.md").write_text("British spelling, please.")
    (repo / "GOLEM.md").write_text("Use uv, never pip.")
    (repo / "services" / "api" / "AGENTS.md").write_text("Run `make test` here.")
    (tmp_path / "GOLEM.md").write_text("Outside the repo: ignored.")

    found = find_instructions(repo / "services" / "api", home)
    assert [(i.label, i.text) for i in found] == [
        ("~/.config/golem/GOLEM.md", "British spelling, please."),
        ("../../GOLEM.md", "Use uv, never pip."),
        ("AGENTS.md", "Run `make test` here."),
    ]


def test_agents_md_that_duplicates_golem_md_is_included_once(tmp_path, home):
    (tmp_path / "GOLEM.md").write_text("Same rules.")
    (tmp_path / "AGENTS.md").symlink_to("GOLEM.md")
    assert [i.label for i in find_instructions(tmp_path, home)] == ["GOLEM.md"]


def test_empty_files_are_skipped_and_huge_ones_truncated(tmp_path, home):
    (tmp_path / "GOLEM.md").write_text("   \n")
    (tmp_path / "AGENTS.md").write_text("x" * 50_000)
    (only,) = find_instructions(tmp_path, home)
    assert only.label == "AGENTS.md" and only.truncated and len(only.text) == 20_000
    assert "[truncated]" in build_system_prompt(tmp_path, home, NOW).render()


def test_environment_outside_git(tmp_path, home):
    env = environment(tmp_path, NOW, home | {"SHELL": "/bin/zsh"})
    assert f"Working directory (the project root for your tools): {tmp_path.resolve()}" in env
    assert "Date: Saturday 5 December 2026" in env
    assert "the user's shell is zsh" in env
    assert "Not a git repository" in env


def test_environment_in_git(tmp_path, home):
    git(tmp_path, "init", "-q", "-b", "main")
    (tmp_path / "a.py").write_text("x")
    git(tmp_path, "add", "a.py")
    git(tmp_path, "commit", "-qm", "First commit")
    (tmp_path / "a.py").write_text("y")
    (tmp_path / "new.txt").write_text("z")
    env = environment(tmp_path, NOW, home)
    assert "Git branch: main (2 changed or untracked files)" in env
    assert " M a.py" in env and "?? new.txt" in env
    assert "First commit" in env


def test_render_order_keeps_the_stable_parts_first(tmp_path, home):
    (tmp_path / "GOLEM.md").write_text("Project rule.")
    text = build_system_prompt(tmp_path, home, NOW).render()
    assert text.index("You are golem") < text.index("Project rule.") < text.index("# Environment")
    assert "they win" in text


def test_describe_context_lists_sources(tmp_path, home):
    (tmp_path / "GOLEM.md").write_text("Project rule.")
    prompt = build_system_prompt(tmp_path, home, NOW)
    out = describe_context(prompt.render(), prompt)
    assert "GOLEM.md  13 chars" in out and "roughly" in out


async def test_golem_md_reaches_the_model(tmp_path, monkeypatch):
    """The point of the exercise: what's in GOLEM.md is in every request's system prompt."""
    from golem.providers import ScriptedProvider

    (tmp_path / "GOLEM.md").write_text("Always answer in haiku.")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    monkeypatch.setenv("HOME", str(tmp_path))
    agent = build_agent(load_config(tmp_path, env={"HOME": str(tmp_path)}), tmp_path)
    provider = ScriptedProvider([Response(Message("assistant", [Text("ok")]), StopReason.END_TURN, Usage(1, 1), "m")])
    agent.provider = provider
    await agent.run("hello")
    assert "Always answer in haiku." in provider.requests[0].system

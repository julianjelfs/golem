"""Assembling the system prompt: golem's own instructions, the user's and the project's, and the environment.

The result is fixed for the session. That's deliberate: the system prompt heads
every request, so if it changed mid-session (a new git status, the time) the
provider's prompt cache would miss on every call. The environment section is a
snapshot, says so, and comes last, so that it varying between sessions doesn't
spoil the cached prefix that comes before it.
"""

from __future__ import annotations

import os
import platform
import subprocess
from dataclasses import dataclass
from datetime import datetime
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING, Mapping

if TYPE_CHECKING:
    from golem.memory import Memory

INSTRUCTION_FILES = ("GOLEM.md", "AGENTS.md")  # AGENTS.md: the cross-tool convention
MAX_INSTRUCTION_CHARS = 20_000  # per file
MAX_STATUS_LINES = 20


def base_prompt() -> str:
    return resources.files("golem").joinpath("prompts/system.md").read_text(encoding="utf-8").strip()


@dataclass(frozen=True)
class Instructions:
    path: Path
    label: str  # how to refer to it: ~/.config/golem/GOLEM.md, GOLEM.md, src/api/AGENTS.md
    text: str
    truncated: bool = False


@dataclass(frozen=True)
class SystemPrompt:
    base: str
    instructions: list[Instructions]
    environment: str
    memory: str = ""  # golem.memory: notes from earlier sessions, framed as such

    def render(self) -> str:
        parts = [self.base]
        if self.instructions:
            section = [
                "# Instructions from the user and the project",
                "These were written by the user or their team for this kind of work. Follow them; "
                "where they conflict with the guidance above, they win. Later files are more specific.",
            ]
            for ins in self.instructions:
                body = ins.text + ("\n\n[truncated]" if ins.truncated else "")
                section.append(f"## {ins.label}\n\n{body}")
            parts.append("\n\n".join(section))
        if self.memory:
            parts.append(self.memory)
        parts.append(self.environment)
        return "\n\n".join(parts)


def user_instructions_path(env: Mapping[str, str]) -> Path:
    base = env.get("XDG_CONFIG_HOME") or str(Path(env.get("HOME", "~")).expanduser() / ".config")
    return Path(base) / "golem" / "GOLEM.md"


def _git(root: Path, *args: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args], cwd=root, capture_output=True, text=True, timeout=3,
            env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"},  # a read shouldn't take index.lock
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout.rstrip("\n") if result.returncode == 0 else None


def _instruction_dirs(root: Path) -> list[Path]:
    """From the repository root down to root: a monorepo's top-level GOLEM.md applies in its subdirectories."""
    root = root.resolve()
    top = _git(root, "rev-parse", "--show-toplevel")
    top_path = Path(top).resolve() if top else root
    if not root.is_relative_to(top_path):
        return [root]
    dirs = [root, *[p for p in root.parents if p.is_relative_to(top_path)]]
    return list(reversed(dirs))


def _read(path: Path, label: str) -> Instructions | None:
    try:
        text = path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None
    if not text:
        return None
    if len(text) > MAX_INSTRUCTION_CHARS:
        return Instructions(path, label, text[:MAX_INSTRUCTION_CHARS], truncated=True)
    return Instructions(path, label, text)


def _tilde(path: Path, env: Mapping[str, str]) -> str:
    home = Path(env.get("HOME", "~")).expanduser()
    return "~/" + path.relative_to(home).as_posix() if path.is_relative_to(home) else str(path)


def find_instructions(root: Path, env: Mapping[str, str] = os.environ) -> list[Instructions]:
    """The user's GOLEM.md, then GOLEM.md and AGENTS.md from the repository root down to `root`."""
    found: list[Instructions] = []
    user = user_instructions_path(env)
    if ins := _read(user, _tilde(user, env)):
        found.append(ins)
    seen_texts = {i.text for i in found}
    root = root.resolve()
    for directory in _instruction_dirs(root):
        for name in INSTRUCTION_FILES:
            path = directory / name
            if not path.is_file():
                continue
            rel = os.path.relpath(path, root)
            ins = _read(path, Path(rel).as_posix())
            # AGENTS.md is often a symlink to, or a copy of, GOLEM.md: once is enough.
            if ins and ins.text not in seen_texts:
                found.append(ins)
                seen_texts.add(ins.text)
    return found


def environment(root: Path, now: datetime | None = None, env: Mapping[str, str] = os.environ) -> str:
    now = now or datetime.now().astimezone()
    shell = Path(env.get("SHELL", "")).name or "unknown"
    lines = [
        "# Environment",
        "A snapshot from the start of this session; check with the shell if the current state matters.",
        "",
        f"- Working directory (the project root for your tools): {root.resolve()}",
        f"- Platform: {platform.system()} {platform.release()}; the user's shell is {shell}, tools run bash",
        f"- Date: {now:%A %-d %B %Y}",
    ]
    branch = _git(root, "rev-parse", "--abbrev-ref", "HEAD")
    if branch is None:
        lines.append("- Not a git repository")
        return "\n".join(lines)
    status = (_git(root, "status", "--porcelain") or "").splitlines()
    summary = "clean" if not status else f"{len(status)} changed or untracked file{'s' if len(status) != 1 else ''}"
    lines.append(f"- Git branch: {branch} ({summary})")
    if status:
        shown = status[:MAX_STATUS_LINES]
        more = f"\n  … and {len(status) - len(shown)} more" if len(status) > len(shown) else ""
        lines.append("- Git status:\n" + "\n".join(f"  {s}" for s in shown) + more)
    if log := _git(root, "log", "--oneline", "-5", "--no-decorate"):
        lines.append("- Recent commits:\n" + "\n".join(f"  {c}" for c in log.splitlines()))
    return "\n".join(lines)


def build_system_prompt(root: Path, env: Mapping[str, str] = os.environ, now: datetime | None = None,
                        memory: Memory | None = None) -> SystemPrompt:
    return SystemPrompt(base_prompt(), find_instructions(root, env), environment(root, now, env),
                        memory.prompt_section() if memory else "")


def describe_context(system: str, prompt: SystemPrompt | None = None) -> str:
    """For /context and `golem context`: what's in the system prompt and where it came from."""
    lines = ["─── system prompt ───", system, "─── end ───"]
    if prompt is not None:
        if prompt.instructions:
            lines.append("Instruction files, in order:")
            for ins in prompt.instructions:
                note = " (truncated)" if ins.truncated else ""
                lines.append(f"  {ins.label}  {len(ins.text):,} chars{note}")
        else:
            lines.append("No instruction files found (GOLEM.md or AGENTS.md here or up to the repo root, "
                         "or ~/.config/golem/GOLEM.md).")
        if prompt.memory:
            lines.append(f"Memory: {len(prompt.memory):,} chars (see /memory or `golem memory`).")
    # A rough guide: about four characters a token for English and code.
    lines.append(f"{len(system):,} characters, roughly {len(system) // 4:,} tokens.")
    return "\n".join(lines)

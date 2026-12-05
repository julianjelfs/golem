"""Filesystem helpers for tools: a sandbox root, file listing that respects ignores, glob matching."""

from __future__ import annotations

import asyncio
import os
import re
from functools import lru_cache
from pathlib import Path

# Skipped when walking a directory that isn't a git repo (git handles it otherwise).
DEFAULT_IGNORES = {
    ".git", ".hg", ".svn", "node_modules", ".venv", "venv", "__pycache__", ".mypy_cache",
    ".pytest_cache", ".ruff_cache", ".tox", "dist", "build", "target", ".next", ".idea",
}


class SandboxError(PermissionError):
    pass


class Sandbox:
    """Confines tool paths to a root directory, symlinks included."""

    def __init__(self, root: Path):
        self.root = root.resolve()

    def resolve(self, path: str) -> Path:
        p = (self.root / path).resolve()  # resolve() follows symlinks, so check afterwards
        if not p.is_relative_to(self.root):
            raise SandboxError(f"{path} is outside the project directory ({self.root})")
        return p

    def contains(self, path: Path) -> bool:
        return path.resolve().is_relative_to(self.root)

    def relative(self, path: Path) -> str:
        return path.relative_to(self.root).as_posix() if path != self.root else "."


async def run(cmd: list[str], cwd: Path) -> tuple[int, bytes, bytes]:
    """Run a command asynchronously; if we're cancelled, so is the process."""
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        cwd=cwd,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        out, err = await proc.communicate()
    except BaseException:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()
        raise
    return proc.returncode or 0, out, err


async def in_git_repo(path: Path) -> bool:
    try:
        code, out, _ = await run(["git", "rev-parse", "--is-inside-work-tree"], cwd=path)
    except FileNotFoundError:
        return False
    return code == 0 and out.strip() == b"true"


async def list_files(sandbox: Sandbox, base: Path) -> list[Path]:
    """Every non-ignored file under base."""
    try:
        code, out, _ = await run(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"], cwd=base
        )
    except FileNotFoundError:  # git not installed
        code = 1
    if code == 0:
        files = [base / name for name in out.decode("utf-8", "surrogateescape").split("\0") if name]
        # --cached includes files deleted from the working tree but not yet from the index.
        return [f for f in files if f.is_file() and sandbox.contains(f)]

    found = []
    for directory, dirnames, filenames in os.walk(base):
        dirnames[:] = sorted(d for d in dirnames if d not in DEFAULT_IGNORES)
        for name in filenames:
            path = Path(directory) / name
            if sandbox.contains(path):
                found.append(path)
    return found


@lru_cache(maxsize=256)
def glob_regex(pattern: str) -> re.Pattern[str]:
    """Translate a glob to a regex over POSIX relative paths.

    `*` and `?` stay within one path segment, `**` crosses segments, `[...]` is a
    character class. A pattern with no slash matches the file name at any depth,
    as in .gitignore, so `*.py` finds Python files everywhere.
    """
    anywhere = "/" not in pattern
    i, out = 0, []
    while i < len(pattern):
        c = pattern[i]
        if pattern.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif pattern.startswith("**", i):
            out.append(".*")
            i += 2
        elif c == "*":
            out.append("[^/]*")
            i += 1
        elif c == "?":
            out.append("[^/]")
            i += 1
        elif c == "[" and (end := pattern.find("]", i + 2)) != -1:
            body = pattern[i + 1 : end]
            out.append("[" + ("^" + body[1:] if body.startswith("!") else body) + "]")
            i = end + 1
        else:
            out.append(re.escape(c))
            i += 1
    body = "".join(out)
    return re.compile(("(?:.*/)?" if anywhere else "") + body + r"\Z")


def glob_match(pattern: str, relative_path: str) -> bool:
    return glob_regex(pattern).match(relative_path) is not None


def is_binary(path: Path) -> bool:
    try:
        with path.open("rb") as f:
            return b"\0" in f.read(8192)
    except OSError:
        return True

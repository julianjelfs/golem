"""Filesystem tools. Docstrings are what the model reads, so they're written for it."""

from __future__ import annotations

import os
import re
import shutil
import stat
from pathlib import Path

from golem.fs import DEFAULT_IGNORES, Sandbox, glob_match, in_git_repo, is_binary, list_files, run
from golem.editing import EditError, apply_edit, detect_newline, digest, snippet, unified_diff
from golem.shell import ShellTool
from golem.tools import Tool, ToolOutput, ToolRegistry

MAX_GLOB_RESULTS = 200
MAX_GREP_LINES = 250
MAX_LINE_CHARS = 2000
READ_CHAR_BUDGET = 16000  # below the registry's truncation limit, so line numbers survive


class FileTools:
    def __init__(self, root: Path, use_ripgrep: bool | None = None):
        self.sandbox = Sandbox(root)
        self.rg = shutil.which("rg") if use_ripgrep in (None, True) else None
        # Hash of each file's bytes when the model last read (or wrote) it. Edits
        # are refused for files it hasn't read, or that changed since: no blind
        # overwrites of work it has never seen, or that someone else just did.
        self._seen: dict[Path, str] = {}

    def register(self, registry: ToolRegistry) -> None:
        for fn in (self.list_dir, self.glob, self.grep, self.read_file):
            registry.add(Tool.from_function(fn, subject=self.path_subject))
        registry.add(
            Tool.from_function(
                self.edit_file, mutating=True, subject=self.path_subject, preview=self.preview_edit
            )
        )
        registry.add(
            Tool.from_function(
                self.write_file, mutating=True, subject=self.path_subject, preview=self.preview_write
            )
        )
        registry.on_reset(self._seen.clear)

    def path_subject(self, args: dict) -> str:
        """Permission rules match the project-relative path, however the model spelt it."""
        return self.sandbox.relative(self.sandbox.resolve(args.get("path", ".")))

    async def list_dir(self, path: str = ".") -> str:
        """List a directory's entries (directories end with /). Paths are relative to the project root."""
        target = self.sandbox.resolve(path)
        entries = sorted(target.iterdir())
        return "\n".join(f"{e.name}/" if e.is_dir() else e.name for e in entries) or "(empty)"

    async def glob(self, pattern: str, path: str = ".") -> str:
        """Find files by name pattern, most recently modified first. Respects .gitignore.

        `*` matches within a path segment and `**` across segments. A pattern without
        a slash matches file names at any depth: `*.py`, `test_*`. With a slash it
        matches the path relative to `path`: `src/**/*.ts`, `docs/*.md`.
        """
        base = self.sandbox.resolve(path)
        files = [f for f in await list_files(self.sandbox, base) if glob_match(pattern, f.relative_to(base).as_posix())]
        files.sort(key=lambda f: f.stat().st_mtime, reverse=True)
        lines = [self.sandbox.relative(f) for f in files[:MAX_GLOB_RESULTS]]
        if len(files) > MAX_GLOB_RESULTS:
            lines.append(f"[{len(files) - MAX_GLOB_RESULTS} more not shown; narrow the pattern]")
        return "\n".join(lines) or "No files match."

    async def grep(
        self,
        pattern: str,
        path: str = ".",
        glob: str | None = None,
        context: int = 0,
        ignore_case: bool = False,
    ) -> str:
        """Search file contents with a regular expression. Respects .gitignore.

        Output lines are `path:line:text` for matches and `path-line-text` for
        context lines. `glob` filters which files are searched (e.g. "*.py");
        `context` adds that many lines around each match.
        """
        base = self.sandbox.resolve(path)
        context = max(0, min(context, 10))
        if self.rg:
            lines = await self._grep_rg(pattern, base, glob, context, ignore_case)
        else:
            lines = await self._grep_python(pattern, base, glob, context, ignore_case)
        if not lines:
            return "No matches."
        if len(lines) > MAX_GREP_LINES:
            dropped = len(lines) - MAX_GREP_LINES
            lines = lines[:MAX_GREP_LINES] + [f"[{dropped} more lines not shown; narrow the search]"]
        return "\n".join(lines)

    async def _grep_rg(self, pattern: str, base: Path, glob: str | None, context: int, ignore_case: bool) -> list[str]:
        cmd = [
            self.rg, "--line-number", "--no-heading", "--with-filename", "--color=never",
            "--hidden", "--glob=!.git/", "--max-columns=300", "--max-columns-preview",
            "--sort=path",
        ]
        if not await in_git_repo(base):
            # ripgrep only honours ignore files; outside git, skip the same junk
            # directories list_files does, so both search paths agree.
            cmd += [f"--glob=!{name}/" for name in sorted(DEFAULT_IGNORES)]
        if glob:
            cmd.append(f"--glob={glob}")
        if context:
            cmd.append(f"--context={context}")
        if ignore_case:
            cmd.append("--ignore-case")
        # Search "." from the root of the sandbox, so paths come out project-relative.
        cmd += ["--regexp", pattern, "--", self.sandbox.relative(base)]
        code, out, err = await run(cmd, cwd=self.sandbox.root)
        if code == 1:
            return []
        if code != 0:
            raise ValueError(err.decode(errors="replace").strip() or f"ripgrep exited with {code}")
        return [_strip_dot_slash(line) for line in out.decode(errors="replace").splitlines()]

    async def _grep_python(self, pattern: str, base: Path, glob: str | None, context: int, ignore_case: bool) -> list[str]:
        """Same output as the ripgrep path, for machines without it. Python regex syntax, not Rust's."""
        regex = re.compile(pattern, re.IGNORECASE if ignore_case else 0)
        files = sorted(await list_files(self.sandbox, base))
        out: list[str] = []
        for f in files:
            rel = self.sandbox.relative(f)
            if glob and not glob_match(glob, f.relative_to(base).as_posix()):
                continue
            if is_binary(f):
                continue
            try:
                lines = f.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                continue
            hits = [i for i, line in enumerate(lines) if regex.search(line)]
            if not hits:
                continue
            shown: set[int] = set()
            last = None
            for i in hits:
                for j in range(max(0, i - context), min(len(lines), i + context + 1)):
                    if j in shown:
                        continue
                    if context and last is not None and j > last + 1:
                        out.append("--")
                    sep = ":" if j == i or regex.search(lines[j]) else "-"
                    text = lines[j] if len(lines[j]) <= 300 else lines[j][:300] + " [... omitted]"
                    out.append(f"{rel}{sep}{j + 1}{sep}{text}")
                    shown.add(j)
                    last = j
            if context:
                out.append("--")
        if out and out[-1] == "--":
            out.pop()
        return out

    async def read_file(self, path: str, offset: int = 1, limit: int = 2000) -> str:
        """Read a text file with line numbers. For large files, read in parts with offset (1-based) and limit."""
        target = self.sandbox.resolve(path)
        if not target.is_file():
            raise FileNotFoundError(f"{path} is not a file")
        if is_binary(target):
            return f"{path} looks like a binary file; not shown."
        data = target.read_bytes()
        self._seen[target] = digest(data)
        lines = data.decode("utf-8", errors="replace").splitlines()
        if not lines:
            return f"{path} is empty."
        start = max(1, offset)
        if start > len(lines):
            return f"{path} has only {len(lines)} lines."
        out, used = [], 0
        end = start - 1
        for n in range(start, min(len(lines), start - 1 + max(1, limit)) + 1):
            text = lines[n - 1]
            if len(text) > MAX_LINE_CHARS:
                text = text[:MAX_LINE_CHARS] + " [... line truncated]"
            entry = f"{n:>6}\t{text}"
            if out and used + len(entry) > READ_CHAR_BUDGET:
                break
            out.append(entry)
            used += len(entry) + 1
            end = n
        if end < len(lines):
            out.append(f"[showing lines {start}-{end} of {len(lines)}; continue with offset={end + 1}]")
        return "\n".join(out)


    # --- editing ---

    async def edit_file(self, path: str, old: str, new: str, replace_all: bool = False) -> ToolOutput:
        """Replace exact text in a file. Read the file first.

        `old` must match the file exactly, including indentation and whitespace,
        and must appear once; include enough surrounding lines to make it unique,
        or set replace_all to change every occurrence. Copy text from read_file
        output without the line-number prefixes.
        """
        target, rel, before, after, count = self._plan_edit(path, old, new, replace_all)
        self._write(target, after)
        first_change = len(os.path.commonprefix([before, after]))
        return ToolOutput(
            f"Edited {rel} ({count} replacement{'s' if count != 1 else ''}). Now reads:\n"
            + snippet(after, first_change),
            display=unified_diff(rel, before, after),
        )

    def preview_edit(self, args: dict) -> str:
        _, rel, before, after, _ = self._plan_edit(
            args["path"], args["old"], args["new"], args.get("replace_all", False)
        )
        return unified_diff(rel, before, after)

    async def write_file(self, path: str, content: str) -> ToolOutput:
        """Create a file, or replace one entirely. Parent directories are created as needed.

        To change part of an existing file, prefer edit_file. Replacing an existing
        file requires having read it first.
        """
        target, rel, before, after = self._plan_write(path, content)
        self._write(target, after)
        verb = "Created" if before is None else "Replaced"
        lines = after.count("\n") + (0 if after.endswith("\n") or not after else 1)
        return ToolOutput(f"{verb} {rel} ({lines} lines).", display=unified_diff(rel, before or "", after))

    def preview_write(self, args: dict) -> str:
        _, rel, before, after = self._plan_write(args["path"], args["content"])
        return unified_diff(rel, before or "", after)

    def _plan_edit(self, path: str, old: str, new: str, replace_all: bool) -> tuple[Path, str, str, str, int]:
        target = self.sandbox.resolve(path)
        if not target.exists():
            raise FileNotFoundError(f"{path} does not exist. Use write_file to create it.")
        before = self._current_text(path, target)
        after, count = apply_edit(before, old, new, replace_all)
        return target, self.sandbox.relative(target), before, after, count

    def _plan_write(self, path: str, content: str) -> tuple[Path, str, str | None, str]:
        target = self.sandbox.resolve(path)
        before = self._current_text(path, target) if target.exists() else None
        if before is not None and detect_newline(before) == "\r\n" and "\r\n" not in content:
            content = content.replace("\n", "\r\n")  # keep the file's line-ending style
        return target, self.sandbox.relative(target), before, content

    def _current_text(self, path: str, target: Path) -> str:
        if not target.is_file():
            raise EditError(f"{path} is not a regular file.")
        data = target.read_bytes()
        seen = self._seen.get(target)
        if seen is None:
            raise EditError(f"Read {path} with read_file before changing it.")
        if seen != digest(data):
            raise EditError(
                f"{path} has changed since you last read it (the user or a command may have "
                "edited it). Read it again before changing it."
            )
        try:
            return data.decode("utf-8")
        except UnicodeDecodeError:
            raise EditError(f"{path} isn't UTF-8 text, so it can't be edited here.")

    def _write(self, target: Path, text: str) -> None:
        """Write atomically: a crash mid-write leaves the old file, not half a new one."""
        target.parent.mkdir(parents=True, exist_ok=True)
        data = text.encode("utf-8")
        tmp = target.with_name(f".{target.name}.golem-tmp")
        try:
            tmp.write_bytes(data)
            if target.exists():
                os.chmod(tmp, stat.S_IMODE(target.stat().st_mode))
            os.replace(tmp, target)
        finally:
            tmp.unlink(missing_ok=True)
        self._seen[target] = digest(data)


def _strip_dot_slash(line: str) -> str:
    return line[2:] if line.startswith("./") else line


def register_builtins(registry: ToolRegistry, root: Path) -> None:
    FileTools(root).register(registry)
    ShellTool(root).register(registry)

"""Pure text-editing logic for the edit tools: matching, diffs, snippets. No I/O."""

from __future__ import annotations

import difflib
import hashlib
import re

_LINE_NUMBER_PREFIX = re.compile(r"^\s*\d+\t")


class EditError(ValueError):
    """An edit that can't be applied. The message is written for the model."""


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def detect_newline(text: str) -> str:
    return "\r\n" if "\r\n" in text else "\n"


def apply_edit(content: str, old: str, new: str, replace_all: bool = False) -> tuple[str, int]:
    """Replace `old` with `new`. Returns (new content, number of replacements)."""
    if old == new:
        raise EditError("old and new are identical; nothing to change.")
    if not old:
        raise EditError("old must not be empty. To create or replace a whole file, use write_file.")

    # The model writes "\n"; a CRLF file has "\r\n". Match in the file's own style.
    if detect_newline(content) == "\r\n" and "\r\n" not in old:
        old, new = old.replace("\n", "\r\n"), new.replace("\n", "\r\n")

    count = content.count(old)
    if count == 0:
        raise EditError(_no_match_hint(content, old))
    if count > 1 and not replace_all:
        lines = [content[: m.start()].count("\n") + 1 for m in re.finditer(re.escape(old), content)]
        raise EditError(
            f"old matches {count} places (lines {', '.join(map(str, lines[:10]))}). Include more "
            "surrounding text to make it unique, or set replace_all to change every one."
        )
    return content.replace(old, new), count


def _no_match_hint(content: str, old: str) -> str:
    message = "old was not found in the file."
    old_lines = old.splitlines()
    if old_lines and all(_LINE_NUMBER_PREFIX.match(line) for line in old_lines if line.strip()):
        return message + (
            " It looks like it includes read_file's line-number prefixes; copy only the text after the tab."
        )
    squashed = re.sub(r"\s+", " ", old).strip()
    for number, line in enumerate(content.splitlines(), 1):
        if squashed and squashed.split(" ")[0] in line:
            window = " ".join(content.splitlines()[number - 1 : number - 1 + len(old_lines)])
            if re.sub(r"\s+", " ", window).strip() == squashed:
                return message + (
                    f" Text matching apart from whitespace starts at line {number}: "
                    "check indentation, tabs versus spaces, and trailing spaces."
                )
    return message + " Read the file again and copy the text exactly."


def unified_diff(path: str, before: str, after: str, max_lines: int = 80) -> str:
    lines = list(
        difflib.unified_diff(
            before.splitlines(), after.splitlines(), f"a/{path}", f"b/{path}", lineterm="", n=3
        )
    )
    if len(lines) > max_lines:
        lines = lines[:max_lines] + [f"... ({len(lines) - max_lines} more diff lines)"]
    return "\n".join(lines)


def snippet(content: str, around: int, context: int = 4) -> str:
    """Numbered lines around a character offset, so the model sees the result of its edit."""
    lines = content.splitlines()
    line = content[:around].count("\n")
    start, end = max(0, line - context), min(len(lines), line + context + 1)
    return "\n".join(f"{n + 1:>6}\t{lines[n]}" for n in range(start, end))

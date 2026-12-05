"""A few harmless tools to give the loop something to do. Read-only, for now."""

from __future__ import annotations

from pathlib import Path

from golem.tools import ToolRegistry


def register_builtins(registry: ToolRegistry, root: Path) -> None:
    root = root.resolve()

    def _resolve(path: str) -> Path:
        p = (root / path).resolve()
        if not p.is_relative_to(root):
            raise PermissionError(f"{path} is outside {root}")
        return p

    @registry.tool
    def list_dir(path: str = ".") -> str:
        """List the entries in a directory, relative to the working directory."""
        entries = sorted(_resolve(path).iterdir())
        return "\n".join(f"{e.name}/" if e.is_dir() else e.name for e in entries) or "(empty)"

    @registry.tool
    def read_file(path: str) -> str:
        """Read a UTF-8 text file, relative to the working directory."""
        return _resolve(path).read_text(encoding="utf-8")

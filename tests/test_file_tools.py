import os
import subprocess
from pathlib import Path

import pytest

from golem.builtin_tools import MAX_GLOB_RESULTS, READ_CHAR_BUDGET, FileTools
from golem.fs import SandboxError, glob_match


def git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    files = {
        ".gitignore": "ignored.txt\nbuild/\n",
        "README.md": "# Demo\nCall parse_config to start.\n",
        "src/app.py": "from .config import parse_config\n\n\ndef main():\n    return parse_config('x')\n",
        "src/config.py": "def parse_config(path):\n    return {}\n",
        "src/nested/deep.py": "# nothing to see\n",
        "tests/test_app.py": "def test_main():\n    assert True\n",
        "ignored.txt": "parse_config secret\n",
        "build/out.py": "parse_config = None\n",
        ".github/workflow.yml": "run: parse_config\n",
    }
    for name, text in files.items():
        p = root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    (root / "data.bin").write_bytes(b"\x00\x01parse_config")
    git(root, "init", "-q")
    # Give files distinct modification times: config.py newest, app.py oldest.
    for age, name in enumerate(["src/config.py", "src/nested/deep.py", "tests/test_app.py", "src/app.py"]):
        t = 1_700_000_000 - age * 100
        os.utime(root / name, (t, t))
    return root


@pytest.fixture(params=["ripgrep", "python"])
def tools(request, repo) -> FileTools:
    return FileTools(repo, use_ripgrep=request.param == "ripgrep")


@pytest.mark.parametrize(
    "pattern, path, expected",
    [
        ("*.py", "src/app.py", True),
        ("*.py", "src/nested/deep.py", True),
        ("src/*.py", "src/nested/deep.py", False),
        ("src/**/*.py", "src/nested/deep.py", True),
        ("src/**/*.py", "src/app.py", True),
        ("test_*", "tests/test_app.py", True),
        ("*.[jt]s", "a/b.ts", True),
        ("*.[!jt]s", "a/b.ts", False),
        ("?.md", "ab.md", False),
        ("docs/*.md", "docs/x.md", True),
    ],
)
def test_glob_match(pattern, path, expected):
    assert glob_match(pattern, path) is expected


async def test_glob_respects_gitignore_and_sorts_newest_first(tools):
    out = (await tools.glob("*.py")).splitlines()
    assert out == ["src/config.py", "src/nested/deep.py", "tests/test_app.py", "src/app.py"]


async def test_glob_relative_to_path(tools):
    assert (await tools.glob("*.py", path="src/nested")).splitlines() == ["src/nested/deep.py"]
    assert await tools.glob("*.rs") == "No files match."


async def test_glob_caps_results(tmp_path):
    for i in range(MAX_GLOB_RESULTS + 5):
        (tmp_path / f"f{i}.txt").write_text("")
    out = (await FileTools(tmp_path).glob("*.txt")).splitlines()
    assert len(out) == MAX_GLOB_RESULTS + 1 and out[-1].startswith("[5 more")


async def test_grep_finds_matches_skipping_ignored_and_binary(tools):
    out = (await tools.grep("parse_config")).splitlines()
    assert out == [
        ".github/workflow.yml:1:run: parse_config",
        "README.md:2:Call parse_config to start.",
        "src/app.py:1:from .config import parse_config",
        "src/app.py:5:    return parse_config('x')",
        "src/config.py:1:def parse_config(path):",
    ]


async def test_grep_glob_context_and_case(tools):
    out = (await tools.grep("PARSE_CONFIG", glob="*.py", context=1, ignore_case=True, path="src")).splitlines()
    assert out == [
        "src/app.py:1:from .config import parse_config",
        "src/app.py-2-",
        "--",
        "src/app.py-4-def main():",
        "src/app.py:5:    return parse_config('x')",
        "--",
        "src/config.py:1:def parse_config(path):",
        "src/config.py-2-    return {}",
    ]


async def test_grep_no_matches_and_bad_regex(tools):
    assert await tools.grep("no_such_thing") == "No matches."
    with pytest.raises(Exception):
        await tools.grep("(unclosed")


@pytest.mark.parametrize("use_ripgrep", [True, False])
async def test_outside_git_repo_default_ignores_apply(tmp_path, use_ripgrep):
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "lib.js").write_text("needle\n")
    (tmp_path / "main.js").write_text("needle\n")
    tools = FileTools(tmp_path, use_ripgrep=use_ripgrep)
    assert await tools.grep("needle") == "main.js:1:needle"
    assert await tools.glob("*.js") == "main.js"


async def test_read_file_numbers_lines_and_pages(tmp_path):
    (tmp_path / "f.txt").write_text("\n".join(f"line {i}" for i in range(1, 11)) + "\n")
    tools = FileTools(tmp_path)
    out = await tools.read_file("f.txt", offset=3, limit=2)
    assert out == "     3\tline 3\n     4\tline 4\n[showing lines 3-4 of 10; continue with offset=5]"
    assert (await tools.read_file("f.txt")).splitlines()[-1] == "    10\tline 10"
    assert await tools.read_file("f.txt", offset=50) == "f.txt has only 10 lines."


async def test_read_file_stops_at_char_budget_with_a_continuation_hint(tmp_path):
    (tmp_path / "big.txt").write_text("\n".join("x" * 100 for _ in range(1000)))
    out = await FileTools(tmp_path).read_file("big.txt")
    assert len(out) <= READ_CHAR_BUDGET + 200
    assert "continue with offset=" in out.splitlines()[-1]


async def test_read_file_refuses_binary_and_handles_empty(tmp_path):
    (tmp_path / "b.bin").write_bytes(b"\x00\x01")
    (tmp_path / "e.txt").write_text("")
    tools = FileTools(tmp_path)
    assert "binary" in await tools.read_file("b.bin")
    assert await tools.read_file("e.txt") == "e.txt is empty."


async def test_sandbox_blocks_escapes_including_symlinks(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    (tmp_path / "secret.txt").write_text("hunter2\n")
    (root / "link.txt").symlink_to(tmp_path / "secret.txt")
    tools = FileTools(root, use_ripgrep=False)
    for bad in ("../secret.txt", "link.txt", "/etc/passwd"):
        with pytest.raises(SandboxError):
            await tools.read_file(bad)
    with pytest.raises(SandboxError):
        await tools.grep("x", path="..")
    # Listing never yields files that resolve outside the root.
    assert await tools.grep("hunter2") == "No matches."

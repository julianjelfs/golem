import io
import stat
from pathlib import Path

import pytest
from rich.console import Console

from golem import Agent, Message, Response, StopReason, Text, ToolCall, ToolRegistry, Usage
from golem.agent import ToolDenied
from golem.builtin_tools import FileTools
from golem.editing import EditError, apply_edit
from golem.permissions import Answer, Approval, PermissionPolicy
from golem.providers import ScriptedProvider
from golem.providers.anthropic import request_to_wire
from golem.messages import Request, ToolSpec
from golem.ui.repl import Repl


# --- apply_edit ------------------------------------------------------------------


def test_single_replacement():
    assert apply_edit("a = 1\nb = 2\n", "b = 2", "b = 3") == ("a = 1\nb = 3\n", 1)


def test_multiple_matches_need_replace_all():
    with pytest.raises(EditError, match=r"matches 2 places \(lines 1, 3\)"):
        apply_edit("x\ny\nx\n", "x", "z")
    assert apply_edit("x\ny\nx\n", "x", "z", replace_all=True) == ("z\ny\nz\n", 2)


def test_crlf_files_keep_their_line_endings():
    content = "one\r\ntwo\r\nthree\r\n"
    assert apply_edit(content, "one\ntwo", "1\n2")[0] == "1\r\n2\r\nthree\r\n"


@pytest.mark.parametrize(
    "old, hint",
    [
        ("     2\tdef f():", "line-number prefixes"),
        ("def f():\n  return 1", "apart from whitespace starts at line 2"),
        ("nowhere", "copy the text exactly"),
    ],
)
def test_no_match_hints(old, hint):
    with pytest.raises(EditError, match=hint):
        apply_edit("import x\ndef f():\n    return 1\n", old, "y")


def test_degenerate_edits():
    with pytest.raises(EditError, match="identical"):
        apply_edit("a", "a", "a")
    with pytest.raises(EditError, match="must not be empty"):
        apply_edit("a", "", "b")


# --- the tools --------------------------------------------------------------------


@pytest.fixture
def project(tmp_path: Path):
    (tmp_path / "app.py").write_text("def main():\n    return 1\n")
    return tmp_path, FileTools(tmp_path, use_ripgrep=False)


async def test_edit_requires_a_read_first_then_succeeds(project):
    root, tools = project
    with pytest.raises(EditError, match="Read app.py with read_file"):
        await tools.edit_file("app.py", "return 1", "return 2")
    await tools.read_file("app.py")
    out = await tools.edit_file("app.py", "return 1", "return 2")
    assert (root / "app.py").read_text() == "def main():\n    return 2\n"
    assert out.content.startswith("Edited app.py (1 replacement). Now reads:")
    assert "     2\t    return 2" in out.content
    assert "-    return 1\n+    return 2" in out.display


async def test_successive_edits_without_rereading(project):
    root, tools = project
    await tools.read_file("app.py")
    await tools.edit_file("app.py", "main", "start")
    await tools.edit_file("app.py", "return 1", "return 3")  # our own write counts as seen
    assert (root / "app.py").read_text() == "def start():\n    return 3\n"


async def test_edit_refused_if_file_changed_since_read(project):
    root, tools = project
    await tools.read_file("app.py")
    (root / "app.py").write_text("def main():\n    return 42\n")  # the user edits meanwhile
    with pytest.raises(EditError, match="changed since you last read it"):
        await tools.edit_file("app.py", "return 42", "return 0")
    assert (root / "app.py").read_text() == "def main():\n    return 42\n"


async def test_write_creates_files_and_dirs_but_wont_blindly_overwrite(project):
    root, tools = project
    out = await tools.write_file("pkg/new.py", "x = 1\ny = 2\n")
    assert (root / "pkg" / "new.py").read_text() == "x = 1\ny = 2\n"
    assert out.content == "Created pkg/new.py (2 lines)."
    with pytest.raises(EditError, match="Read app.py"):
        await tools.write_file("app.py", "replaced\n")
    await tools.read_file("app.py")
    assert (await tools.write_file("app.py", "replaced\n")).content == "Replaced app.py (1 lines)."


async def test_writes_are_atomic_and_keep_mode(project):
    root, tools = project
    script = root / "run.sh"
    script.write_text("echo hi\n")
    script.chmod(0o755)
    await tools.read_file("run.sh")
    await tools.edit_file("run.sh", "hi", "there")
    assert stat.S_IMODE(script.stat().st_mode) == 0o755
    assert [p.name for p in root.iterdir() if "golem-tmp" in p.name] == []


async def test_edits_stay_in_the_sandbox(project):
    root, tools = project
    with pytest.raises(PermissionError):
        await tools.write_file("../escape.txt", "x")
    assert not (root.parent / "escape.txt").exists()


async def test_non_utf8_files_are_refused(project):
    root, tools = project
    (root / "latin.txt").write_bytes("café".encode("latin-1"))
    await tools.read_file("latin.txt")
    with pytest.raises(EditError, match="isn't UTF-8"):
        await tools.edit_file("latin.txt", "caf", "cof")


async def test_reset_forgets_reads(project):
    root, tools = project
    registry = ToolRegistry()
    tools.register(registry)
    await tools.read_file("app.py")
    registry.reset()
    with pytest.raises(EditError, match="Read app.py"):
        await tools.edit_file("app.py", "return 1", "return 2")


# --- through the agent --------------------------------------------------------------


def _resp(blocks, stop=StopReason.END_TURN):
    return Response(Message("assistant", blocks), stop, Usage(1, 1), "m")


def edit_agent(root, calls, approver=None, policy=None):
    registry = ToolRegistry()
    FileTools(root, use_ripgrep=False).register(registry)
    provider = ScriptedProvider(
        [_resp([ToolCall("r", "read_file", {"path": "app.py"})], StopReason.TOOL_USE),
         _resp(calls, StopReason.TOOL_USE),
         _resp([Text("done")])]
    )
    return Agent(provider, "m", registry, permissions=policy or PermissionPolicy(), approver=approver), provider


async def test_approver_sees_the_diff_before_anything_changes(project):
    root, _ = project
    seen = {}

    async def approver(call, tool, verdict):
        seen["preview"] = verdict.preview
        seen["file"] = (root / "app.py").read_text()
        return Answer(Approval.ONCE)

    agent, _ = edit_agent(root, [ToolCall("e", "edit_file", {"path": "app.py", "old": "return 1", "new": "return 9"})], approver)
    await agent.run("go")
    assert "+    return 9" in seen["preview"]
    assert seen["file"] == "def main():\n    return 1\n"  # not yet changed while asking
    assert (root / "app.py").read_text() == "def main():\n    return 9\n"


async def test_edits_that_would_fail_are_not_asked_about(project):
    root, _ = project
    asked = []

    async def approver(call, tool, verdict):
        asked.append(call.id)
        return Answer(Approval.ONCE)

    agent, provider = edit_agent(root, [ToolCall("e", "edit_file", {"path": "app.py", "old": "nope", "new": "x"})], approver)
    events = [e async for e in agent.stream("go")]
    assert asked == []
    assert any(isinstance(e, ToolDenied) for e in events)
    result = provider.requests[2].messages[-1].content[0]
    assert result.is_error and "EditError: old was not found" in result.content


async def test_auto_allowed_edit_shows_its_diff_in_the_repl(project):
    root, _ = project
    agent, _ = edit_agent(
        root,
        [ToolCall("e", "edit_file", {"path": "app.py", "old": "return 1", "new": "return 5"})],
        policy=PermissionPolicy.from_strings(allow=["edit_file"]),
    )

    class Lines:
        def __init__(self, *lines):
            self.lines = list(lines)

        async def prompt_async(self, message):
            if not self.lines:
                raise EOFError
            return self.lines.pop(0)

    out = Console(file=io.StringIO(), width=100, color_system=None)
    await Repl(agent, out, Lines("change it")).run()
    text = out.file.getvalue()
    assert "-    return 1" in text and "+    return 5" in text
    assert "Allow?" not in text


def test_anthropic_tools_ask_for_eager_input_streaming():
    req = Request("m", [Message.user("hi")], tools=[ToolSpec("t", "d", {"type": "object"})])
    assert request_to_wire(req, eager_input_streaming=True)["tools"][0]["eager_input_streaming"] is True
    assert "eager_input_streaming" not in request_to_wire(req)["tools"][0]

import asyncio
import io
from pathlib import Path

import pytest
from rich.console import Console

from golem import Agent, Message, Response, StopReason, Text, ToolCall, ToolRegistry, ToolResult, Usage
from golem.agent import ToolDenied, ToolStarted
from golem.builtin_tools import FileTools
from golem.config import ConfigError, load_config
from golem.permissions import (
    NO_ONE_TO_ASK,
    Answer,
    Approval,
    Decision,
    PermissionPolicy,
    Rule,
    RuleError,
)
from golem.providers import ScriptedProvider
from golem.tools import Tool
from golem.ui.repl import Repl


def shell_tool() -> Tool:
    async def shell(command: str) -> str:
        """Run a command."""
        return f"ran {command}"

    return Tool.from_function(shell, mutating=True, subject=lambda a: a["command"])


def reader_tool() -> Tool:
    async def peek(path: str) -> str:
        """Read."""
        return "contents"

    return Tool.from_function(peek, subject=lambda a: a["path"])


# --- rules ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "rule, tool, subject, expected",
    [
        ("shell", "shell", "anything", True),
        ("shell", "shell", None, True),
        ("shell(git status*)", "shell", "git status --short", True),
        ("shell(git status*)", "shell", "git push", False),
        ("shell(git status*)", "shell", None, False),
        ("mcp__github__*", "mcp__github__create_issue", None, True),
        ("mcp__github__*", "mcp__slack__post", None, False),
        ("read_file(.env*)", "read_file", ".env.local", True),
        ("read_file(src/*)", "read_file", "src/a/b.py", True),  # * crosses slashes here
    ],
)
def test_rule_matching(rule, tool, subject, expected):
    assert Rule.parse(rule).matches(tool, subject) is expected


@pytest.mark.parametrize("bad", ["", "shell(", "two words", "shell(x) extra"])
def test_invalid_rules(bad):
    with pytest.raises(RuleError):
        Rule.parse(bad)


# --- precedence -----------------------------------------------------------------


def decide(policy, tool, **args):
    return policy.check(tool, args).decision


def test_defaults_read_only_allowed_mutating_asks():
    policy = PermissionPolicy()
    assert decide(policy, reader_tool(), path="x") is Decision.ALLOW
    assert decide(policy, shell_tool(), command="ls") is Decision.ASK


def test_deny_beats_ask_beats_allow():
    policy = PermissionPolicy.from_strings(
        allow=["shell"], ask=["shell(rm *)"], deny=["shell(rm -rf /*)"]
    )
    shell = shell_tool()
    assert decide(policy, shell, command="ls") is Decision.ALLOW
    assert decide(policy, shell, command="rm build.log") is Decision.ASK
    assert decide(policy, shell, command="rm -rf /etc") is Decision.DENY


def test_ask_rule_applies_to_read_only_tools():
    policy = PermissionPolicy.from_strings(ask=["peek(.env*)"])
    assert decide(policy, reader_tool(), path=".env") is Decision.ASK
    assert decide(policy, reader_tool(), path="README.md") is Decision.ALLOW


def test_yolo_skips_asking_but_not_denials():
    policy = PermissionPolicy.from_strings(ask=["shell(git push*)"], deny=["shell(rm *)"], yolo=True)
    shell = shell_tool()
    assert decide(policy, shell, command="make") is Decision.ALLOW
    assert decide(policy, shell, command="git push") is Decision.ALLOW
    assert decide(policy, shell, command="rm x") is Decision.DENY


def test_session_approvals_exact_and_tool_wide_but_never_over_deny():
    policy = PermissionPolicy.from_strings(deny=["shell(rm *)"])
    shell = shell_tool()
    verdict = policy.check(shell, {"command": "npm test -- *.spec"})
    policy.remember(shell, verdict, Approval.ALWAYS_EXACT)
    assert decide(policy, shell, command="npm test -- *.spec") is Decision.ALLOW
    assert decide(policy, shell, command="npm test -- other") is Decision.ASK  # wildcard was escaped

    policy.remember(shell, policy.check(shell, {"command": "ls"}), Approval.ALWAYS_TOOL)
    assert decide(policy, shell, command="anything") is Decision.ALLOW
    assert decide(policy, shell, command="rm -rf .") is Decision.DENY


def test_subject_errors_deny(tmp_path):
    tools = FileTools(tmp_path)
    registry = ToolRegistry()
    tools.register(registry)
    verdict = PermissionPolicy().check(registry.get("read_file"), {"path": "../outside"})
    assert verdict.decision is Decision.DENY and "outside the project" in verdict.reason


def test_path_subjects_are_normalised(tmp_path):
    (tmp_path / ".env").write_text("SECRET=1")
    registry = ToolRegistry()
    FileTools(tmp_path).register(registry)
    policy = PermissionPolicy.from_strings(deny=["read_file(.env)"])
    read = registry.get("read_file")
    for spelling in (".env", "./.env", str(tmp_path / ".env"), "sub/../.env"):
        assert decide(policy, read, path=spelling) is Decision.DENY, spelling


# --- agent ----------------------------------------------------------------------


def _resp(blocks, stop=StopReason.END_TURN):
    return Response(Message("assistant", blocks), stop, Usage(1, 1), "m")


def agent_with(calls, policy=None, approver=None):
    registry = ToolRegistry()
    ran = []

    @registry.tool(mutating=True, subject=lambda a: a["command"])
    async def shell(command: str) -> str:
        """Run."""
        ran.append(command)
        return f"ran {command}"

    provider = ScriptedProvider([_resp(calls, StopReason.TOOL_USE), _resp([Text("ok")])])
    agent = Agent(provider, "m", registry, permissions=policy or PermissionPolicy(), approver=approver)
    return agent, provider, ran


async def test_no_approver_refuses_calls_that_need_asking():
    agent, provider, ran = agent_with([ToolCall("1", "shell", {"command": "make"})])
    events = [e async for e in agent.stream("go")]
    assert ran == []
    assert any(isinstance(e, ToolDenied) for e in events)
    assert provider.requests[1].messages[-1].content == [ToolResult("1", NO_ONE_TO_ASK, is_error=True)]


async def test_all_approvals_happen_before_anything_runs():
    order = []

    async def approver(call, tool, verdict):
        order.append(f"ask {call.input['command']}")
        return Answer(Approval.ONCE)

    agent, _, ran = agent_with(
        [ToolCall("1", "shell", {"command": "a"}), ToolCall("2", "shell", {"command": "b"})],
        approver=approver,
    )
    async for e in agent.stream("go"):
        if isinstance(e, ToolStarted):
            order.append(f"start {e.call.input['command']}")
    assert order == ["ask a", "ask b", "start a", "start b"]
    assert sorted(ran) == ["a", "b"]


async def test_declined_with_reason_reaches_the_model_and_rules_are_not_asked_about():
    asked = []

    async def approver(call, tool, verdict):
        asked.append(call.id)
        return Answer(Approval.DENY, "use make instead")

    policy = PermissionPolicy.from_strings(allow=["shell(ls*)"], deny=["shell(rm *)"])
    agent, provider, ran = agent_with(
        [
            ToolCall("1", "shell", {"command": "ls -la"}),
            ToolCall("2", "shell", {"command": "rm -rf x"}),
            ToolCall("3", "shell", {"command": "cmake ."}),
        ],
        policy=policy,
        approver=approver,
    )
    await agent.run("go")
    assert asked == ["3"] and ran == ["ls -la"]
    results = {r.tool_call_id: r for r in provider.requests[1].messages[-1].content}
    assert not results["1"].is_error
    assert "denied by rule `shell(rm *)`" in results["2"].content
    assert "They said: use make instead" in results["3"].content


async def test_always_approval_is_remembered_across_turns():
    asked = []

    async def approver(call, tool, verdict):
        asked.append(call.id)
        return Answer(Approval.ALWAYS_EXACT)

    agent, provider, ran = agent_with([ToolCall("1", "shell", {"command": "make"})], approver=approver)
    await agent.run("go")
    provider._responses = [_resp([ToolCall("2", "shell", {"command": "make"})], StopReason.TOOL_USE), _resp([Text("ok")])]
    await agent.run("again")
    assert asked == ["1"] and ran == ["make", "make"]


async def test_malformed_calls_are_not_asked_about():
    asked = []

    async def approver(call, tool, verdict):
        asked.append(call.id)
        return Answer(Approval.ONCE)

    agent, provider, _ = agent_with([ToolCall("1", "shell", {"cmd": "x"})], approver=approver)
    await agent.run("go")
    assert asked == []
    assert "Missing required arguments" in provider.requests[1].messages[-1].content[0].content


# --- config ---------------------------------------------------------------------


@pytest.fixture
def dirs(tmp_path: Path):
    home, project = tmp_path / "home", tmp_path / "proj"
    (home / ".config" / "golem").mkdir(parents=True)
    (project / ".golem").mkdir(parents=True)
    return home, project


def test_permission_lists_merge_across_layers(dirs):
    home, project = dirs
    (home / ".config" / "golem" / "config.toml").write_text(
        '[permissions]\nallow = ["shell(git status*)"]\ndeny = ["shell(rm -rf*)"]\n'
    )
    (project / ".golem" / "config.toml").write_text('[permissions]\ndeny = ["shell(make deploy*)"]\nask = ["read_file(.env*)"]\n')
    config = load_config(project, {"HOME": str(home), "GOLEM_PERMISSIONS__DENY": '["shell(curl*)"]'})
    assert config["permissions.deny"] == ["shell(rm -rf*)", "shell(make deploy*)", "shell(curl*)"]
    assert config["permissions.allow"] == ["shell(git status*)"]
    assert "+" in config.sources["permissions.deny"]


def test_project_config_cannot_allow(dirs):
    home, project = dirs
    (project / ".golem" / "config.toml").write_text('[permissions]\nallow = ["shell"]\n')
    with pytest.raises(ConfigError, match="may only make things stricter"):
        load_config(project, {"HOME": str(home)})


def test_invalid_rule_in_config_names_the_file(dirs):
    home, project = dirs
    (home / ".config" / "golem" / "config.toml").write_text('[permissions]\ndeny = ["shell(oops"]\n')
    with pytest.raises(ConfigError, match="config.toml: permissions.deny"):
        load_config(project, {"HOME": str(home)})


# --- terminal approver -----------------------------------------------------------


class Scripted:
    def __init__(self, *lines):
        self.lines = list(lines)

    async def prompt_async(self, message):
        if not self.lines:
            raise EOFError
        item = self.lines.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


async def test_repl_approver_prompts_and_remembers():
    registry = ToolRegistry()

    @registry.tool(mutating=True, subject=lambda a: a["command"])
    async def shell(command: str) -> str:
        """Run."""
        return "done"

    provider = ScriptedProvider(
        [
            _resp([ToolCall("1", "shell", {"command": "make"})], StopReason.TOOL_USE),
            _resp([Text("first")]),
            _resp([ToolCall("2", "shell", {"command": "make"})], StopReason.TOOL_USE),
            _resp([Text("second")]),
            _resp([ToolCall("3", "shell", {"command": "rm x"})], StopReason.TOOL_USE),
            _resp([Text("third")]),
        ]
    )
    out = Console(file=io.StringIO(), width=100, color_system=None)
    approvals = Scripted("maybe", "a", "n", "not that one")
    repl = Repl(Agent(provider, "m", registry), out, Scripted("one", "two", "three", "/permissions"), approvals)
    await repl.run()

    text = out.file.getvalue()
    assert text.count("Allow?") == 2  # "make" asked once, remembered; "rm x" asked
    assert "Please answer y, a, t or n" in text
    assert "session  shell(make)" in text
    last_results = provider.requests[5].messages[-1].content
    assert "They said: not that one" in last_results[0].content


async def test_ctrl_c_at_the_approval_prompt_cancels_the_turn():
    registry = ToolRegistry()

    @registry.tool(mutating=True)
    async def shell(command: str) -> str:
        """Run."""
        return "done"

    provider = ScriptedProvider([_resp([ToolCall("1", "shell", {"command": "make"})], StopReason.TOOL_USE)])
    out = Console(file=io.StringIO(), width=100, color_system=None)
    repl = Repl(Agent(provider, "m", registry), out, Scripted("go"), Scripted(KeyboardInterrupt()))
    await repl.run()
    assert "[cancelled]" in out.file.getvalue()
    assert repl.conversation.messages[-1].content[0] == ToolResult(
        "1", "Cancelled by the user before this tool finished.", is_error=True
    )

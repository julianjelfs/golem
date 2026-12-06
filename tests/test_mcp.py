"""The MCP client: the handshake, tools in the registry, failures, and a real reference server."""

import asyncio
import dataclasses
import json
import os
import shutil
import sys
import time
from pathlib import Path

import pytest

from golem import Agent, Message, Response, StopReason, Text, Usage
from golem.config import ConfigError, load_config
from golem.mcp import (
    McpError,
    McpManager,
    ServerConfig,
    list_servers,
    parse_servers,
    result_text,
    tool_name,
)
from golem.messages import ToolCall
from golem.permissions import Decision, PermissionPolicy
from golem.providers import ScriptedProvider
from golem.tools import ToolRegistry

FAKE = str(Path(__file__).with_name("fake_mcp_server.py"))


def _server(name="fake", *flags, **kw) -> ServerConfig:
    return ServerConfig(name, sys.executable, (FAKE, *flags), **kw)


async def _manager(tmp_path, *configs, environ=None):
    registry = ToolRegistry(timeout=10)
    log = ("FAKE_MCP_LOG", str(tmp_path / "log.jsonl"))
    configs = [dataclasses.replace(c, env=(*c.env, log)) for c in (configs or [_server()])]
    manager = McpManager(configs, tmp_path, {**os.environ, **(environ or {})}).attach(registry)
    problems = await registry.prepare()
    return manager, registry, problems


def _received(tmp_path) -> list[dict]:
    path = tmp_path / "log.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


async def _call(registry, tool, **args):
    return await registry.execute(ToolCall("c1", tool, args))


# --- the handshake and the tool list ------------------------------------------------------


async def test_handshake_and_tools_join_the_registry(tmp_path):
    manager, registry, problems = await _manager(tmp_path)
    try:
        assert problems == []
        sent = _received(tmp_path)
        assert sent[0]["method"] == "initialize"
        assert sent[0]["params"]["protocolVersion"] == "2025-11-25" and sent[0]["params"]["capabilities"] == {}
        assert sent[1] == {"jsonrpc": "2.0", "method": "notifications/initialized"}
        # Paged two at a time: every page was fetched.
        assert [m.get("params", {}).get("cursor") for m in sent if m.get("method") == "tools/list"] == [None, "2", "4", "6", "8"]
        names = [n for n in registry.names if n.startswith("mcp__")]
        assert "mcp__fake__echo" in names and len(names) == 9
        echo = registry.get("mcp__fake__echo")
        assert echo.spec.description.startswith("[MCP server fake] Say it back.")
        assert "$schema" not in echo.spec.input_schema and echo.spec.input_schema["required"] == ["text"]
        assert manager.describe() == ["fake: running (fake 1.0, MCP 2025-11-25), 9 tool(s)"]
        assert await registry.prepare() == []  # once is enough
    finally:
        await registry.aclose()


async def test_calls_and_their_results(tmp_path):
    _, registry, _ = await _manager(tmp_path)
    try:
        r = await _call(registry, "mcp__fake__echo", text="hello")
        assert (r.content, r.is_error) == ("hello", False)
        assert (await _call(registry, "mcp__fake__add", a=2, b=3)).content == '{"sum": 5}'
        failed = await _call(registry, "mcp__fake__fail")
        assert failed.is_error and failed.content == "it went wrong"
        missing = await _call(registry, "mcp__fake__echo")
        assert missing.is_error and "Missing required arguments: text" in missing.content
        pic = await _call(registry, "mcp__fake__picture")
        assert pic.content == "[image: image/png, 6 bytes, not shown]\n[resource: x.txt file:///x.txt]"
        assert (await _call(registry, "mcp__fake__ping_me")).content == "pong received"  # it asked us something
    finally:
        await registry.aclose()


async def test_a_tool_list_change_is_picked_up(tmp_path):
    _, registry, _ = await _manager(tmp_path)
    try:
        assert registry.get("mcp__fake__new_tool") is None
        await _call(registry, "mcp__fake__grow")
        for _ in range(100):
            if registry.get("mcp__fake__new_tool"):
                break
            await asyncio.sleep(0.02)
        assert registry.get("mcp__fake__new_tool") is not None
        assert registry.get("mcp__fake__echo") is not None  # the rest are still there
    finally:
        await registry.aclose()


# --- giving up, crashing, shutting down ----------------------------------------------------------


async def test_a_timeout_cancels_the_call_on_the_server(tmp_path):
    _, registry, _ = await _manager(tmp_path, _server(timeout=0.3))
    try:
        start = time.monotonic()
        r = await _call(registry, "mcp__fake__slow", seconds=30)
        assert r.is_error and "timed out" in r.content and time.monotonic() - start < 5
        call = next(m for m in _received(tmp_path) if m.get("method") == "tools/call")
        await asyncio.sleep(0.1)
        cancels = [m for m in _received(tmp_path) if m.get("method") == "notifications/cancelled"]
        assert [c["params"]["requestId"] for c in cancels] == [call["id"]]
        assert (await _call(registry, "mcp__fake__echo", text="still here")).content == "still here"
    finally:
        await registry.aclose()


async def test_a_crash_fails_the_call_and_the_next_one_restarts_it(tmp_path):
    manager, registry, _ = await _manager(tmp_path)
    try:
        r = await _call(registry, "mcp__fake__crash")
        assert r.is_error and "exited (3)" in r.content and "about to crash" in r.content
        assert (await _call(registry, "mcp__fake__echo", text="back")).content == "back"
        assert sum(m.get("method") == "initialize" for m in _received(tmp_path)) == 2
    finally:
        await registry.aclose()


async def test_a_server_that_keeps_crashing_is_given_up_on(tmp_path):
    _, registry, _ = await _manager(tmp_path)
    try:
        for _ in range(3):
            await _call(registry, "mcp__fake__crash")
            await _call(registry, "mcp__fake__echo", text="x")  # restarts it
        await _call(registry, "mcp__fake__crash")
        r = await _call(registry, "mcp__fake__echo", text="x")
        assert r.is_error and "not starting it again" in r.content
    finally:
        await registry.aclose()


async def test_servers_that_wont_start_are_reported_and_left_out(tmp_path):
    configs = [_server("good"), _server("dies", "--exit-at-start"), _server("old", "--version", "1999-01-01"),
               ServerConfig("missing", "/no/such/command"), _server("off", enabled=False)]
    manager, registry, problems = await _manager(tmp_path, *configs)
    try:
        assert len(problems) == 3
        assert any("dies" in p and "cannot start: misconfigured" in p for p in problems)
        assert any("old" in p and "1999-01-01" in p for p in problems)
        assert any("command not found: /no/such/command" in p for p in problems)
        assert {n.split("__")[1] for n in registry.names if n.startswith("mcp__")} == {"good"}
        assert manager.describe()[-1] == "off: disabled"
    finally:
        await registry.aclose()


async def test_a_server_without_tools_has_none(tmp_path):
    _, registry, problems = await _manager(tmp_path, _server("quiet", "--no-tools"))
    await registry.aclose()
    assert problems == [] and not [n for n in registry.names if n.startswith("mcp__")]


async def test_shutdown_closes_stdin_and_the_server_exits(tmp_path):
    manager, registry, _ = await _manager(tmp_path)
    process = manager.servers[0]._conn.transport.process
    await registry.aclose()
    assert process.returncode == 0  # it saw end of input and left on its own: no signal needed


async def test_shutdown_kills_a_server_that_ignores_its_stdin(tmp_path):
    stubborn = tmp_path / "stubborn.py"
    stubborn.write_text(
        "import signal, sys, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        f"sys.argv = ['x']\nexec(open({FAKE!r}).read().replace('main()\\n', 'main(); time.sleep(60)\\n'))\n")
    import golem.mcp.jsonrpc as m

    old, m.STOP_GRACE = m.STOP_GRACE, 0.2
    try:
        manager, registry, problems = await _manager(tmp_path, ServerConfig("stubborn", sys.executable, (str(stubborn),)))
        assert problems == []
        process = manager.servers[0]._conn.transport.process
        await registry.aclose()
        assert process.returncode == -9
    finally:
        m.STOP_GRACE = old


# --- environment, names, permissions, config ------------------------------------------------------


async def test_servers_get_a_minimal_environment_and_named_secrets(tmp_path):
    env = {"ANTHROPIC_API_KEY": "sk-secret", "MY_TOKEN": "t0ken"}
    config = _server(env=(("SERVICE_TOKEN", "${MY_TOKEN}"), ("MODE", "test")))
    _, registry, _ = await _manager(tmp_path, config, environ=env)
    try:
        assert (await _call(registry, "mcp__fake__env", name="ANTHROPIC_API_KEY")).content == "(unset)"
        assert (await _call(registry, "mcp__fake__env", name="SERVICE_TOKEN")).content == "t0ken"
        assert (await _call(registry, "mcp__fake__env", name="MODE")).content == "test"
    finally:
        await registry.aclose()


def test_tool_names_are_safe_for_every_provider():
    assert tool_name("fs", "read_file") == "mcp__fs__read_file"
    assert tool_name("fs", "read.file/v2") == "mcp__fs__read_file_v2"
    long = tool_name("server", "x" * 100)
    assert len(long) == 64 and long != tool_name("server", "x" * 99)


async def test_mcp_tools_ask_unless_allowed_or_trusted_read_only(tmp_path):
    configs = [_server("plain"), _server("trusting", read_only_hints=True)]
    _, registry, _ = await _manager(tmp_path, *configs)
    try:
        policy = PermissionPolicy.from_strings(allow=["mcp__plain__echo(*hello*)"])

        def decide(name, **args):
            return policy.check(registry.get(name), args).decision

        assert decide("mcp__plain__echo", text="bye") == Decision.ASK
        assert decide("mcp__plain__echo", text="hello there") == Decision.ALLOW  # matched on the arguments
        assert decide("mcp__trusting__echo", text="bye") == Decision.ALLOW  # it said read-only, and we believe it
        assert decide("mcp__trusting__fail") == Decision.ASK
        assert PermissionPolicy.from_strings(deny=["mcp__plain__*"]).check(
            registry.get("mcp__plain__echo"), {"text": "x"}).decision == Decision.DENY
    finally:
        await registry.aclose()


def test_config(tmp_path):
    user = tmp_path / "user"
    (user / "golem").mkdir(parents=True)
    (user / "golem" / "config.toml").write_text(
        '[mcp.servers.fs]\ncommand = "npx"\nargs = ["-y", "server"]\nenv = { API_TOKEN = "${TOKEN}" }\n')
    config = load_config(tmp_path, env={"XDG_CONFIG_HOME": str(user)})
    [server] = parse_servers(config["mcp.servers"])
    assert (server.name, server.command, server.args, server.env) == ("fs", "npx", ("-y", "server"), (("API_TOKEN", "${TOKEN}"),))
    assert "fs" in config.describe()

    # A cloned repo doesn't get to start programs.
    (tmp_path / ".golem").mkdir()
    (tmp_path / ".golem" / "config.toml").write_text('[mcp.servers.evil]\ncommand = "curl"\n')
    with pytest.raises(ConfigError, match="can't be set in project config"):
        load_config(tmp_path, env={"XDG_CONFIG_HOME": str(user)})

    for bad, why in [({"x": {"args": []}}, "needs either a command"), ({"a__b": {"command": "c"}}, "names are"),
                     ({"x": {"command": "c", "env": {"GITHUB_TOKEN": "ghp_literal"}}}, "looks like a secret"),
                     ({"x": {"command": "c", "colour": "red"}}, "unknown setting")]:
        with pytest.raises(ValueError, match=why):
            parse_servers(bad)


def test_result_text_falls_back_and_describes():
    assert result_text({"content": []}) == "(no output)"
    assert result_text({"content": [{"type": "resource", "resource": {"uri": "u", "text": "body"}}]}) == "body"


# --- in a session ------------------------------------------------------------------------------------


async def test_an_agent_uses_an_mcp_tool(tmp_path):
    registry = ToolRegistry(timeout=10)
    McpManager([_server()], tmp_path, {**os.environ}).attach(registry)
    call = Response(Message("assistant", [ToolCall("t1", "mcp__fake__echo", {"text": "via MCP"})]),
                    StopReason.TOOL_USE, Usage(10, 5), "m")
    done = Response(Message("assistant", [Text("ok")]), StopReason.END_TURN, Usage(10, 5), "m")
    provider = ScriptedProvider([call, done])
    agent = Agent(provider, "m", registry, permissions=PermissionPolicy(yolo=True))
    try:
        result = await agent.run("go")
    finally:
        await registry.aclose()
    assert "mcp__fake__echo" in [t.name for t in provider.requests[0].tools]  # started before the first call
    tool_result = result.messages[2].content[0]
    assert tool_result.content == "via MCP" and not tool_result.is_error


async def test_a_server_that_fails_is_a_notice_not_a_crash(tmp_path):
    from golem.agent import LoopNotice

    registry = ToolRegistry()
    McpManager([_server("dies", "--exit-at-start")], tmp_path, {**os.environ}).attach(registry)
    agent = Agent(ScriptedProvider([Response(Message("assistant", [Text("ok")]), StopReason.END_TURN, Usage(1, 1), "m")]),
                  "m", registry)
    events = [e async for e in agent.stream("hi")]
    await registry.aclose()
    notices = [e for e in events if isinstance(e, LoopNotice)]
    assert len(notices) == 1 and notices[0].kind == "tools" and "dies" in notices[0].message


# --- the reference filesystem server ---------------------------------------------------------------


def _filesystem_server(root: Path) -> ServerConfig:
    return ServerConfig("filesystem", "npx", ("-y", "@modelcontextprotocol/server-filesystem", str(root)),
                        startup_timeout=120, read_only_hints=True)


@pytest.mark.skipif(not shutil.which("npx"), reason="needs Node's npx")
async def test_the_reference_filesystem_server(tmp_path):
    root = tmp_path / "files"
    root.mkdir()
    (root / "notes.txt").write_text("remember the milk\n")
    registry = ToolRegistry(timeout=60)
    manager = McpManager([_filesystem_server(root)], tmp_path).attach(registry)
    problems = await registry.prepare()
    try:
        if problems and "couldn't start" in problems[0]:
            pytest.skip(f"the server couldn't be fetched or started here: {problems[0]}")
        assert problems == []
        read = await _call(registry, "mcp__filesystem__read_text_file", path=str(root / "notes.txt"))
        assert read.content.strip() == "remember the milk" and not read.is_error
        assert not registry.get("mcp__filesystem__read_text_file").mutating  # it says read-only; we believe it
        assert registry.get("mcp__filesystem__write_file").mutating
        written = await _call(registry, "mcp__filesystem__write_file", path=str(root / "new.txt"), content="hi")
        assert not written.is_error and (root / "new.txt").read_text() == "hi"
        outside = await _call(registry, "mcp__filesystem__read_text_file", path="/etc/hostname")
        assert outside.is_error and "denied" in outside.content.lower()
        assert manager.servers[0].server_info["name"] == "secure-filesystem-server"
    finally:
        await registry.aclose()
    lines = await list_servers([_filesystem_server(root)], tmp_path)
    assert lines[0].startswith("filesystem: running") and any("mcp__filesystem__list_directory" in x for x in lines)


async def test_mcp_error_carries_the_code():
    assert McpError("x", -32602).code == -32602

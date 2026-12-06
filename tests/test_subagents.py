"""Subagents: the task tool, progress from running tools, and keeping the main context lean."""

import asyncio
import io
import json

import httpx
import pytest
from rich.console import Console
from test_router import config_with, home  # noqa: F401 - the fixture
from test_streaming import chunked, sse

from golem import (
    Agent,
    Message,
    Response,
    StopReason,
    Text,
    ToolCall,
    ToolRegistry,
    Usage,
)
from golem import app as golem_app
from golem.agent import ToolFinished, ToolProgress, ToolStarted
from golem.budget import BudgetGuard, Limits
from golem.builtin_tools import register_builtins
from golem.conversation import Conversation
from golem.permissions import PermissionPolicy
from golem.pricing import Meter, PriceTable
from golem.providers import AnthropicProvider, ScriptedProvider
from golem.subagents import SharedBudget, Subagents, read_only_tools
from golem.tools import report_progress
from golem.ui.render import TurnRenderer


def resp(blocks, stop=StopReason.END_TURN):
    return Response(Message("assistant", blocks), stop, Usage(10, 5), "m")


def task_call(i, description="look around", prompt="find things"):
    return ToolCall(f"t{i}", "task", {"description": description, "prompt": prompt})


# --- progress from a running tool -------------------------------------------------------------------


async def test_tools_report_progress_while_they_run():
    tools = ToolRegistry()

    @tools.tool
    async def slow(n: int) -> str:
        """Slow."""
        for i in range(n):
            report_progress(f"step {i}")
            await asyncio.sleep(0)
        return "done"

    provider = ScriptedProvider([resp([ToolCall("a", "slow", {"n": 2}), ToolCall("b", "slow", {"n": 1})],
                                      StopReason.TOOL_USE), resp([Text("ok")])])
    events = [e async for e in Agent(provider, "m", tools).stream("go")]
    progress = [(e.call.id, e.text) for e in events if isinstance(e, ToolProgress)]
    assert progress == [("a", "step 0"), ("b", "step 0"), ("a", "step 1")]
    kinds = [(type(e).__name__, getattr(e, "call", None) and e.call.id) for e in events
             if isinstance(e, (ToolStarted, ToolProgress, ToolFinished))]
    # Each call's progress comes after it started and before it finished.
    for call in ("a", "b"):
        mine = [k for k, c in kinds if c == call]
        assert mine[0] == "ToolStarted" and mine[-1] == "ToolFinished"
    report_progress("outside a run: nowhere to go, no harm done")


# --- what a subagent gets ------------------------------------------------------------------------------


def test_subagents_only_get_tools_that_read(tmp_path):
    parent = ToolRegistry()
    register_builtins(parent, tmp_path)

    @parent.tool
    def recall() -> str:
        """Read-only extra, e.g. memory or an MCP tool."""
        return ""

    @parent.tool(mutating=True)
    def deploy() -> str:
        """Changes things."""
        return ""

    Subagents(lambda tools: None, lambda: None).register(parent)  # type: ignore[arg-type]
    own = ToolRegistry()
    register_builtins(own, tmp_path)
    tools = read_only_tools(parent, own)
    assert tools.names == ["glob", "grep", "list_dir", "read_file", "recall"]
    assert tools.get("read_file") is own.get("read_file")  # its own file tools, with their own state


def subagents(responses_per_agent, **kwargs):
    """Subagents whose agents each play the next script; records the agents made."""
    made = []
    scripts = list(responses_per_agent)

    def make_agent(tools):
        agent = Agent(ScriptedProvider(scripts.pop(0)), "small", tools, **kwargs)
        made.append(agent)
        return agent

    def make_tools():
        tools = ToolRegistry()

        @tools.tool(subject=lambda args: args["path"])
        def read_file(path: str) -> str:
            """Read."""
            return f"contents of {path}"

        return tools

    return Subagents(make_agent, make_tools), made


async def test_task_runs_a_fresh_agent_and_returns_its_report():
    subs, made = subagents([[
        resp([Text("Let me look."), ToolCall("r", "read_file", {"path": "a.py"})], StopReason.TOOL_USE),
        resp([Text("Found it: a.py:3 calls X.")]),
    ]])
    report = await subs.task("find X", "Where is X called?")
    assert report == "Found it: a.py:3 calls X."
    (agent,) = made
    first = agent.provider.requests[0]
    assert [m.text for m in first.messages] == ["Where is X called?"]  # nothing of the main conversation


async def test_a_subagent_that_stops_early_says_so():
    loop = [resp([Text("Still looking."), ToolCall(f"r{i}", "read_file", {"path": f"{i}.py"})], StopReason.TOOL_USE)
            for i in range(3)]
    subs, _ = subagents([loop], max_turns=3)
    report = await subs.task("x", "y")
    assert report.startswith("Still looking.")
    assert "stopped before finishing (max_turns) after 3 model calls and 3 tool calls" in report


async def test_deny_rules_apply_to_subagents():
    policy = PermissionPolicy.from_strings(deny=["read_file(secrets.env)"])
    subs, made = subagents([[
        resp([ToolCall("r", "read_file", {"path": "secrets.env"})], StopReason.TOOL_USE),
        resp([Text("Couldn't read it.")]),
    ]], permissions=policy)
    await subs.task("x", "y")
    result = made[0].provider.requests[1].messages[-1].content[0]
    assert result.is_error and "denied" in result.content


async def test_task_calls_in_one_response_run_at_once_and_report_progress():
    both_started = asyncio.Barrier(2)

    class Waits(ScriptedProvider):
        async def stream(self, request):
            if len(self.requests) == 0:
                await asyncio.wait_for(both_started.wait(), 2)  # deadlocks unless they run together
            async for event in super().stream(request):
                yield event

    def make_agent(tools):
        return Agent(Waits([resp([ToolCall("r", "read_file", {"path": "a"})], StopReason.TOOL_USE),
                            resp([Text("report")])]), "small", tools)

    def make_tools():
        tools = ToolRegistry()

        @tools.tool
        def read_file(path: str) -> str:
            """Read."""
            return "x"

        return tools

    main_tools = ToolRegistry()
    Subagents(make_agent, make_tools).register(main_tools)
    main = Agent(ScriptedProvider([resp([task_call(1, "first"), task_call(2, "second")], StopReason.TOOL_USE),
                                   resp([Text("All done.")])]), "big", main_tools)
    events = [e async for e in main.stream("explore")]
    finished = [e.result.content for e in events if isinstance(e, ToolFinished)]
    assert finished == ["report", "report"]
    progress = [(e.call.input["description"], e.text) for e in events if isinstance(e, ToolProgress)]
    assert ("first", "starting") in progress and ("second", "1 tool call · read_file(a)") in progress


async def test_at_most_max_parallel_at_once():
    running, most = 0, 0

    class Counts(ScriptedProvider):
        async def stream(self, request):
            nonlocal running, most
            running += 1
            most = max(most, running)
            await asyncio.sleep(0.01)
            running -= 1
            async for event in super().stream(request):
                yield event

    subs = Subagents(lambda tools: Agent(Counts([resp([Text("r")])]), "small", tools), ToolRegistry, max_parallel=2)
    main_tools = ToolRegistry()
    subs.register(main_tools)
    main = Agent(ScriptedProvider([resp([task_call(i) for i in range(5)], StopReason.TOOL_USE), resp([Text("ok")])]),
                 "big", main_tools)
    events = [e async for e in main.stream("go")]
    assert most == 2
    assert any(isinstance(e, ToolProgress) and e.text == "waiting for a free slot" for e in events)


# --- budget --------------------------------------------------------------------------------------------


def test_a_subagent_shares_the_run_budget_without_restarting_it_or_using_its_warning():
    from golem.pricing import Price, Rates

    meter = Meter(PriceTable({"anthropic": {"m": Price(Rates(input=1_000_000.0, output=0.0))}}))  # $1 a token
    parent = BudgetGuard(meter, run=Limits(dollars=10.0))
    parent.start_run()
    meter.record("anthropic", "m", Usage(9, 0))
    shared = SharedBudget(parent)
    shared.start_run()  # no effect
    assert [e.level for e in shared.check()] == ["warn"]
    assert [e.level for e in parent.check()] == ["warn"]  # the main agent still gets told
    meter.record("anthropic", "m", Usage(1, 0))
    assert [e.level for e in shared.check()] == ["stop"]
    assert shared.task_budget_tokens() is None


# --- the renderer -----------------------------------------------------------------------------------


def test_progress_shows_in_the_live_region_only_and_goes_when_done():
    out = Console(file=io.StringIO(), width=100, force_terminal=True, color_system=None)
    r = TurnRenderer(out, markdown=True)
    call = task_call(1, "find callers")
    r.handle(ToolStarted(call))
    for i in range(1, 30):
        r.handle(ToolProgress(call, f"{i} tool calls · grep(X)"))
    live = Console(file=io.StringIO(), width=100, color_system=None)
    live.print(r._renderable())
    assert "task · find callers: 29 tool calls · grep(X)" in live.file.getvalue()
    assert "28 tool calls" not in out.file.getvalue()  # never printed for good
    r.handle(ToolFinished(call, __import__("golem").ToolResult("t1", "report")))
    assert r.progress == {}
    r.close()


# --- done when: the main context grows by a summary, not by the files ---------------------------------


def answer(model, blocks, stop):
    """An Anthropic stream with these content blocks."""
    events = [("message_start", {"type": "message_start", "message": {
        "id": "msg", "type": "message", "role": "assistant", "model": model, "content": [], "stop_reason": None,
        "usage": {"input_tokens": 100, "output_tokens": 1}}})]
    for i, block in enumerate(blocks):
        if block["type"] == "text":
            events += [("content_block_start", {"type": "content_block_start", "index": i,
                                                "content_block": {"type": "text", "text": ""}}),
                       ("content_block_delta", {"type": "content_block_delta", "index": i,
                                                "delta": {"type": "text_delta", "text": block["text"]}})]
        else:
            events += [("content_block_start", {"type": "content_block_start", "index": i, "content_block": {
                           "type": "tool_use", "id": block["id"], "name": block["name"], "input": {}}}),
                       ("content_block_delta", {"type": "content_block_delta", "index": i, "delta": {
                           "type": "input_json_delta", "partial_json": json.dumps(block["input"])}})]
        events.append(("content_block_stop", {"type": "content_block_stop", "index": i}))
    events += [("message_delta", {"type": "message_delta", "delta": {"stop_reason": stop}, "usage": {"output_tokens": 50}}),
               ("message_stop", {"type": "message_stop"})]
    return sse(events)


def fake_api(body: dict) -> bytes:
    """A main agent that sends two subagents off, and subagents that each read five big files."""
    model, messages = body["model"], body["messages"]
    system = body["system"] if isinstance(body["system"], str) else " ".join(b["text"] for b in body["system"])
    results = [b for m in messages if m["role"] == "user" and isinstance(m["content"], list)
               for b in m["content"] if b.get("type") == "tool_result"]
    if "You are a subagent" in system:
        prompt = messages[0]["content"][0]["text"] if isinstance(messages[0]["content"], list) else messages[0]["content"]
        part = "a" if "half a" in prompt else "b"
        if len(results) < 5:
            n = len(results)
            return answer(model, [{"type": "tool_use", "id": f"r{part}{n}", "name": "read_file",
                                   "input": {"path": f"{part}{n}.py"}}], "tool_use")
        return answer(model, [{"type": "text", "text": f"Half {part}: X is called in {part}0.py to {part}4.py, "
                                                       "always with a timeout."}], "end_turn")
    if not results:
        return answer(model, [
            {"type": "tool_use", "id": "t1", "name": "task", "input": {"description": "half a", "prompt": "Find X in half a."}},
            {"type": "tool_use", "id": "t2", "name": "task", "input": {"description": "half b", "prompt": "Find X in half b."}},
        ], "tool_use")
    return answer(model, [{"type": "text", "text": "X is always called with a timeout."}], "end_turn")


async def test_done_when_exploring_in_subagents_keeps_the_main_context_lean(home, monkeypatch, tmp_path):  # noqa: F811
    for part in "ab":
        for n in range(5):
            (tmp_path / f"{part}{n}.py").write_text("".join(f"call_x({i}, timeout=5)  # line {i}\n" for i in range(200)))
    bodies = []

    def build(api_key, **kwargs):
        def handler(request):
            body = json.loads(request.content)
            bodies.append(body)
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=chunked(fake_api(body)))
        kwargs["client"] = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        return AnthropicProvider(api_key=api_key, **kwargs)

    monkeypatch.setattr(golem_app, "AnthropicProvider", build)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    meter = Meter(PriceTable.load())
    agent = golem_app.build_agent(config_with(home), tmp_path, meter=meter)

    conversation = Conversation([Message.user("Find every place X is used and summarise the patterns")])
    events = [e async for e in agent.stream(conversation)]
    assert conversation.messages[-1].text == "X is always called with a timeout."

    main_calls = [b for b in bodies if b["model"] == "claude-opus-5-5"]
    sub_calls = [b for b in bodies if b["model"] == "claude-haiku-5-5"]
    assert len(main_calls) == 2 and len(sub_calls) == 12  # two subagents: five reads and a report each
    # The files went into the subagents' context...
    assert "call_x(199, timeout=5)" in json.dumps(sub_calls[-1]["messages"])
    # ...and the main context grew by two short reports.
    main_context = json.dumps(main_calls[-1]["messages"])
    assert "call_x(" not in main_context and "Half a: X is called" in main_context
    assert len(main_context) < 2_000 < sum(len(json.dumps(b["messages"])) for b in sub_calls) // 10
    # Subagents ran together, and their costs are the session's.
    assert {e.call.input["description"] for e in events if isinstance(e, ToolProgress)} == {"half a", "half b"}
    assert {model for _, model in meter.lines} == {"claude-opus-5-5", "claude-haiku-5-5"}
    assert meter.lines[("anthropic", "claude-haiku-5-5")].calls == 12
    # A subagent can't edit, run commands or start subagents of its own.
    sub_tools = {t["name"] for t in sub_calls[0]["tools"]}
    assert sub_tools == {"glob", "grep", "list_dir", "read_file"}
    assert "task" in {t["name"] for t in main_calls[0]["tools"]}


@pytest.mark.parametrize("enabled", [True, False])
def test_subagents_can_be_turned_off(home, monkeypatch, tmp_path, enabled):  # noqa: F811
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    config = config_with(home, "" if enabled else "[subagents]\nenabled = false\n")
    assert ("task" in golem_app.build_agent(config, tmp_path).tools.names) is enabled

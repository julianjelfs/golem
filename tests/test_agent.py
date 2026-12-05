from golem import Agent, Message, Response, StopReason, Text, ToolCall, ToolRegistry, ToolResult, Usage
from golem.providers import ScriptedProvider


def _resp(blocks, stop, usage=Usage(10, 5)):
    return Response(Message("assistant", blocks), stop, usage, "test-model")


async def test_runs_tools_until_model_stops():
    tools = ToolRegistry()

    @tools.tool
    def add(a: int, b: int) -> str:
        """Add two numbers."""
        return str(a + b)

    provider = ScriptedProvider(
        [
            _resp([ToolCall("c1", "add", {"a": 2, "b": 3}), ToolCall("c2", "add", {"a": 1, "b": 1})], StopReason.TOOL_USE),
            _resp([Text("5 and 2")], StopReason.END_TURN),
        ]
    )
    result = await Agent(provider, "m", tools).run("sum things")

    assert result.text == "5 and 2"
    assert result.turns == 2
    assert result.stop_reason is StopReason.END_TURN
    assert result.usage == Usage(20, 10)
    # Both results came back together in one user message, in call order.
    tool_msg = result.messages[2]
    assert tool_msg.role == "user"
    assert tool_msg.content == [ToolResult("c1", "5"), ToolResult("c2", "2")]
    # The second request carried the whole history.
    assert len(provider.requests[1].messages) == 3


async def test_tool_errors_go_back_to_the_model():
    tools = ToolRegistry()

    @tools.tool
    def boom() -> str:
        """Fails."""
        raise RuntimeError("nope")

    provider = ScriptedProvider(
        [
            _resp([ToolCall("c1", "boom", {}), ToolCall("c2", "missing", {})], StopReason.TOOL_USE),
            _resp([Text("sorry")], StopReason.END_TURN),
        ]
    )
    result = await Agent(provider, "m", tools).run("go")
    r1, r2 = result.messages[2].content
    assert r1.is_error and "RuntimeError: nope" in r1.content
    assert r2.is_error and "No such tool" in r2.content


async def test_max_turns_stops_a_runaway_loop():
    tools = ToolRegistry()

    @tools.tool
    def again() -> str:
        """Loop forever."""
        return "again"

    loop = [_resp([ToolCall(f"c{i}", "again", {})], StopReason.TOOL_USE) for i in range(3)]
    result = await Agent(ScriptedProvider(loop), "m", tools, max_turns=3).run("go")
    assert result.stop_reason == "max_turns"
    assert result.turns == 3


async def test_does_not_run_tools_when_truncated():
    ran = []
    tools = ToolRegistry()

    @tools.tool
    def act(x: str) -> str:
        """Side effect."""
        ran.append(x)
        return "ok"

    provider = ScriptedProvider([_resp([ToolCall("c1", "act", {"x": "half"})], StopReason.MAX_TOKENS)])
    result = await Agent(provider, "m", tools).run("go")
    assert result.stop_reason is StopReason.MAX_TOKENS
    assert ran == []

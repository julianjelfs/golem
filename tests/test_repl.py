import asyncio
import io

from rich.console import Console

from golem import Agent, Message, Response, StopReason, Text, ToolCall, ToolRegistry, ToolResult, Usage
from golem.conversation import CANCELLED_TOOL, INTERRUPTED_NOTE, Conversation
from golem.messages import TextDelta
from golem.providers import ScriptedProvider
from golem.ui.render import TurnRenderer, split_markdown
from golem.ui.repl import Repl


def _resp(blocks, stop=StopReason.END_TURN):
    return Response(Message("assistant", blocks), stop, Usage(10, 5), "m")


def console(terminal=False):
    return Console(file=io.StringIO(), force_terminal=terminal, width=80, height=30, color_system=None)


# --- Conversation --------------------------------------------------------------


def test_add_user_text_merges_into_trailing_user_message():
    c = Conversation()
    c.add_user_text("one")
    c.add_user_text("two")
    assert len(c.messages) == 1 and c.messages[0].content == [Text("one"), Text("two")]


def test_repair_adds_cancelled_results_for_dangling_tool_calls():
    c = Conversation([Message.user("go"), Message("assistant", [ToolCall("a", "t", {}), ToolCall("b", "t", {})])])
    c.repair()
    assert c.messages[-1].content == [
        ToolResult("a", CANCELLED_TOOL, is_error=True),
        ToolResult("b", CANCELLED_TOOL, is_error=True),
        Text(INTERRUPTED_NOTE),
    ]


def test_repair_notes_an_unanswered_user_message():
    c = Conversation([Message.user("go")])
    c.repair()
    assert c.messages[-1].content == [Text("go"), Text(INTERRUPTED_NOTE)]
    c2 = Conversation([Message.user("go")])
    c2.repair(note=None)
    assert c2.messages == [Message.user("go")]


async def test_cancelled_tools_keep_completed_results():
    tools = ToolRegistry()

    @tools.tool
    def quick() -> str:
        """Quick."""
        return "done"

    @tools.tool
    async def slow() -> str:
        """Slow."""
        await asyncio.sleep(10)
        return ""

    provider = ScriptedProvider([_resp([ToolCall("q", "quick", {}), ToolCall("s", "slow", {})], StopReason.TOOL_USE)])
    conversation = Conversation([Message.user("go")])

    async def drive():
        async for event in Agent(provider, "m", tools).stream(conversation):
            pass

    task = asyncio.create_task(drive())
    await asyncio.sleep(0.05)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    assert conversation.messages[-1].content == [ToolResult("q", "done"), ToolResult("s", CANCELLED_TOOL, is_error=True)]


# --- Markdown splitting --------------------------------------------------------


def test_split_keeps_unfinished_paragraph():
    assert split_markdown("Para one.\n\nPara tw") == ("Para one.", "Para tw")
    assert split_markdown("no blank line yet\nstill going") == ("", "no blank line yet\nstill going")


def test_split_never_breaks_inside_a_code_fence():
    text = "Intro.\n\n```python\nx = 1\n\ny = 2\n"
    assert split_markdown(text) == ("Intro.", "```python\nx = 1\n\ny = 2\n")
    closed = text + "```\n\nAfter"
    assert split_markdown(closed) == ("Intro.\n\n```python\nx = 1\n\ny = 2\n```", "After")


def test_split_breaks_long_code_blocks_by_reopening_the_fence():
    body = "\n".join(f"line {i}" for i in range(20))
    done, rest = split_markdown("```py\n" + body + "\nlast partial", max_lines=10)
    assert done.startswith("```py\nline 0") and done.endswith("line 19\n```")
    assert rest == "```py\nlast partial"


def test_split_ignores_fence_markers_that_do_not_close():
    text = "````\n```\nstill code\n\nmore\n"  # a 3-backtick line can't close a 4-backtick fence
    assert split_markdown(text)[0] == ""


# --- Renderer ------------------------------------------------------------------


def test_plain_renderer_streams_raw_text_and_summarises_tools():
    out = console()
    with TurnRenderer(out) as r:
        r.handle(TextDelta(0, "Hello **there**"))
        r.handle(TextDelta(0, ", friend"))
        from golem.agent import ToolFinished, ToolStarted

        call = ToolCall("1", "read_file", {"path": "a.txt"})
        r.handle(ToolStarted(call))
        r.handle(ToolFinished(call, ToolResult("1", "first line\nsecond\nthird")))
    text = out.file.getvalue()
    assert "Hello **there**, friend\n" in text  # raw markdown when not a terminal
    assert '● read_file(path="a.txt")' in text
    assert "⎿  first line  (+2 lines)" in text


def test_markdown_renderer_prints_finished_blocks():
    out = console(terminal=True)
    with TurnRenderer(out) as r:
        r.handle(TextDelta(0, "# Title\n\nSome **bold** text.\n\nTail"))
    text = out.file.getvalue()
    assert "Title" in text and "bold" in text and "**" not in text and "Tail" in text


# --- REPL ----------------------------------------------------------------------


class ScriptedPrompter:
    def __init__(self, *lines):
        self.lines = list(lines)

    async def prompt_async(self, message):
        if not self.lines:
            raise EOFError
        item = self.lines.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


async def test_multi_turn_conversation_and_commands():
    provider = ScriptedProvider([_resp([Text("first answer")]), _resp([Text("second answer")])])
    agent = Agent(provider, "model-a")
    out = console()
    repl = Repl(
        agent, out,
        ScriptedPrompter("hello", KeyboardInterrupt(), "   ", "/model model-b", "again", "/usage", "/bogus"),
    )
    await repl.run()

    text = out.file.getvalue()
    assert "first answer" in text and "second answer" in text
    assert agent.model == "model-b"
    # The second request carried the whole first exchange.
    assert [m.role for m in provider.requests[1].messages] == ["user", "assistant", "user"]
    assert "20 in · 10 out" in text
    assert "Unknown command /bogus" in text


async def test_clear_starts_afresh():
    provider = ScriptedProvider([_resp([Text("a")]), _resp([Text("b")])])
    repl = Repl(Agent(provider, "m"), console(), ScriptedPrompter("one", "/clear", "two"))
    await repl.run()
    assert len(provider.requests[1].messages) == 1


class HangingProvider:
    """Streams some text, then hangs until cancelled."""

    name = "hanging"

    def __init__(self):
        self.requests = []

    async def stream(self, request):
        self.requests.append(request)
        if len(self.requests) == 1:
            yield TextDelta(0, "Let me think about")
            await asyncio.sleep(3600)
        from golem.providers.base import events_from_response

        async for e in events_from_response(_resp([Text("fine")])):
            yield e


async def test_cancelling_a_turn_keeps_the_session_and_history_valid():
    provider = HangingProvider()
    out = console()
    repl = Repl(Agent(provider, "m"), out, ScriptedPrompter())

    turn = asyncio.create_task(repl.turn("think hard"))
    while repl.current_task is None:
        await asyncio.sleep(0)
    await asyncio.sleep(0.01)
    repl.current_task.cancel()  # what Ctrl-C does
    await turn  # the REPL survives

    assert "[cancelled]" in out.file.getvalue()
    await repl.turn("try again")
    second = provider.requests[1].messages
    # One user message: the original, the interruption note, then the new text.
    assert len(second) == 1
    assert second[0].content == [Text("think hard"), Text(INTERRUPTED_NOTE), Text("try again")]

"""The loop's guards: repeated tool calls, and every way a model can stop."""

import io

from rich.console import Console
from test_streaming import drain, provider_for, sse

from golem import (
    Agent,
    Message,
    Response,
    StopReason,
    Text,
    ToolCall,
    ToolRegistry,
    ToolResult,
    Usage,
)
from golem.agent import LoopNotice
from golem.budget import BudgetGuard, Limits
from golem.conversation import Conversation
from golem.messages import Fallback, MessageStop, Opaque, Refusal, Request
from golem.pricing import Meter, MeteredProvider, PriceTable
from golem.providers import AnthropicProvider, ScriptedProvider
from golem.providers import anthropic as anth
from golem.providers import openai as oai
from golem.turns import CONTINUE
from golem.ui.repl import Repl


def _resp(blocks, stop, **kw):
    return Response(Message("assistant", blocks), stop, Usage(10, 5), "m", **kw)


def _tools(results=None):
    """`check` returns the same thing every time, unless given a list of results to work through."""
    tools = ToolRegistry()
    pending = list(results or [])

    @tools.tool
    def check(path: str) -> str:
        """Check something."""
        return pending.pop(0) if pending else "error: still broken"

    return tools


def _call(i, path="x"):
    return _resp([ToolCall(f"c{i}", "check", {"path": path})], StopReason.TOOL_USE)


async def _events(agent, conversation):
    return [e async for e in agent.stream(conversation)]


def _notices(events, kind=None):
    return [e for e in events if isinstance(e, LoopNotice) and (kind is None or e.kind == kind)]


def _valid(messages):
    for i, m in enumerate(messages):
        if m.role == "assistant" and m.tool_calls:
            answered = {b.tool_call_id for b in messages[i + 1].content if isinstance(b, ToolResult)}
            assert {c.id for c in m.tool_calls} <= answered
    return True


# --- repeated tool calls ------------------------------------------------------


async def test_the_same_call_and_result_gets_a_nudge_then_a_stop():
    provider = ScriptedProvider([_call(i) for i in range(10)])
    conversation = Conversation([Message.user("fix it")])
    events = await _events(Agent(provider, "m", _tools()), conversation)

    result = events[-1].result
    assert result.stop_reason == "repeating" and result.turns == 4
    # Told after the third identical round, in the message that carried its results.
    nudged = [i for i, r in enumerate(provider.requests) if "same tool call" in r.messages[-1].text]
    assert nudged == [3]
    assert [n.kind for n in _notices(events)] == ["repeating", "repeating"]
    assert conversation.messages[-1].role == "user" and _valid(conversation.messages)


async def test_a_changing_result_is_not_a_loop():
    # Polling something that's making progress is legitimate.
    results = ["12 of 50 tests", "25 of 50 tests", "38 of 50 tests", "49 of 50 tests", "done"]
    provider = ScriptedProvider([*[_call(i) for i in range(5)], _resp([Text("built")], StopReason.END_TURN)])
    events = await _events(Agent(provider, "m", _tools(results)), Conversation([Message.user("wait")]))
    assert events[-1].result.text == "built" and not _notices(events)


async def test_different_arguments_are_not_a_loop():
    provider = ScriptedProvider([*[_call(i, path=f"f{i}") for i in range(6)], _resp([Text("ok")], StopReason.END_TURN)])
    events = await _events(Agent(provider, "m", _tools()), Conversation([Message.user("go")]))
    assert events[-1].result.text == "ok" and not _notices(events)


async def test_repeat_guard_can_be_turned_off():
    provider = ScriptedProvider([*[_call(i) for i in range(6)], _resp([Text("ok")], StopReason.END_TURN)])
    events = await _events(Agent(provider, "m", _tools(), max_repeats=0), Conversation([Message.user("go")]))
    assert events[-1].result.text == "ok" and not _notices(events)


# --- stop reasons ----------------------------------------------------------------


async def test_refusal_is_reported_and_not_kept():
    refused = _resp([Text("Here is how to")], StopReason.REFUSAL,
                    refusal=Refusal("cyber", None, "claude-opus-4-8"), raw_stop_reason="refusal")
    conversation = Conversation([Message.user("something dodgy")])
    events = await _events(Agent(ScriptedProvider([refused]), "m"), conversation)

    result = events[-1].result
    assert result.stop_reason is StopReason.REFUSAL and result.refusal.category == "cyber"
    [notice] = _notices(events, "refusal")
    assert "declined (category: cyber)" in notice.message
    assert "discarded" in notice.message and "/model claude-opus-4-8" in notice.message
    assert [m.role for m in conversation.messages] == ["user"]  # the partial reply isn't built on


async def test_a_fallback_is_mentioned():
    rescued = _resp([Text("answer")], StopReason.END_TURN, fallbacks=[Fallback("claude-opus-5-5", "claude-opus-5")])
    events = await _events(Agent(ScriptedProvider([rescued]), "m"), Conversation([Message.user("q")]))
    [notice] = _notices(events, "fallback")
    assert notice.message == "claude-opus-5-5 declined; claude-opus-5 answered instead."


async def test_pause_turn_is_resumed_by_sending_the_reply_back():
    paused = _resp([Opaque("anthropic", {"type": "server_tool_use", "id": "s1", "name": "web_search", "input": {}})],
                   StopReason.PAUSE_TURN)
    provider = ScriptedProvider([paused, _resp([Text("found it")], StopReason.END_TURN)])
    result = (await _events(Agent(provider, "m"), Conversation([Message.user("search")])))[-1].result
    assert result.text == "found it"
    # No "continue" from us: the paused reply is simply the last message sent.
    assert [m.role for m in provider.requests[1].messages] == ["user", "assistant"]


async def test_endless_pauses_are_capped():
    paused = [_resp([Opaque("anthropic", {"type": "server_tool_use", "id": f"s{i}"})], StopReason.PAUSE_TURN)
              for i in range(10)]
    events = await _events(Agent(ScriptedProvider(paused), "m", max_pauses=2), Conversation([Message.user("go")]))
    assert events[-1].result.stop_reason is StopReason.PAUSE_TURN and events[-1].result.turns == 3
    assert _notices(events, "paused")


async def test_context_window_exceeded_answers_cut_off_calls_and_stops():
    cut = _resp([ToolCall("c1", "check", {"path": "x"})], StopReason.CONTEXT_WINDOW)
    conversation = Conversation([Message.user("go")])
    events = await _events(Agent(ScriptedProvider([cut]), "m", _tools()), conversation)
    assert events[-1].result.stop_reason is StopReason.CONTEXT_WINDOW
    assert _notices(events, "context_window") and _valid(conversation.messages)
    assert "context window" in conversation.messages[-1].content[0].content


async def test_unknown_stop_reason_is_named():
    odd = _resp([Text("hm")], StopReason.OTHER, raw_stop_reason="new_reason_2027")
    events = await _events(Agent(ScriptedProvider([odd]), "m"), Conversation([Message.user("go")]))
    [notice] = _notices(events, "unknown_stop")
    assert "'new_reason_2027'" in notice.message


# --- the REPL -------------------------------------------------------------------


class Answers:
    def __init__(self, *lines):
        self.lines = list(lines)
        self.asked = []

    async def prompt_async(self, message):
        self.asked.append(message)
        if not self.lines:
            raise EOFError
        return self.lines.pop(0)


def _repl(agent, answers=()):
    out = Console(file=io.StringIO(), width=200, color_system=None)
    questions = Answers(*answers)
    return Repl(agent, out, Answers(), approval_prompter=questions), questions, out


async def test_max_turns_asks_and_carries_on_with_the_same_budget():
    meter = Meter(PriceTable())
    guard = BudgetGuard(meter, run=Limits(tokens=1000))
    scripted = ScriptedProvider([_call(0, "a"), _call(1, "b"), _resp([Text("done")], StopReason.END_TURN)])
    agent = Agent(MeteredProvider(scripted, meter), "m", _tools(), max_turns=2, budget=guard)
    repl, questions, out = _repl(agent, ["y"])
    await repl.turn("go")
    assert "max_turns" in questions.asked[0] and "Carry on for another 2" in questions.asked[0]
    assert repl.conversation.messages[-1].text == "done"
    assert guard._run_start.tokens == 0  # not restarted: carrying on is the same prompt


async def test_max_turns_declined_leaves_a_valid_history():
    repl, questions, _ = _repl(Agent(ScriptedProvider([_call(0, "a"), _call(1, "b")]), "m", _tools(), max_turns=2), ["n"])
    await repl.turn("go")
    assert len(questions.asked) == 1 and _valid(repl.conversation.messages)
    assert repl.conversation.messages[-1].role == "user"


async def test_cut_off_reply_offers_to_continue():
    provider = ScriptedProvider([_resp([Text("The first half")], StopReason.MAX_TOKENS),
                                 _resp([Text(" and the rest.")], StopReason.END_TURN)])
    repl, questions, _ = _repl(Agent(provider, "m"), ["y"])
    await repl.turn("write it")
    assert "cut off at the output limit" in questions.asked[0]
    assert provider.requests[1].messages[-1].text == CONTINUE
    assert repl.conversation.messages[-1].text == " and the rest."


async def test_a_refused_prompt_is_taken_back_out():
    provider = ScriptedProvider([_resp([], StopReason.REFUSAL, refusal=Refusal("cyber")),
                                 _resp([Text("hello")], StopReason.END_TURN)])
    repl, _, out = _repl(Agent(provider, "m"))
    await repl.turn("something dodgy")
    assert repl.conversation.messages == []
    assert "taken out of the conversation" in out.file.getvalue()
    await repl.turn("something else")
    assert [m.text for m in provider.requests[1].messages] == ["something else"]


async def test_a_refusal_after_tool_calls_keeps_the_work():
    provider = ScriptedProvider([_call(0), _resp([], StopReason.REFUSAL)])
    repl, _, out = _repl(Agent(provider, "m", _tools()))
    await repl.turn("go")
    assert [m.role for m in repl.conversation.messages] == ["user", "assistant", "user"]
    assert "taken out" not in out.file.getvalue()


# --- the wire ---------------------------------------------------------------------


def test_anthropic_reads_stop_details_and_new_stop_reasons():
    r = anth.response_from_wire({
        "content": [], "stop_reason": "refusal", "model": "claude-opus-5-5",
        "stop_details": {"type": "refusal", "category": "bio", "explanation": "no", "recommended_model": None},
    })
    assert r.stop_reason is StopReason.REFUSAL and r.refusal == Refusal("bio", "no", None)
    assert anth.response_from_wire({"content": [], "stop_reason": "pause_turn"}).stop_reason is StopReason.PAUSE_TURN
    window = anth.response_from_wire({"content": [], "stop_reason": "model_context_window_exceeded"})
    assert window.stop_reason is StopReason.CONTEXT_WINDOW
    odd = anth.response_from_wire({"content": [], "stop_reason": "something_new"})
    assert odd.stop_reason is StopReason.OTHER and odd.raw_stop_reason == "something_new" and odd.refusal is None


def test_anthropic_drops_what_cant_be_echoed_from_before_a_fallback():
    r = anth.response_from_wire({"stop_reason": "end_turn", "model": "claude-opus-5", "content": [
        {"type": "thinking", "thinking": "", "signature": "s"},
        {"type": "text", "text": "Partial "},
        {"type": "tool_use", "id": "t1", "name": "x", "input": {}},
        {"type": "fallback", "from": {"model": "claude-opus-5-5"}, "to": {"model": "claude-opus-5"}},
        {"type": "thinking", "thinking": "", "signature": "s2"},
        {"type": "text", "text": "answer"},
    ]})
    kinds = [b.data["type"] if isinstance(b, Opaque) else type(b).__name__ for b in r.message.content]
    assert kinds == ["Text", "fallback", "thinking", "Text"]
    assert r.fallbacks == [Fallback("claude-opus-5-5", "claude-opus-5")]


def test_anthropic_asks_for_fallbacks_only_where_they_work():
    req = Request("claude-opus-5-5", [Message.user("hi")])
    assert anth.request_to_wire(req, fallbacks="default")["fallbacks"] == "default"
    assert anth.FALLBACK_BETA in anth.betas(req, "default")
    assert "fallbacks" not in anth.request_to_wire(req)  # off
    haiku = Request("claude-haiku-5-5", [Message.user("hi")])
    assert "fallbacks" not in anth.request_to_wire(haiku, fallbacks="default")
    compacting = Request("claude-opus-5-5", [Message.user("hi")], compact="")
    assert "fallbacks" not in anth.request_to_wire(compacting, fallbacks="default")
    # A fallback block in the history needs the beta, whatever the setting.
    carried = Request("claude-haiku-5-5", [Message.user("hi"), Message("assistant", [
        Opaque("anthropic", {"type": "fallback", "from": {"model": "a"}, "to": {"model": "b"}}), Text("x")])])
    assert anth.FALLBACK_BETA in anth.betas(carried)


async def test_anthropic_stream_carries_stop_details():
    body = sse([
        ("message_start", {"type": "message_start", "message": {"model": "claude-opus-5-5", "content": [], "usage": {}}}),
        ("message_delta", {"type": "message_delta", "delta": {
            "stop_reason": "refusal", "stop_details": {"type": "refusal", "category": "cyber"}}, "usage": {}}),
        ("message_stop", {"type": "message_stop"}),
    ])
    seen = {}
    provider = provider_for(AnthropicProvider, body, seen=seen)
    provider._fallbacks = "default"
    events = await drain(provider.stream(Request("claude-opus-5-5", [Message.user("hi")])))
    response = next(e.response for e in events if isinstance(e, MessageStop))
    assert response.refusal == Refusal("cyber")
    assert anth.FALLBACK_BETA in seen["headers"]["anthropic-beta"]


def test_openai_refusals():
    declined = oai.response_from_wire({"choices": [{"message": {"content": None, "refusal": "I can't help with that."},
                                                    "finish_reason": "stop"}]})
    assert declined.stop_reason is StopReason.REFUSAL
    assert declined.refusal == Refusal(None, "I can't help with that.")
    filtered = oai.response_from_wire({"choices": [{"message": {"content": None}, "finish_reason": "content_filter"}]})
    assert filtered.refusal == Refusal("content_filter", None)


async def test_openai_streamed_refusal():
    body = sse([
        (None, {"model": "gpt", "choices": [{"index": 0, "delta": {"refusal": "I can't "}}]}),
        (None, {"choices": [{"index": 0, "delta": {"refusal": "help."}, "finish_reason": "stop"}]}),
        (None, "[DONE]"),
    ])
    events = await drain(provider_for(oai.OpenAIProvider, body).stream(Request("gpt", [Message.user("hi")])))
    response = next(e.response for e in events if isinstance(e, MessageStop))
    assert response.stop_reason is StopReason.REFUSAL and response.refusal.explanation == "I can't help."

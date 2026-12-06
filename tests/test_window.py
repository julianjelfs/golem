"""Keeping conversations inside the context window, without breaking the rules of preserved thinking."""

import io
import json
import sys
from pathlib import Path

import pytest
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
    Usage,
)
from golem.conversation import Conversation
from golem.messages import Opaque, Request, ServerClearing, ToolResult
from golem.providers import ScriptedProvider
from golem.providers import anthropic as wire
from golem.sessions import SessionStore, read_session
from golem.window import (
    CLEARED,
    SUMMARY_HEADER,
    ContextEvent,
    ContextManager,
    ContextWindows,
    clear_tool_results,
    context_size,
    describe,
    render_transcript,
)

sys.path.insert(0, str(Path(__file__).parent.parent / "evals"))


def thinking(name):
    return Opaque("anthropic", {"type": "thinking", "thinking": "", "signature": f"sig-{name}"})


BIG = "x" * 8000  # about 2,000 tokens


def long_history() -> list[Message]:
    """Four rounds of thinking, a tool call and a big result, then a reply."""
    out = [Message.user("go")]
    for n in range(1, 5):
        out.append(Message("assistant", [thinking(n), ToolCall(f"t{n}", "read_file", {"path": f"{n}.py"})]))
        out.append(Message("user", [ToolResult(f"t{n}", BIG)]))
    out.append(Message("assistant", [thinking(5), Text("done")]))
    return out


# --- clearing, and what it does to thinking ----------------------------------------------------------


def test_clearing_keeps_recent_results_and_drops_thinking_only_after_the_first_edit():
    history = long_history()
    cleared = clear_tool_results(history, keep=2, free=10_000, at_least=1000)
    assert cleared.results == 2 and cleared.tokens > 3500
    results = [b for m in cleared.messages for b in m.content if isinstance(b, ToolResult)]
    assert [r.content[:10] for r in results[:2]] == [CLEARED[:10]] * 2
    assert [r.content for r in results[2:]] == [BIG, BIG]  # the newest two are kept
    assert all(r.tool_call_id == f"t{i}" for i, r in enumerate(results, 1))  # calls and results still pair up

    # The first edit is the first result (message 2). Everything before it is
    # byte-identical on the wire, thinking included; every thinking block after
    # it was produced from a history that no longer exists, so it's gone.
    first_edit = 2
    before = wire.request_to_wire(Request("m", history[:first_edit]))["messages"]
    after = wire.request_to_wire(Request("m", cleared.messages[:first_edit]))["messages"]
    assert before == after and after[1]["content"][0]["signature"] == "sig-1"
    later = json.dumps(wire.request_to_wire(Request("m", cleared.messages[first_edit:]))["messages"])
    assert "thinking" not in later
    assert cleared.messages[-1].content == [Text("done")]


def test_clearing_isnt_worth_it_for_small_gains():
    history = long_history()
    assert clear_tool_results(history, keep=4, free=10_000, at_least=1) is None  # nothing old enough
    assert clear_tool_results(history, keep=2, free=10_000, at_least=50_000) is None  # not enough to free
    small = [Message.user("hi"), Message("assistant", [ToolCall("t", "x", {})]), Message("user", [ToolResult("t", "short")]),
             Message("assistant", [ToolCall("u", "x", {})]), Message("user", [ToolResult("u", "short")])]
    assert clear_tool_results(small, keep=0, free=100, at_least=1) is None  # not worth a placeholder


def test_the_manager_clears_in_one_batch_and_records_it(tmp_path):
    journal = SessionStore(tmp_path).create(tmp_path, "anthropic", "m")
    conversation = Conversation(journal=journal)
    for m in long_history():
        conversation.append(m)
    manager = ContextManager("anthropic", strategy="clear", trigger=4000, keep=1)
    (event,) = manager.before_call(conversation, "m", None, [])
    assert event.kind == "cleared" and event.after < 4000 // 2 + 500
    assert manager.before_call(conversation, "m", None, []) == []  # under the trigger now: nothing more
    assert read_session(journal.path)[1] == conversation.messages  # the rewrite was saved


# --- measuring ----------------------------------------------------------------------------------------


def test_size_is_measured_from_usage_and_estimated_for_what_came_after():
    manager = ContextManager("anthropic", ContextWindows({"anthropic": {"claude-x": 200_000}}))
    messages = [Message.user("hi"), Message.assistant("hello")]
    usage = Usage(input_tokens=100, output_tokens=50, cache_read_tokens=40_000, cache_write_tokens=2_000)
    assert context_size(usage) == 42_150
    manager.observe(messages, Response(messages[-1], StopReason.END_TURN, usage, "claude-x"))
    assert manager.size(messages) == (42_150, True)
    messages.append(Message("user", [ToolResult("t", "y" * 4000)]))
    assert manager.size(messages) == (43_150, False)
    assert manager.gauge(messages, "claude-x") == "context ≈43.1k of 200k (22%)"
    assert manager.gauge([Message.user("z" * 400)], "unknown") == "context ≈100"  # a different conversation
    assert manager.trigger_for("claude-x") == 150_000 and ContextManager("anthropic", trigger=10**9).trigger_for("x") == 10**9
    assert ContextWindows.load().find("anthropic", "claude-haiku-4-5-20251001") == 200_000


def test_server_cleared_edits_are_reported():
    message = Message.assistant("ok")
    raw = {"context_management": {"applied_edits": [
        {"type": "clear_tool_uses_20250919", "cleared_tool_uses": 8, "cleared_input_tokens": 50_000}]}}
    (event,) = ContextManager("anthropic").observe([message], Response(message, StopReason.END_TURN, Usage(), "m", raw))
    assert event.kind == "server_cleared" and "8 old tool results (50,000 tokens)" in event.detail


# --- summarising at a turn boundary ----------------------------------------------------------------


def _done(text, stop=StopReason.END_TURN, usage=None):
    return Response(Message("assistant", [Text(text)]), stop, usage or Usage(), "m")


async def test_summarise_replaces_the_whole_history_at_the_start_of_a_turn(tmp_path):
    journal = SessionStore(tmp_path).create(tmp_path, "anthropic", "m")
    conversation = Conversation(journal=journal)
    for m in long_history():
        conversation.append(m)
    conversation.add_user_text("and now?")
    provider = ScriptedProvider([_done("Read 1.py to 4.py; all fine."), _done("Carrying on.")])
    manager = ContextManager("anthropic", strategy="summarise", trigger=1000, summary_model="claude-haiku-5-5")
    agent = Agent(provider, "claude-opus-5-5", ToolRegistry(), system="sys", context=manager)
    events = [e async for e in agent.stream(conversation)]

    summarised = [e for e in events if isinstance(e, ContextEvent)]
    assert [e.kind for e in summarised] == ["summarised"]
    summary_request, next_request = provider.requests
    assert summary_request.model == "claude-haiku-5-5" and "TOOL CALL: read_file" in summary_request.messages[0].text
    # The next request starts from the summary alone: no earlier turns, so no
    # thinking blocks tied to a history that's gone.
    (first,) = next_request.messages
    assert first.content == [Text(SUMMARY_HEADER.format(summary="Read 1.py to 4.py; all fine.")), Text("and now?")]
    assert read_session(journal.path)[1] == conversation.messages


async def test_no_summary_mid_turn_or_when_the_summary_fails():
    manager = ContextManager("anthropic", strategy="summarise", trigger=10)
    pending = Conversation(long_history()[:-1])  # ends with tool results: mid-turn
    assert await manager.at_turn_start(pending, ScriptedProvider([]), "m", None, []) == []

    conversation = Conversation(long_history())
    conversation.add_user_text("next")
    before = list(conversation.messages)
    (event,) = await manager.at_turn_start(conversation, ScriptedProvider([_done("", StopReason.MAX_TOKENS)]), "m", None, [])
    assert event.kind == "failed" and conversation.messages == before


def test_the_transcript_keeps_whole_results_and_earlier_summaries():
    history = [Message("assistant", [Opaque("anthropic", {"type": "compaction", "content": "earlier stuff"})]),
               Message.user("hi"), Message("assistant", [thinking(1), ToolCall("t", "grep", {"pattern": "x"})]),
               Message("user", [ToolResult("t", "a" * 9_000 + "MIDDLE" + "b" * 9_000, is_error=True)])]
    text = render_transcript(history)
    assert "EARLIER SUMMARY: earlier stuff" in text and "MIDDLE" in text and "sig-1" not in text
    assert "TOOL ERROR:" in text and 'TOOL CALL: grep({"pattern": "x"})' in text


# --- the server-side features, on the wire -------------------------------------------------------------


def test_server_clearing_and_compaction_on_the_wire():
    clearing = ServerClearing(trigger=150_000, keep=4, clear_at_least=30_000)
    body = wire.request_to_wire(Request("m", [Message.user("hi")], server_clearing=clearing))
    assert body["context_management"] == {"edits": [{
        "type": "clear_tool_uses_20250919", "trigger": {"type": "input_tokens", "value": 150_000},
        "keep": {"type": "tool_uses", "value": 4}, "clear_at_least": {"type": "input_tokens", "value": 30_000}}]}
    assert wire.betas(Request("m", [], server_clearing=clearing)) == [wire.CONTEXT_EDITING_BETA]

    compact = Request("m", [Message.user("hi")], server_clearing=clearing, compact="keep names")
    body = wire.request_to_wire(compact)
    assert body["compaction"] == {"type": "summarize", "instructions": "keep names"}
    assert "context_management" not in body  # the API refuses both on one request
    assert wire.betas(compact) == [wire.COMPACTION_BETA]

    block = Opaque("anthropic", {"type": "compaction", "content": "summary", "signature": "s"})
    later = Request("m", [Message("assistant", [block]), Message.user("next")])
    assert wire.betas(later) == [wire.COMPACTION_BETA]  # needed on every request that carries the block
    assert wire.request_to_wire(later)["messages"][0]["content"][0] == block.data


async def test_a_compaction_response_streams_and_bills_correctly():
    seen = {}
    block = {"type": "compaction", "content": "Summary: the user is building a recipe app.", "signature": "EuYB"}
    body = sse([
        ("message_start", {"type": "message_start", "message": {"model": "claude-opus-5-5", "content": [], "usage": {"input_tokens": 0, "output_tokens": 0}}}),
        ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": block}),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "compaction"}, "usage": {
            "input_tokens": 0, "output_tokens": 0, "iterations": [{"type": "compaction", "input_tokens": 144, "output_tokens": 276}]}}),
        ("message_stop", {"type": "message_stop"}),
    ])
    provider = provider_for(wire.AnthropicProvider, body, seen=seen)
    events = await drain(provider.stream(Request("claude-opus-5-5", [Message.user("hi")], compact="")))
    response = events[-1].response
    assert seen["headers"]["anthropic-beta"] == wire.COMPACTION_BETA and seen["body"]["compaction"] == {"type": "summarize"}
    assert response.stop_reason is StopReason.COMPACTION
    assert response.message.content == [Opaque("anthropic", block)]
    assert (response.usage.input_tokens, response.usage.output_tokens) == (144, 276)  # from the iterations


async def test_server_strategy_compacts_into_a_block_that_leads_the_history():
    block = Opaque("anthropic", {"type": "compaction", "content": "summary", "signature": "s"})
    provider = ScriptedProvider([
        Response(Message("assistant", [block]), StopReason.COMPACTION, Usage(), "m"),
        _done("ok"),
    ])
    conversation = Conversation(long_history())
    conversation.add_user_text("next")
    manager = ContextManager("anthropic", strategy="server", trigger=1000)
    agent = Agent(provider, "m", ToolRegistry(), system="sys", context=manager)
    await agent.run(conversation)
    compaction, after = provider.requests
    assert compaction.compact and compaction.system == "sys" and compaction.messages[-1].text == "done"
    assert after.messages[:2] == [Message("assistant", [block]), Message.user("next")]
    assert after.server_clearing == ServerClearing(1000, 4, 200)


def test_server_falls_back_to_clearing_where_there_is_no_server():
    assert ContextManager("openai", strategy="server").effective == "clear"
    assert ContextManager("openai").effective == ContextManager("anthropic").effective == "summarise"
    assert ContextManager("openai", strategy="server").server_clearing("m") is None


# --- the point of it all -----------------------------------------------------------------------------


@pytest.mark.parametrize("strategy", ["clear", "summarise", "server"])
async def test_a_session_runs_well_past_one_window(strategy):
    from context_strategies import ASK, SimulatedModel, run

    from golem.pricing import Meter, PriceTable

    window = 40_000  # the session reads ~96k tokens: well over two windows
    outcome = await run(strategy, SimulatedModel(window), "claude-opus-5-5", window, 20_000, Meter(PriceTable.load()),
                        "claude-haiku-5-5")
    assert outcome.finished and outcome.peak < window, outcome.error
    assert outcome.recalled == len(ASK)  # answered, from memory or by reading again


async def test_without_management_it_falls_over():
    from context_strategies import SimulatedModel, run

    from golem.pricing import Meter, PriceTable

    outcome = await run("off", SimulatedModel(40_000), "claude-opus-5-5", 40_000, 20_000, Meter(PriceTable.load()))
    assert not outcome.finished and "prompt is too long" in outcome.error


# --- showing it -----------------------------------------------------------------------------------------


def test_context_is_described_and_shown_in_the_footer():
    from golem.agent import RunDone, RunResult
    from golem.ui.render import TurnRenderer

    manager = ContextManager("anthropic", ContextWindows({"anthropic": {"m": 1_000_000}}), strategy="auto")
    text = describe(manager, long_history(), "m", "s" * 400, [])
    assert "Strategy: auto (summarise); acts at 150k tokens" in text and "5 thinking blocks" in text
    assert "tool results 8k" in text

    out = Console(file=io.StringIO(), width=120)
    with TurnRenderer(out, markdown=False, gauge=lambda: "context 45k of 1M (5%)") as r:
        r.handle(ContextEvent("summarised", "summarised 40 messages", 160_000, 3_000))
        r.handle(RunDone(RunResult([], Usage(), 1, StopReason.END_TURN)))
    shown = out.file.getvalue()
    assert "[context: summarised 40 messages (160k → 3k tokens)]" in shown and "context 45k of 1M (5%)" in shown

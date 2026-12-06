"""Effort and thinking: how they're asked for, and that thinking survives the trip."""

import io
import json
from pathlib import Path

from rich.console import Console
from test_streaming import drain, provider_for, sse

from golem import Agent, Message, Response, StopReason, Text, Usage
from golem.conversation import Conversation
from golem.messages import (
    Effort,
    MessageStop,
    Opaque,
    Request,
    ThinkingDelta,
    current_effort,
)
from golem.providers import AnthropicProvider, ScriptedProvider
from golem.providers import anthropic as anth
from golem.providers import openai as oai
from golem.sessions import SessionStore, read_session
from golem.ui.render import TurnRenderer
from golem.ui.repl import Repl


def _resp(text="ok"):
    return Response(Message("assistant", [Text(text)]), StopReason.END_TURN, Usage(10, 5), "m")


async def _turn(agent, conversation, text):
    conversation.add_user_text(text)
    return await agent.run(conversation)


# --- the agent marks changes in the history -------------------------------------------


async def test_effort_is_marked_where_it_changes_and_nowhere_else():
    provider = ScriptedProvider([_resp(), _resp(), _resp()])
    agent = Agent(provider, "m", effort="low")
    conversation = Conversation()
    await _turn(agent, conversation, "one")
    await _turn(agent, conversation, "two")
    agent.effort = "high"
    await _turn(agent, conversation, "three")

    users = [m for m in conversation.messages if m.role == "user"]
    assert [[b for b in m.content if isinstance(b, Effort)] for m in users] == [[Effort("low")], [], [Effort("high")]]
    assert users[2].content[0] == Effort("high")  # first, so it applies to this prompt
    assert current_effort(conversation.messages) == "high"


async def test_no_effort_set_means_no_marker():
    conversation = Conversation()
    await _turn(Agent(ScriptedProvider([_resp()]), "m"), conversation, "hi")
    assert current_effort(conversation.messages) is None


# --- Anthropic -------------------------------------------------------------------------


def _history(model, *levels):
    """A conversation that changed effort at each prompt."""
    messages = []
    for i, level in enumerate(levels):
        messages.append(Message("user", ([Effort(level)] if level else []) + [Text(f"q{i}")]))
        messages.append(Message("assistant", [Opaque("anthropic", {"type": "thinking", "thinking": "", "signature": f"s{i}"}),
                                              Text(f"a{i}")]))
    messages.append(Message.user("last"))
    return Request(model, messages)


def test_models_that_allow_it_get_each_change_as_a_message_of_its_own():
    req = _history("claude-opus-5-5", "high", "low")
    body = anth.request_to_wire(req)
    assert [m["role"] for m in body["messages"]] == ["system", "user", "assistant", "system", "user", "assistant", "user"]
    assert body["messages"][3] == {"role": "system", "content": [], "output_config": {"effort": "low"}}
    assert "effort" not in body.get("output_config", {})  # never at the top: that would restart the cache
    assert body["thinking"] == {"type": "adaptive"}
    assert anth.EFFORT_BETA in anth.betas(req)


def test_a_change_of_effort_keeps_everything_already_sent():
    # The prompt cache, and preserved thinking, both need what was sent before to
    # be sent again unchanged. A change of effort only adds to the end.
    before = anth.request_to_wire(_history("claude-opus-5-5", "high"))
    after = Request("claude-opus-5-5", [*_history("claude-opus-5-5", "high").messages,
                                         Message("assistant", [Text("reply")]),
                                         Message("user", [Effort("low"), Text("next")])])
    after_body = anth.request_to_wire(after)
    assert after_body["messages"][:len(before["messages"])] == before["messages"]
    assert {k: v for k, v in after_body.items() if k != "messages"} == {k: v for k, v in before.items() if k != "messages"}


def test_other_models_get_the_latest_level_on_the_request():
    body = anth.request_to_wire(_history("claude-opus-4-8", "high", "low"))
    assert [m["role"] for m in body["messages"]].count("system") == 0
    assert body["output_config"] == {"effort": "low"}
    assert body["thinking"] == {"type": "adaptive"}  # 4.8 doesn't think unless asked
    assert anth.EFFORT_BETA not in anth.betas(_history("claude-opus-4-8", "low"))


def test_per_model_quirks():
    assert anth.request_to_wire(_history("claude-opus-4-6", "xhigh"))["output_config"] == {"effort": "high"}
    haiku = anth.request_to_wire(_history("claude-haiku-4-5", "low"))
    assert "thinking" not in haiku and "output_config" not in haiku


def test_effort_and_task_budget_share_output_config():
    req = _history("claude-opus-4-8", "medium")
    req.task_budget = 50_000
    assert anth.request_to_wire(req)["output_config"] == {
        "effort": "medium", "task_budget": {"type": "tokens", "total": 50_000}}


def test_show_thinking_asks_for_summaries():
    req = Request("claude-opus-5-5", [Message.user("hi")], show_thinking=True)
    assert anth.request_to_wire(req)["thinking"] == {"type": "adaptive", "display": "summarized"}


# --- OpenAI ------------------------------------------------------------------------------


def test_openai_gets_reasoning_effort():
    req = Request("gpt-6.2-sol", [Message("user", [Effort("high"), Text("hi")])])
    body = oai.request_to_wire(req)
    assert body["reasoning_effort"] == "high"
    assert body["messages"] == [{"role": "user", "content": "hi"}]
    assert "reasoning_effort" not in oai.request_to_wire(Request("gpt-6.2-sol", [Message.user("hi")]))


# --- thinking survives streaming, saving and resuming -----------------------------------


THINKING_STREAM = sse([
    ("message_start", {"type": "message_start", "message": {"model": "claude-opus-5-5", "content": [], "usage": {}}}),
    ("content_block_start", {"type": "content_block_start", "index": 0,
                             "content_block": {"type": "thinking", "thinking": "", "signature": ""}}),
    ("content_block_delta", {"type": "content_block_delta", "index": 0,
                             "delta": {"type": "thinking_delta", "thinking": "Considering the "}}),
    ("content_block_delta", {"type": "content_block_delta", "index": 0,
                             "delta": {"type": "thinking_delta", "thinking": "options."}}),
    ("content_block_delta", {"type": "content_block_delta", "index": 0,
                             "delta": {"type": "signature_delta", "signature": "c2lnbmF0dXJl"}}),
    ("content_block_stop", {"type": "content_block_stop", "index": 0}),
    ("content_block_start", {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}}),
    ("content_block_delta", {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "Answer."}}),
    ("content_block_stop", {"type": "content_block_stop", "index": 1}),
    ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 9}}),
    ("message_stop", {"type": "message_stop"}),
])


async def test_thinking_survives_streaming_saving_and_resuming(tmp_path: Path):
    events = await drain(provider_for(AnthropicProvider, THINKING_STREAM).stream(
        Request("claude-opus-5-5", [Message.user("hi")], show_thinking=True)))
    assert [e.text for e in events if isinstance(e, ThinkingDelta)] == ["Considering the ", "options."]
    reply = next(e.response for e in events if isinstance(e, MessageStop)).message
    thinking = {"type": "thinking", "thinking": "Considering the options.", "signature": "c2lnbmF0dXJl"}
    assert reply.content[0] == Opaque("anthropic", thinking)

    store = SessionStore(tmp_path / "sessions")
    conversation = Conversation(journal=store.create(tmp_path, "anthropic", "claude-opus-5-5"))
    conversation.append(Message("user", [Effort("low"), Text("hi")]))
    conversation.append(reply)
    conversation.add_user_text("and?")
    _, resumed = read_session(conversation.journal.path)
    assert resumed == conversation.messages

    # Sent back byte for byte: the thinking block exactly as it arrived.
    wire = anth.request_to_wire(Request("claude-opus-5-5", resumed))
    assert wire["messages"][2]["content"][0] == thinking
    assert json.dumps(wire) == json.dumps(anth.request_to_wire(Request("claude-opus-5-5", conversation.messages)))


# --- the UI ---------------------------------------------------------------------------------


def _console():
    return Console(file=io.StringIO(), width=200, color_system=None)


def test_thinking_is_shown_before_the_reply():
    out = _console()
    renderer = TurnRenderer(out)
    renderer.handle(ThinkingDelta(0, "Considering "))
    renderer.handle(ThinkingDelta(0, "the options."))
    renderer.handle(MessageStop(_resp("Answer.")))
    renderer.close()
    assert "Considering the options." in out.file.getvalue()


class _NoInput:
    async def prompt_async(self, message):
        raise EOFError


def test_effort_command():
    out = _console()
    repl = Repl(Agent(ScriptedProvider([]), "claude-opus-4-8"), out, _NoInput(), approval_prompter=_NoInput())
    repl._effort_command("")
    repl._effort_command("extreme")
    repl.conversation.add_user_text("earlier")
    repl._effort_command("low")
    text = out.file.getvalue()
    assert "Effort: the model default." in text
    assert "Effort is one of low, medium, high, xhigh, max." in text
    assert "Effort: low from your next message" in text and "uncached price" in text
    assert repl.agent.effort == "low"

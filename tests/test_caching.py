"""Prompt caching only works if every request starts with exactly the bytes of the one before.

These tests run a realistic multi-turn session (thinking blocks, parallel tool
calls, real file tools, several user turns) and check that each request's
tools, system prompt and messages are a byte-for-byte extension of the
previous request's, once cache markers (which aren't part of the cache key)
are set aside.
"""

import json
from pathlib import Path

import httpx
import pytest

from golem import Agent, Message, Response, StopReason, Text, ToolCall, ToolRegistry, Usage
from golem.builtin_tools import register_builtins
from golem.context import build_system_prompt
from golem.conversation import Conversation
from golem.messages import Opaque, Request, ToolSpec
from golem.permissions import PermissionPolicy
from golem.pricing import Meter, PriceTable
from golem.providers import ScriptedProvider
from golem.providers import anthropic as anthropic_wire
from golem.providers import openai as openai_wire


def _resp(blocks, stop=StopReason.TOOL_USE):
    return Response(Message("assistant", blocks), stop, Usage(1, 1), "claude-opus-5-5")


def thinking(text):
    return Opaque("anthropic", {"type": "thinking", "thinking": text, "signature": "sig-" + text})


SCRIPT = [
    # turn 1: think, read two files in parallel, then answer
    _resp([thinking("a"), Text("Let me look."), ToolCall("t1", "read_file", {"path": "a.py"}),
           ToolCall("t2", "grep", {"pattern": "def"})]),
    _resp([Text("a.py defines f.")], StopReason.END_TURN),
    # turn 2: an edit, then a shell command, then an answer
    _resp([thinking("b"), ToolCall("t3", "edit_file", {"path": "a.py", "old": "1", "new": "2"})]),
    _resp([ToolCall("t4", "shell", {"command": "cat a.py"})]),
    _resp([Text("Done; f returns 2 now.")], StopReason.END_TURN),
    # turn 3: plain chat
    _resp([Text("You're welcome.")], StopReason.END_TURN),
]


@pytest.fixture
async def requests(tmp_path: Path) -> list[Request]:
    (tmp_path / "a.py").write_text("def f():\n    return 1\n")
    registry = ToolRegistry()
    register_builtins(registry, tmp_path)
    provider = ScriptedProvider(list(SCRIPT))
    agent = Agent(
        provider, "claude-opus-5-5", registry,
        system=build_system_prompt(tmp_path, {"HOME": str(tmp_path)}).render(),
        permissions=PermissionPolicy(yolo=True),
    )
    conversation = Conversation()
    for prompt in ("What does a.py do?", "Make f return 2 and show me.", "Thanks!"):
        conversation.add_user_text(prompt)
        async for _ in agent.stream(conversation):
            pass
    assert len(provider.requests) == len(SCRIPT)
    return provider.requests


def encoded(value) -> bytes:
    """Exactly what httpx puts on the wire for a JSON value."""
    return httpx.Request("POST", "http://x", json=value).content


def unmarked(value):
    """Cache markers aren't part of the cached content, and move each turn: drop them."""
    if isinstance(value, dict):
        return {k: unmarked(v) for k, v in value.items() if k != "cache_control"}
    if isinstance(value, list):
        return [unmarked(v) for v in value]
    return value


def anthropic_body(req: Request) -> dict:
    return anthropic_wire.request_to_wire(req, eager_input_streaming=True, cache=True)


def assert_extends(earlier: dict, later: dict, sections: tuple[str, ...]) -> None:
    for section in sections:
        assert encoded(unmarked(earlier.get(section))) == encoded(unmarked(later.get(section))), section
    before, after = earlier["messages"], later["messages"]
    assert len(after) > len(before)
    for i, (a, b) in enumerate(zip(before, after)):
        assert encoded(unmarked(a)) == encoded(unmarked(b)), f"message {i} changed between requests"


async def test_each_anthropic_request_extends_the_previous_byte_for_byte(requests):
    bodies = [anthropic_body(r) for r in requests]
    for earlier, later in zip(bodies, bodies[1:]):
        assert_extends(earlier, later, ("tools", "system", "model"))


async def test_each_openai_request_extends_the_previous_byte_for_byte(requests):
    bodies = [openai_wire.request_to_wire(r) for r in requests]
    for earlier, later in zip(bodies, bodies[1:]):
        assert_extends(earlier, later, ("tools", "model"))  # its system prompt is messages[0]


async def test_breakpoints_on_system_and_the_last_block(requests):
    for body in map(anthropic_body, requests):
        assert body["system"][-1]["cache_control"] == {"type": "ephemeral"}
        markers = json.dumps(body["messages"]).count("cache_control")
        assert markers == 1 and "cache_control" in body["messages"][-1]["content"][-1]
        assert json.dumps(body).count("cache_control") <= 4  # the API's limit


async def test_tool_list_is_in_a_stable_order(requests):
    names = [t.name for t in requests[0].tools]
    assert names == sorted(names)


def test_markers_never_touch_the_blocks_we_keep():
    preserved = {"type": "thinking", "thinking": "x", "signature": "s"}
    req = Request("m", [Message("user", [Text("hi")]), Message("assistant", [Opaque("anthropic", preserved)]),
                        Message("user", [Text("again")])])
    anthropic_wire.request_to_wire(req, cache=True)
    assert "cache_control" not in preserved


def test_no_marker_on_an_empty_text_block_and_none_when_caching_is_off():
    req = Request("m", [Message("user", [Text("")])], system="s", tools=[ToolSpec("t", "d", {"type": "object"})])
    assert "cache_control" not in json.dumps(anthropic_wire.request_to_wire(req, cache=True)["messages"])
    off = anthropic_wire.request_to_wire(Request("m", [Message.user("hi")], system="s"))
    assert off["system"] == "s" and "cache_control" not in json.dumps(off)


# --- noticing when it isn't working ---------------------------------------------------


def test_cache_hit_rate_and_a_warning_when_there_are_no_hits():
    meter = Meter(PriceTable.load())
    for _ in range(2):
        meter.record("anthropic", "claude-opus-5-5", Usage(input_tokens=5000, output_tokens=10))
    assert meter.take_warnings() == []  # too early to tell
    meter.record("anthropic", "claude-opus-5-5", Usage(input_tokens=5000, output_tokens=10))
    (warning,) = meter.take_warnings()
    assert "no prompt cache hits" in warning

    healthy = Meter(PriceTable.load())
    healthy.record("anthropic", "claude-opus-5-5", Usage(input_tokens=5000, cache_write_tokens=5000))
    for _ in range(3):
        healthy.record("anthropic", "claude-opus-5-5", Usage(input_tokens=200, cache_read_tokens=10000))
    assert healthy.take_warnings() == []
    assert healthy.lines[("anthropic", "claude-opus-5-5")].cache_hit_rate == pytest.approx(30000 / 40600)


def test_small_prompts_dont_trigger_the_warning():
    meter = Meter(PriceTable.load())
    for _ in range(5):
        meter.record("anthropic", "claude-opus-5-5", Usage(input_tokens=800, output_tokens=10))
    assert meter.take_warnings() == []


def test_bool_settings_from_the_environment(tmp_path):
    from golem.config import ConfigError, load_config

    env = {"HOME": str(tmp_path), "GOLEM_PROVIDERS__ANTHROPIC__PROMPT_CACHING": "false"}
    assert load_config(tmp_path, env=env)["providers.anthropic.prompt_caching"] is False
    env["GOLEM_PROVIDERS__ANTHROPIC__PROMPT_CACHING"] = "perhaps"
    with pytest.raises(ConfigError, match="true or false"):
        load_config(tmp_path, env=env)

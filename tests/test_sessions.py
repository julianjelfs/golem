import io
import json
import stat
from datetime import datetime
from pathlib import Path

import pytest
from rich.console import Console

from golem import Agent, Message, Response, StopReason, Text, ToolCall, ToolRegistry, Usage
from golem.app import new_conversation, resume_conversation
from golem.config import load_config
from golem.conversation import Conversation
from golem.messages import Opaque, ToolResult
from golem.permissions import PermissionPolicy
from golem.providers import ScriptedProvider
from golem.sessions import (
    CRASHED_TOOL,
    RESUMED_NOTE,
    SessionError,
    SessionStore,
    decode_message,
    encode_message,
    read_session,
)

THINKING = Opaque("anthropic", {"type": "thinking", "thinking": "", "signature": "EqQBCkgIAxABGAIi…/+==",
                                "nested": {"ünïcode": ["kept", 1, None, True]}})


def _resp(blocks, stop=StopReason.TOOL_USE):
    return Response(Message("assistant", blocks), stop, Usage(1, 1), "m")


@pytest.fixture
def store(tmp_path: Path) -> SessionStore:
    return SessionStore(tmp_path / "sessions")


@pytest.fixture
def config(tmp_path: Path):
    return load_config(tmp_path, env={"HOME": str(tmp_path)})


def test_every_block_round_trips_including_opaque_ones_verbatim():
    message = Message("assistant", [THINKING, Text("hi"), ToolCall("t1", "shell", {"command": "ls", "n": [1, 2]})])
    results = Message("user", [ToolResult("t1", "out", is_error=True, display="a diff"), Text("more")])
    for m in (message, results):
        assert decode_message(json.loads(json.dumps(encode_message(m)))) == m
    assert decode_message(encode_message(message)).content[0].data == THINKING.data


def test_nothing_is_written_until_something_is_said(store, tmp_path):
    journal = store.create(tmp_path, "anthropic", "m")
    assert not journal.path.exists()
    journal.append(Message.user("hello"))
    assert journal.path.exists()
    assert stat.S_IMODE(journal.path.stat().st_mode) == 0o600
    assert stat.S_IMODE(journal.path.parent.stat().st_mode) == 0o700


async def test_a_session_replays_to_exactly_the_conversation(store, tmp_path):
    journal = store.create(tmp_path, "anthropic", "claude-opus-5-5")
    conversation = Conversation(journal=journal)
    provider = ScriptedProvider([
        _resp([THINKING, ToolCall("t1", "nothing", {})]),
        _resp([Text("done")], StopReason.END_TURN),
    ])
    registry = ToolRegistry()

    @registry.tool
    def nothing() -> str:
        return "ok"

    agent = Agent(provider, "m", registry, permissions=PermissionPolicy(yolo=True))
    conversation.add_user_text("first")
    await agent.run(conversation)
    conversation.add_user_text("second")
    conversation.add_user_text("and third")  # merges into the trailing user message
    header, messages = read_session(journal.path)
    assert header["cwd"] == str(tmp_path.resolve()) and header["model"] == "claude-opus-5-5"
    assert messages == conversation.messages
    assert messages[-1] == Message("user", [Text("second"), Text("and third")])


def test_crash_mid_tool_is_repaired_on_resume_and_carries_on_in_the_same_file(store, tmp_path, config):
    journal = store.create(tmp_path, "anthropic", "m")
    journal.append(Message.user("run the tests"))
    journal.append(Message("assistant", [THINKING, ToolCall("a", "shell", {"command": "pytest"}), ToolCall("b", "grep", {"pattern": "x"})]))
    # ...and then golem is killed while the tools run.

    conversation, info = resume_conversation(config, tmp_path, "latest", store)
    repair = conversation.messages[-1]
    assert repair.role == "user"
    assert [b.tool_call_id for b in repair.content[:2]] == ["a", "b"]
    assert all(b.is_error and b.content == CRASHED_TOOL for b in repair.content[:2])
    assert repair.content[-1] == Text(RESUMED_NOTE)

    conversation.add_user_text("did they pass?")
    _, saved = read_session(info.path)
    assert saved == conversation.messages  # the repair and what followed went to the same file


def test_a_line_cut_off_by_a_crash_is_ignored_but_corruption_elsewhere_is_not(store, tmp_path):
    journal = store.create(tmp_path, "anthropic", "m")
    journal.append(Message.user("one"))
    journal.append(Message.user("two"))
    with journal.path.open("a") as f:
        f.write('{"type": "message", "message": {"role": "assi')
    assert [m.text for m in read_session(journal.path)[1]] == ["one", "two"]

    lines = journal.path.read_text().splitlines()
    journal.path.write_text("\n".join([lines[0], "nonsense", *lines[1:]]) + "\n")
    with pytest.raises(SessionError, match=":2: not valid JSON"):
        read_session(journal.path)


def test_listing_finding_and_resuming_by_id(store, tmp_path):
    other = tmp_path / "elsewhere"
    other.mkdir()
    a = store.create(tmp_path, "anthropic", "m", now=datetime(2026, 12, 1, 9, 0))
    a.append(Message.user("Fix the flaky test\nin test_x.py"))
    b = store.create(other, "anthropic", "m", now=datetime(2026, 12, 2, 9, 0))
    b.append(Message.user("Something else"))

    here = store.list(tmp_path)
    assert [s.id for s in here] == [a.id] and here[0].first_prompt == "Fix the flaky test"
    assert {s.id for s in store.list()} == {a.id, b.id}
    assert store.find("latest", tmp_path).id == a.id
    assert store.find(b.id[:12] + b.id[12:], tmp_path).id == b.id
    assert store.find(a.id[:-2], tmp_path).id == a.id  # an unambiguous prefix
    with pytest.raises(SessionError, match="give more of the id"):
        store.find("2026120", tmp_path)
    with pytest.raises(SessionError, match='--resume latest "..."'):
        store.find("fix the bug", tmp_path)
    with pytest.raises(SessionError, match="No saved sessions for"):
        store.find("latest", other / "nowhere")


def test_saving_can_be_turned_off(tmp_path):
    config = load_config(tmp_path, env={"HOME": str(tmp_path), "GOLEM_SESSIONS__SAVE": "false"})
    assert new_conversation(config, tmp_path, SessionStore(tmp_path / "s")).journal is None


def test_write_failures_warn_once_and_dont_stop_the_session(store, tmp_path, caplog):
    journal = store.create(tmp_path, "anthropic", "m")
    store.root.parent.mkdir(parents=True, exist_ok=True)
    store.root.write_text("a file where the directory should be")
    conversation = Conversation(journal=journal)
    conversation.add_user_text("hello")
    conversation.append(Message.assistant("hi"))
    assert journal.failed and len(conversation.messages) == 2
    assert sum("Couldn't save the session" in r.message for r in caplog.records) == 1


async def test_repl_shows_where_we_left_off_and_how_to_resume(store, tmp_path, config, monkeypatch):
    from golem.ui.repl import Repl

    monkeypatch.chdir(tmp_path)
    journal = store.create(tmp_path, "anthropic", "m")
    for m in (Message.user("What is 2 + 2?"), Message.assistant("Four."),
              Message("assistant", [ToolCall("t", "shell", {"command": "true"})])):
        journal.append(m)  # ...and crashed mid-tool, so the last user message will be the repair
    conversation, info = resume_conversation(config, tmp_path, "latest", store)
    agent = Agent(ScriptedProvider([_resp([Text("Eight.")], StopReason.END_TURN)]), "m", ToolRegistry())

    class Lines:
        def __init__(self, *lines):
            self.lines = list(lines)

        async def prompt_async(self, message):
            if not self.lines:
                raise EOFError
            return self.lines.pop(0)

    out = Console(file=io.StringIO(), width=100)
    await Repl(agent, out, Lines("And doubled?"), conversation=conversation, resumed=info).run()
    text = out.file.getvalue()
    assert f"Resumed session {info.id}" in text and "you: What is 2 + 2?" in text and "golem: Four." in text
    assert f"Session saved: golem --resume {info.id}" in text
    assert RESUMED_NOTE not in text
    saved = read_session(info.path)[1]
    assert saved[-2].content[-1] == Text("And doubled?") and saved[-1].text == "Eight."


def test_hangup_cancels_cleanly_instead_of_killing_python():
    import asyncio
    import os
    import signal

    from golem.__main__ import _run_until_hung_up

    cleaned_up = []

    async def session():
        try:
            os.kill(os.getpid(), signal.SIGHUP)  # the terminal closes
            await asyncio.sleep(10)
        finally:
            cleaned_up.append(True)  # tools are killed and the conversation saved here

    _run_until_hung_up(session())
    assert cleaned_up == [True]

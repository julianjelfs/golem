"""Saving conversations as they happen, and picking them up again.

Each session is a JSON Lines file under $XDG_DATA_HOME/golem/sessions (default
~/.local/share/golem/sessions). It's append-only: a header, then one record per
change to the conversation. The conversation only ever changes in two ways,
appending a message or replacing the last one (a user message gaining more
text), so those are the main record types, and replaying them rebuilds it
exactly. Context management can also replace the history wholesale (clearing
old tool results, or summarising), recorded as a `rewrite` with the full new
history; it's rare, so the file stays mostly appends. Each record is flushed as it's written, so killing golem loses at most
what hadn't happened yet.

Opaque blocks (Anthropic's thinking blocks and their signatures) are stored
verbatim: they must go back to the API byte for byte or it rejects them.
"""

from __future__ import annotations

import json
import logging
import os
import secrets
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping

from golem.messages import Block, Effort, Message, Opaque, Text, ToolCall, ToolResult

log = logging.getLogger(__name__)

VERSION = 1
CRASHED_TOOL = (
    "golem stopped before this tool's result was recorded. It may or may not have run: "
    "check its effects before relying on them."
)
RESUMED_NOTE = "[golem was closed or crashed during your previous response; the session has been resumed.]"


class SessionError(Exception):
    pass


# --- the message model as JSON --------------------------------------------------------


def encode_block(block: Block) -> dict[str, Any]:
    match block:
        case Text(text):
            return {"type": "text", "text": text}
        case ToolCall(id, name, input):
            return {"type": "tool_call", "id": id, "name": name, "input": input}
        case ToolResult(tool_call_id, content, is_error):
            # `display` (a diff for the user) isn't kept: it's not part of the conversation.
            return {"type": "tool_result", "tool_call_id": tool_call_id, "content": content, "is_error": is_error}
        case Opaque(provider, data):
            return {"type": "opaque", "provider": provider, "data": data}
        case Effort(level):
            return {"type": "effort", "level": level}
    raise TypeError(f"Can't save block {block!r}")


def decode_block(data: dict[str, Any]) -> Block:
    match data.get("type"):
        case "text":
            return Text(data["text"])
        case "tool_call":
            return ToolCall(data["id"], data["name"], data["input"])
        case "tool_result":
            return ToolResult(data["tool_call_id"], data["content"], data.get("is_error", False))
        case "opaque":
            return Opaque(data["provider"], data["data"])
        case "effort":
            return Effort(data["level"])
    raise SessionError(f"Unknown block type {data.get('type')!r}")


def encode_message(message: Message) -> dict[str, Any]:
    return {"role": message.role, "content": [encode_block(b) for b in message.content]}


def decode_message(data: dict[str, Any]) -> Message:
    if data.get("role") not in ("user", "assistant"):
        raise SessionError(f"Unknown role {data.get('role')!r}")
    return Message(data["role"], [decode_block(b) for b in data["content"]])


# --- writing ------------------------------------------------------------------------


def sessions_dir(env: Mapping[str, str] = os.environ) -> Path:
    base = env.get("XDG_DATA_HOME") or str(Path(env.get("HOME", "~")).expanduser() / ".local" / "share")
    return Path(base) / "golem" / "sessions"


def new_id(now: datetime | None = None) -> str:
    """Sortable by time, readable, and unique enough: 20261205-143012-3f9a."""
    now = now or datetime.now()
    return f"{now:%Y%m%d-%H%M%S}-{secrets.token_hex(2)}"


class Journal:
    """Appends a conversation's changes to its session file.

    The file is created on the first write, so starting golem and leaving
    without saying anything leaves nothing behind. If writing fails (disk full,
    permissions), golem says so once and carries on without saving: losing the
    record is better than losing the session.
    """

    def __init__(self, path: Path, header: dict[str, Any], existing: bool = False):
        self.path = path
        self.header = header
        self._started = existing
        self.failed = False

    @property
    def id(self) -> str:
        return self.header["id"]

    def append(self, message: Message) -> None:
        self._write({"type": "message", "message": encode_message(message)})

    def replace_last(self, message: Message) -> None:
        self._write({"type": "replace_last", "message": encode_message(message)})

    def rewrite(self, messages: list[Message]) -> None:
        self._write({"type": "rewrite", "messages": [encode_message(m) for m in messages]})

    def _write(self, record: dict[str, Any]) -> None:
        if self.failed:
            return
        try:
            lines = []
            if not self._started:
                self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                lines.append(self.header)
            lines.append(record)
            # Conversations hold whatever the model read: keep them private.
            fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
            with os.fdopen(fd, "a", encoding="utf-8") as f:
                f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in lines))
            self._started = True
        except OSError as e:
            self.failed = True
            log.warning("Couldn't save the session to %s (%s); carrying on without saving.", self.path, e)


# --- reading ------------------------------------------------------------------------


@dataclass(frozen=True)
class SessionInfo:
    id: str
    path: Path
    created: str
    cwd: str
    messages: int
    first_prompt: str
    updated: float  # file modification time


def _records(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    lines = path.read_text(encoding="utf-8").split("\n")
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            yield number, json.loads(line)
        except json.JSONDecodeError:
            if number == len(lines):  # no trailing newline: a write cut off by a crash
                log.warning("%s: ignoring an incomplete last line", path)
                return
            raise SessionError(f"{path}:{number}: not valid JSON") from None


def read_session(path: Path) -> tuple[dict[str, Any], list[Message]]:
    """The header and the conversation, replayed from the file."""
    header: dict[str, Any] | None = None
    messages: list[Message] = []
    for number, record in _records(path):
        try:
            match record.get("type"):
                case "session":
                    if record.get("version") != VERSION:
                        raise SessionError(f"unsupported session version {record.get('version')!r}")
                    header = record
                case "message":
                    messages.append(decode_message(record["message"]))
                case "replace_last":
                    if not messages:
                        raise SessionError("replace_last with no message to replace")
                    messages[-1] = decode_message(record["message"])
                case "rewrite":
                    messages = [decode_message(m) for m in record["messages"]]
                case other:
                    raise SessionError(f"unknown record type {other!r}")
        except (KeyError, TypeError) as e:
            raise SessionError(f"{path}:{number}: malformed record ({e})") from None
        except SessionError as e:
            raise SessionError(f"{path}:{number}: {e}") from None
    if header is None:
        raise SessionError(f"{path}: no session header")
    return header, messages


def repair_loaded(messages: list[Message]) -> list[Message]:
    """The messages to append so a conversation cut off mid-turn is valid again.

    If golem died while tools were running, the last message is the model's tool
    calls with no results. Every call needs a result, so each gets an error
    saying we don't know whether it ran.
    """
    if messages and messages[-1].role == "assistant" and messages[-1].tool_calls:
        results: list[Block] = [ToolResult(c.id, CRASHED_TOOL, is_error=True) for c in messages[-1].tool_calls]
        return [Message("user", [*results, Text(RESUMED_NOTE)])]
    return []


def _summary(messages: list[Message], limit: int = 70) -> str:
    for m in messages:
        if m.role == "user" and m.text.strip():
            first = m.text.strip().splitlines()[0]
            return first if len(first) <= limit else first[: limit - 1] + "…"
    return "(nothing said yet)"


class SessionStore:
    def __init__(self, root: Path):
        self.root = root

    def create(self, cwd: Path, provider: str, model: str, now: datetime | None = None) -> Journal:
        session_id = new_id(now)
        header = {
            "type": "session",
            "version": VERSION,
            "id": session_id,
            "created": (now or datetime.now(timezone.utc)).isoformat(timespec="seconds"),
            "cwd": str(cwd.resolve()),
            "provider": provider,
            "model": model,
        }
        return Journal(self.root / f"{session_id}.jsonl", header)

    def list(self, cwd: Path | None = None) -> list[SessionInfo]:
        """Sessions, most recently active first; only those started in `cwd` if given."""
        found = []
        for path in self.root.glob("*.jsonl") if self.root.is_dir() else []:
            try:
                header, messages = read_session(path)
            except (SessionError, OSError) as e:
                log.warning("Skipping %s: %s", path, e)
                continue
            if cwd is not None and header.get("cwd") != str(cwd.resolve()):
                continue
            found.append(SessionInfo(header["id"], path, header.get("created", ""), header.get("cwd", ""),
                                     len(messages), _summary(messages), path.stat().st_mtime))
        return sorted(found, key=lambda s: s.updated, reverse=True)

    def find(self, ref: str, cwd: Path) -> SessionInfo:
        """`latest` (the most recent here), an id, or an unambiguous start of one."""
        if ref == "latest":
            here = self.list(cwd)
            if not here:
                raise SessionError(f"No saved sessions for {cwd.resolve()}. `golem sessions --all` lists every directory's.")
            return here[0]
        matches = [s for s in self.list() if s.id.startswith(ref)]
        if not matches:
            hint = ' To resume the latest session and send a prompt: golem --resume latest "..."' if " " in ref else ""
            raise SessionError(f"No session matching {ref!r}. `golem sessions` lists them.{hint}")
        if len(matches) > 1:
            raise SessionError(f"{ref!r} matches {len(matches)} sessions; give more of the id.")
        return matches[0]

    def resume(self, info: SessionInfo) -> tuple[Journal, list[Message]]:
        header, messages = read_session(info.path)
        return Journal(info.path, header, existing=True), messages

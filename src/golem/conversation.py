"""A conversation that outlives individual turns, and stays valid when one is cut short."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from golem.messages import Block, Message, Text, ToolResult

CANCELLED_TOOL = "Cancelled by the user before this tool finished."
INTERRUPTED_NOTE = "[The user interrupted your previous response.]"


class Journal(Protocol):
    """Somewhere to record changes as they happen (see golem.sessions)."""

    def append(self, message: Message) -> None: ...
    def replace_last(self, message: Message) -> None: ...
    def rewrite(self, messages: list[Message]) -> None: ...


@dataclass
class Conversation:
    messages: list[Message] = field(default_factory=list)
    journal: Journal | None = field(default=None, repr=False, compare=False)

    # Every change goes through these three, so a journal sees all of them.

    def append(self, message: Message) -> None:
        self.messages.append(message)
        if self.journal:
            self.journal.append(message)

    def replace_last(self, message: Message) -> None:
        self.messages[-1] = message
        if self.journal:
            self.journal.replace_last(message)

    def rewrite(self, messages: list[Message]) -> None:
        """Replace the whole history: context management clearing or summarising it.

        Rare by design. Every rewrite throws away the prompt cache, and on models
        that tie thinking to the history it came from, the thinking after the
        first change (see golem.window).
        """
        self.messages[:] = messages  # in place: a running agent holds this list
        if self.journal:
            self.journal.rewrite(messages)

    def add_user_text(self, text: str, extra: list[Block] | None = None) -> None:
        """Your message, and anything sent with it (resources you mentioned)."""
        blocks = [Text(text), *(extra or [])]
        # Both APIs want alternating roles. If the last message is already from
        # the user (tool results, or a turn that never got a reply), add to it.
        # Replace rather than mutate: earlier Requests may hold the old message.
        if self.messages and self.messages[-1].role == "user":
            last = self.messages[-1]
            self.replace_last(Message("user", [*last.content, *blocks]))
        else:
            self.append(Message("user", blocks))

    def repair(self, note: str | None = INTERRUPTED_NOTE) -> None:
        """Make the history valid again after a turn ended abnormally.

        Every tool call must have a result before the next request, and a note
        tells the model that what it was doing was interrupted, since the text it
        was streaming never made it into the history.
        """
        if not self.messages:
            return
        last = self.messages[-1]
        if last.role == "assistant" and last.tool_calls:
            content: list = [ToolResult(c.id, CANCELLED_TOOL, is_error=True) for c in last.tool_calls]
            self.append(Message("user", content + ([Text(note)] if note else [])))
        elif last.role == "user" and note:
            self.replace_last(Message("user", [*last.content, Text(note)]))

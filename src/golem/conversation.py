"""A conversation that outlives individual turns, and stays valid when one is cut short."""

from __future__ import annotations

from dataclasses import dataclass, field

from golem.messages import Message, Text, ToolResult

CANCELLED_TOOL = "Cancelled by the user before this tool finished."
INTERRUPTED_NOTE = "[The user interrupted your previous response.]"


@dataclass
class Conversation:
    messages: list[Message] = field(default_factory=list)

    def add_user_text(self, text: str) -> None:
        # Both APIs want alternating roles. If the last message is already from
        # the user (tool results, or a turn that never got a reply), add to it.
        # Replace rather than mutate: earlier Requests may hold the old message.
        if self.messages and self.messages[-1].role == "user":
            last = self.messages[-1]
            self.messages[-1] = Message("user", [*last.content, Text(text)])
        else:
            self.messages.append(Message.user(text))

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
            self.messages.append(Message("user", content + ([Text(note)] if note else [])))
        elif last.role == "user" and note:
            self.messages[-1] = Message("user", [*last.content, Text(note)])

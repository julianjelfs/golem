"""Server-Sent Events parsing, per the WHATWG spec.

The model APIs use only event and data. MCP's streams are resumable, so they
also need id (to ask for the rest with Last-Event-ID) and retry (how long to
wait before asking).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import AsyncIterator


@dataclass(frozen=True)
class SSEEvent:
    event: str
    data: str
    id: str | None = None  # the last event id seen, as of this event
    retry: int | None = None  # milliseconds, if this event set it


async def iter_sse(lines: AsyncIterator[str]) -> AsyncIterator[SSEEvent]:
    """Turn a stream of lines into events. A blank line ends an event."""
    async for e in iter_sse_with_ids(lines):
        if e.data or e.event != "message":
            yield SSEEvent(e.event, e.data)


async def iter_sse_with_ids(lines: AsyncIterator[str]) -> AsyncIterator[SSEEvent]:
    """Events, including those that only set an id or retry (data ""), so a reader can resume."""
    event = ""
    data: list[str] = []
    last_id: str | None = None
    retry: int | None = None
    touched = False
    async for raw in lines:
        line = raw.rstrip("\r\n")
        if not line:
            if data or touched:
                yield SSEEvent(event or "message", "\n".join(data), last_id, retry)
            event, data, retry, touched = "", [], None, False
            continue
        if line.startswith(":"):  # comment, used as a keep-alive
            continue
        name, _, value = line.partition(":")
        if value.startswith(" "):
            value = value[1:]
        if name == "event":
            event = value
        elif name == "data":
            data.append(value)
        elif name == "id" and "\0" not in value:
            last_id, touched = value, True  # persists: it's the stream's position, not the event's
        elif name == "retry" and value.isdigit():
            retry, touched = int(value), True
    # An event with no terminating blank line is incomplete (the connection
    # dropped mid-event), and the spec says to discard it.

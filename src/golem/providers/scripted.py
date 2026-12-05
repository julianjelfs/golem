"""A provider that replays canned responses. For tests, and for not paying to debug the loop."""

from __future__ import annotations

from typing import AsyncIterator

from golem.messages import Request, Response, StreamEvent
from golem.providers.base import events_from_response


class ScriptedProvider:
    name = "scripted"

    def __init__(self, responses: list[Response]):
        self._responses = list(responses)
        self.requests: list[Request] = []

    async def stream(self, request: Request) -> AsyncIterator[StreamEvent]:
        self.requests.append(request)
        if not self._responses:
            raise RuntimeError("ScriptedProvider ran out of responses")
        async for event in events_from_response(self._responses.pop(0)):
            yield event

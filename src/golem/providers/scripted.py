"""A provider that replays canned responses. For tests, and for not paying to debug the loop."""

from __future__ import annotations

from golem.messages import Request, Response


class ScriptedProvider:
    name = "scripted"

    def __init__(self, responses: list[Response]):
        self._responses = list(responses)
        self.requests: list[Request] = []

    async def complete(self, request: Request) -> Response:
        self.requests.append(request)
        if not self._responses:
            raise RuntimeError("ScriptedProvider ran out of responses")
        return self._responses.pop(0)

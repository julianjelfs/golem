"""The Streamable HTTP transport: a remote MCP server at one URL.

Every message we send is a POST to that URL. What comes back depends:

    a notification or response of ours  -> 202 Accepted, no body
    a request                            -> either application/json: the response,
                                            or text/event-stream: messages (the server's own
                                            requests and notifications), ending with the response

The initialize response may carry an Mcp-Session-Id header; every later
request carries it back, along with MCP-Protocol-Version. A 404 on a request
with a session id means the server has forgotten the session: start a new one.

A GET to the same URL opens a stream for what the server says unprompted
(tools changed, pings). A server that doesn't offer one answers 405.

Streams can be resumed. Events carry ids; if a stream ends before the
response arrives, a GET with Last-Event-ID asks for the rest, after waiting as
long as the stream's `retry` said. (A server may close streams on purpose and
expect this: it saves it holding connections open.)

At the end, a DELETE with the session id tells the server we've gone.

Credentials: static headers from config, or OAuth (golem.mcp.oauth), whose
token goes in Authorization. A 401 means the token was refused: refresh it and
try once more, and failing that someone must log in.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections.abc import Callable
from typing import TYPE_CHECKING

import httpx

from golem.mcp.errors import SESSION_EXPIRED, McpAuthRequired, McpError
from golem.mcp.jsonrpc import Deliver
from golem.mcp.oauth import parse_challenge
from golem.providers.sse import iter_sse_with_ids

if TYPE_CHECKING:
    from golem.mcp.oauth import OAuth

log = logging.getLogger("golem.mcp")

MAX_RESUMES = 5  # attempts to resume one stream before giving up on it
DEFAULT_RETRY = 1.0  # seconds before resuming, if the server didn't say
LISTEN_BACKOFF = (1, 2, 5, 10, 30)  # seconds between reconnecting the unprompted-messages stream


class HttpTransport:
    def __init__(self, url: str, name: str, headers: dict[str, str] | None = None, auth: OAuth | None = None,
                 client: httpx.AsyncClient | None = None):
        self.url = url
        self.name = name
        self.headers = headers or {}
        self.auth = auth
        self.closed = False
        self.session_id: str | None = None
        self.protocol_version: str | None = None
        self._client = client or httpx.AsyncClient(timeout=httpx.Timeout(30.0, read=None))
        self._owns_client = client is None
        self._deliver: Deliver | None = None
        self._on_close: Callable[[str], None] = lambda reason: None
        self._tasks: set[asyncio.Task] = set()
        self._last_error = ""

    def start(self, deliver: Deliver, on_close: Callable[[str], None]) -> None:
        self._deliver, self._on_close = deliver, on_close

    def detail(self) -> str:
        return self._last_error

    def _spawn(self, coro) -> asyncio.Task:
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    # --- HTTP, with credentials ---

    async def _headers(self, accept: str) -> dict[str, str]:
        h = {**self.headers, "Accept": accept}
        if self.session_id:
            h["Mcp-Session-Id"] = self.session_id
        if self.protocol_version:
            h["MCP-Protocol-Version"] = self.protocol_version
        if self.auth and (token := await self.auth.access_token()):
            h["Authorization"] = f"Bearer {token}"
        return h

    async def _open(self, method: str, accept: str, body: dict | None = None,
                    extra: dict[str, str] | None = None) -> httpx.Response:
        """A response with its body unread (it may be a stream). Deals with 401 and 403."""
        for attempt in (1, 2):
            headers = {**await self._headers(accept), **(extra or {})}
            content = json.dumps(body).encode() if body is not None else None
            if content is not None:
                headers["Content-Type"] = "application/json"
            request = self._client.build_request(method, self.url, headers=headers, content=content)
            try:
                response = await self._client.send(request, stream=True)
            except httpx.HTTPError as e:
                self._last_error = f"{type(e).__name__}: {e}"
                raise McpError(f"{self.name}: couldn't reach {self.url}: {self._last_error}") from e
            if response.status_code not in (401, 403):
                return response
            challenge = parse_challenge(response.headers.get("www-authenticate", ""))
            await response.aclose()
            if response.status_code == 403:
                if challenge and challenge.error == "insufficient_scope":
                    raise McpAuthRequired(self.name, f"it needs more access: {challenge.scope or 'more scopes'}",
                                          challenge.scope)
                raise McpError(f"{self.name}: forbidden (403)")
            if attempt == 1 and self.auth and await self.auth.refresh_after_refusal():
                continue  # a fresh token: once more
            raise McpAuthRequired(self.name, "the server refused our credentials" if self.auth and
                                  self.auth.has_tokens() else "", challenge.scope if challenge else None)
        raise AssertionError("unreachable")

    # --- sending ---

    async def send(self, message: dict) -> None:
        if self.closed:
            raise McpError(f"{self.name}: not connected")
        is_request = "method" in message and "id" in message
        response = await self._open("POST", "application/json, text/event-stream", message)
        try:
            status = response.status_code
            if status == 404 and self.session_id:
                self.closed = True
                self._on_close(f"{self.name}: the server ended our session")
                raise McpError(f"{self.name}: the server ended our session", SESSION_EXPIRED)
            if status >= 400:
                text = (await response.aread()).decode("utf-8", "replace")[:300]
                self._last_error = f"HTTP {status}: {text}"
                raise McpError(f"{self.name}: {self._last_error}")
            if message.get("method") == "initialize":
                self.session_id = response.headers.get("mcp-session-id") or self.session_id
            if status == 202 or not is_request:
                return
            ctype = response.headers.get("content-type", "").split(";")[0].strip().lower()
            if ctype == "text/event-stream":
                self._spawn(self._stream(response, message["id"]))
                response = None  # the stream task closes it
                return
            data = json.loads(await response.aread() or b"null")
            for m in data if isinstance(data, list) else [data]:
                if isinstance(m, dict):
                    await self._deliver(m)  # type: ignore[misc]
        finally:
            if response is not None:
                await response.aclose()

    def send_soon(self, message: dict) -> None:
        if self.closed:
            return

        async def send() -> None:
            with contextlib.suppress(Exception):  # nothing to be done if it fails
                await self.send(message)

        self._spawn(send())

    # --- streams ---

    async def _read_stream(self, response: httpx.Response, wanted) -> tuple[bool, str | None, float]:
        """Deliver a stream's messages. Returns (got the response to `wanted`, last event id, retry seconds)."""
        got, last_id, retry = False, None, DEFAULT_RETRY
        try:
            async for event in iter_sse_with_ids(response.aiter_lines()):
                last_id = event.id or last_id
                if event.retry is not None:
                    retry = event.retry / 1000
                if not event.data:
                    continue  # just an id, to resume from
                try:
                    message = json.loads(event.data)
                except json.JSONDecodeError:
                    log.debug("%s: not JSON in stream: %r", self.name, event.data[:200])
                    continue
                for m in message if isinstance(message, list) else [message]:
                    if isinstance(m, dict):
                        got = got or (wanted is not None and m.get("id") == wanted and "method" not in m)
                        await self._deliver(m)  # type: ignore[misc]
        except httpx.HTTPError as e:
            log.debug("%s: stream broke: %s", self.name, e)
        finally:
            await response.aclose()
        return got, last_id, retry

    async def _stream(self, response: httpx.Response, rid) -> None:
        """The stream answering request `rid`: read it, resuming it if it ends too soon."""
        got, last_id, retry = await self._read_stream(response, rid)
        resumes = 0
        while not got and last_id and not self.closed and resumes < MAX_RESUMES:
            resumes += 1
            await asyncio.sleep(retry)
            try:
                response = await self._open("GET", "text/event-stream", extra={"Last-Event-ID": last_id})
            except McpError as e:
                log.debug("%s: couldn't resume: %s", self.name, e)
                break
            if response.status_code != 200:
                await response.aclose()
                break
            more, last_id_now, retry = await self._read_stream(response, rid)
            got, last_id = more, last_id_now or last_id
        if not got and not self.closed:
            # Fail the request now rather than leave it waiting for ever.
            await self._deliver({"jsonrpc": "2.0", "id": rid, "error": {  # type: ignore[misc]
                "code": -32000, "message": "the server's stream ended without an answer"}})

    async def initialized(self, protocol_version: str) -> None:
        self.protocol_version = protocol_version
        self._spawn(self._listen())

    async def _listen(self) -> None:
        """The stream of what the server says unprompted, kept open while we're connected."""
        last_id: str | None = None
        failures = 0
        while not self.closed:
            try:
                response = await self._open("GET", "text/event-stream",
                                            extra={"Last-Event-ID": last_id} if last_id else None)
            except McpError as e:
                log.debug("%s: listening failed: %s", self.name, e)
                response = None
            if response is not None and response.status_code == 405:
                await response.aclose()
                return  # the server doesn't offer one: fine
            if response is not None and response.status_code == 200:
                _, last, retry = await self._read_stream(response, None)
                last_id = last or last_id
                failures = 0
                await asyncio.sleep(retry)
                continue
            if response is not None:
                await response.aclose()
            if failures >= len(LISTEN_BACKOFF):
                log.debug("%s: giving up listening for unprompted messages", self.name)
                return
            await asyncio.sleep(LISTEN_BACKOFF[failures])
            failures += 1

    async def aclose(self) -> None:
        if self.closed and not self._tasks and not self._owns_client:
            return
        was_open = not self.closed
        self.closed = True
        for task in list(self._tasks):
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        if was_open and self.session_id:
            with contextlib.suppress(Exception):  # 405 (it doesn't do that), gone, whatever: we're leaving
                headers = await self._headers("application/json")
                await self._client.delete(self.url, headers=headers, timeout=5.0)
        if self._owns_client:
            await self._client.aclose()

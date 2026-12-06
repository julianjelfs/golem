"""A remote MCP server that wants OAuth, and the authorization server that issues its tokens.

For httpx.MockTransport: `httpx.AsyncClient(transport=httpx.MockTransport(server.handle))`.
Everything at https://mcp.example.test:

    /mcp                                         the MCP endpoint (POST, GET, DELETE)
    /.well-known/oauth-protected-resource/mcp    where to get tokens
    /.well-known/oauth-authorization-server      the authorization server's endpoints
    /register /authorize /token                  dynamic registration, login, tokens

/authorize approves at once and redirects with a code, as if you'd clicked
"allow". Tokens are checked properly: PKCE, the resource they're for, expiry.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import secrets
import time
from urllib.parse import parse_qs, urlencode, urlsplit

import httpx

BASE = "https://mcp.example.test"
URL = BASE + "/mcp"


class FakeRemote:
    def __init__(self, *, token_lifetime: float = 3600, sse_calls: bool = True, offers_listen: bool = True,
                 pkce: bool = True, registration: bool = True, header_points_to_metadata: bool = True):
        self.token_lifetime = token_lifetime
        self.sse_calls = sse_calls
        self.offers_listen = offers_listen
        self.pkce = pkce
        self.registration = registration
        self.header_points_to_metadata = header_points_to_metadata
        self.clients: dict[str, dict] = {}
        self.codes: dict[str, dict] = {}
        self.tokens: dict[str, float] = {}  # access token -> expiry
        self.refresh_tokens: set[str] = set()
        self.sessions: set[str] = set()
        self.log: list[tuple[str, str, dict]] = []  # (method, path, what) for tests to inspect
        self.received: list[dict] = []  # JSON-RPC messages
        self.listeners: list[asyncio.Queue] = []
        self.replay: dict[str, list[dict]] = {}  # stream id -> messages not yet delivered
        self.deleted: list[str] = []
        self.required_scope = "read write"
        self.resources = [{"uri": "notes://today", "name": "Today's notes", "mimeType": "text/markdown"}]
        self.tool_names = ["echo", "drop", "nudge", "whoami"]

    # --- OAuth ---

    def _challenge(self, error: str | None = None) -> str:
        parts = ['Bearer realm="fake"']
        if self.header_points_to_metadata:
            parts.append(f'resource_metadata="{BASE}/.well-known/oauth-protected-resource/mcp"')
        parts.append(f'scope="{self.required_scope}"')
        if error:
            parts.append(f'error="{error}"')
        return ", ".join(parts)

    def _authorized(self, request: httpx.Request) -> bool:
        auth = request.headers.get("authorization", "")
        token = auth.removeprefix("Bearer ") if auth.startswith("Bearer ") else None
        return token is not None and self.tokens.get(token, 0) > time.time()

    def _issue(self, scope: str) -> dict:
        access, refresh = secrets.token_hex(8), secrets.token_hex(8)
        self.tokens[access] = time.time() + self.token_lifetime
        self.refresh_tokens.add(refresh)
        return {"access_token": access, "token_type": "Bearer", "expires_in": self.token_lifetime,
                "refresh_token": refresh, "scope": scope}

    async def _oauth(self, request: httpx.Request, path: str) -> httpx.Response | None:
        if path == "/.well-known/oauth-protected-resource/mcp":
            return httpx.Response(200, json={"resource": URL, "authorization_servers": [BASE],
                                             "scopes_supported": ["read", "write"]})
        if path == "/.well-known/oauth-authorization-server":
            meta = {"issuer": BASE, "authorization_endpoint": BASE + "/authorize", "token_endpoint": BASE + "/token",
                    "token_endpoint_auth_methods_supported": ["none"],
                    "code_challenge_methods_supported": ["S256"] if self.pkce else []}
            if self.registration:
                meta["registration_endpoint"] = BASE + "/register"
            return httpx.Response(200, json=meta)
        if path == "/register":
            body = json.loads(request.content)
            client_id = "client-" + secrets.token_hex(4)
            self.clients[client_id] = body
            self.log.append(("POST", path, body))
            return httpx.Response(201, json={"client_id": client_id, "token_endpoint_auth_method": "none",
                                             "redirect_uris": body["redirect_uris"]})
        if path == "/authorize":
            q = {k: v[0] for k, v in parse_qs(urlsplit(str(request.url)).query).items()}
            self.log.append(("GET", path, q))
            if q.get("client_id") not in self.clients and not q.get("client_id", "").startswith("configured"):
                return httpx.Response(400, text="unknown client")
            code = secrets.token_hex(6)
            self.codes[code] = q
            return httpx.Response(302, headers={"Location": f"{q['redirect_uri']}?{urlencode({'code': code, 'state': q['state']})}"})
        if path == "/token":
            form = {k: v[0] for k, v in parse_qs(request.content.decode()).items()}
            self.log.append(("POST", path, form))
            if form.get("resource") != URL:
                return httpx.Response(400, json={"error": "invalid_target"})
            if form["grant_type"] == "authorization_code":
                asked = self.codes.pop(form.get("code", ""), None)
                if asked is None or asked["redirect_uri"] != form.get("redirect_uri"):
                    return httpx.Response(400, json={"error": "invalid_grant"})
                digest = base64.urlsafe_b64encode(hashlib.sha256(form["code_verifier"].encode()).digest()).rstrip(b"=")
                if digest.decode() != asked["code_challenge"]:
                    return httpx.Response(400, json={"error": "invalid_grant", "error_description": "PKCE"})
                return httpx.Response(200, json=self._issue(asked.get("scope", "")))
            if form["grant_type"] == "refresh_token":
                if form.get("refresh_token") not in self.refresh_tokens:
                    return httpx.Response(400, json={"error": "invalid_grant"})
                self.refresh_tokens.discard(form["refresh_token"])  # rotated
                return httpx.Response(200, json=self._issue("read write"))
        return None

    # --- MCP ---

    async def handle(self, request: httpx.Request) -> httpx.Response:
        path = urlsplit(str(request.url)).path
        if (response := await self._oauth(request, path)) is not None:
            return response
        if path != "/mcp":
            return httpx.Response(404)
        if not self._authorized(request):
            self.log.append((request.method, path, {"refused": True}))
            return httpx.Response(401, headers={"WWW-Authenticate": self._challenge()})
        session = request.headers.get("mcp-session-id")
        if request.method == "DELETE":
            self.deleted.append(session or "")
            self.sessions.discard(session or "")
            return httpx.Response(200)
        if request.method == "GET":
            return self._get(request, session)
        message = json.loads(request.content)
        self.received.append({**message, "_headers": dict(request.headers)})
        if message.get("method") != "initialize" and session not in self.sessions:
            return httpx.Response(404 if session else 400)
        if "id" not in message or "method" not in message:
            return httpx.Response(202)
        result = self._result(message)
        if message["method"] == "initialize":
            sid = secrets.token_hex(6)
            self.sessions.add(sid)
            return httpx.Response(200, headers={"Mcp-Session-Id": sid}, json=result)
        if message["method"] == "tools/call" and self.sse_calls:
            return self._call_stream(message, result)
        return httpx.Response(200, json=result)

    def _result(self, m: dict) -> dict:
        rid, method, params = m["id"], m["method"], m.get("params") or {}
        match method:
            case "initialize":
                r = {"protocolVersion": "2025-11-25", "serverInfo": {"name": "fake-remote", "version": "2.0"},
                     "capabilities": {"tools": {"listChanged": True}, "resources": {}, "prompts": {}}}
            case "tools/list":
                r = {"tools": [{"name": n, "description": f"The {n} tool.", "inputSchema": {"type": "object"}}
                               for n in self.tool_names]}
            case "tools/call":
                args = params.get("arguments") or {}
                text = {"echo": lambda: args.get("text", ""), "whoami": lambda: "a fake user"}.get(
                    params["name"], lambda: params["name"] + " done")()
                r = {"content": [{"type": "text", "text": text}]}
            case "resources/list":
                r = {"resources": self.resources}
            case "resources/read":
                if params["uri"] != "notes://today":
                    return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32002, "message": "Resource not found"}}
                r = {"contents": [{"uri": "notes://today", "mimeType": "text/markdown", "text": "- buy milk"}]}
            case "prompts/list":
                r = {"prompts": [{"name": "review", "description": "Review something",
                                  "arguments": [{"name": "thing", "required": True}]}]}
            case "prompts/get":
                thing = (params.get("arguments") or {}).get("thing", "?")
                r = {"messages": [{"role": "user", "content": {"type": "text", "text": f"Please review {thing}."}}]}
            case _:
                return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": "no"}}
        return {"jsonrpc": "2.0", "id": rid, "result": r}

    def _call_stream(self, message: dict, result: dict) -> httpx.Response:
        name = message["params"]["name"]
        stream = secrets.token_hex(4)
        events: list[str] = [f"id: {stream}-0\ndata: \n\n"]  # the priming event the spec suggests
        if name == "nudge":  # something unprompted on the way, before the answer
            events.append(f"id: {stream}-1\ndata: {json.dumps({'jsonrpc': '2.0', 'method': 'notifications/message', 'params': {'level': 'info', 'data': 'working'}})}\n\n")
        if name == "drop":
            # Close the stream before answering; the client must come back for it.
            self.replay[f"{stream}-0"] = [result]
            events.append("retry: 10\n\n")
        else:
            events.append(f"id: {stream}-2\ndata: {json.dumps(result)}\n\n")

        async def body():
            for e in events:
                yield e.encode()

        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=body())

    def _get(self, request: httpx.Request, session: str | None) -> httpx.Response:
        last = request.headers.get("last-event-id")
        if last:
            self.log.append(("GET", "/mcp", {"Last-Event-ID": last}))
            pending = self.replay.pop(last, [])

            async def replay():
                for i, m in enumerate(pending):
                    yield f"id: {last}-r{i}\ndata: {json.dumps(m)}\n\n".encode()

            return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=replay())
        if not self.offers_listen:
            return httpx.Response(405)
        queue: asyncio.Queue = asyncio.Queue()
        self.listeners.append(queue)

        async def listen():
            yield b": listening\n\n"
            while True:
                m = await queue.get()
                yield f"data: {json.dumps(m)}\n\n".encode()

        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=listen())

    def push(self, message: dict) -> None:
        """Say something unprompted, on every open GET stream."""
        for q in self.listeners:
            q.put_nowait(message)

    def forget_sessions(self) -> None:
        self.sessions.clear()

    def expire_tokens(self) -> None:
        self.tokens = {t: 0 for t in self.tokens}


def client(server: FakeRemote) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(server.handle))


def browser(server: FakeRemote):
    """Stands in for you in the browser: follow the authorize URL to golem's callback."""
    tasks = []
    loop = asyncio.get_running_loop()

    def open_browser(url: str) -> None:  # called from a thread, as a real browser would be
        async def go():
            async with client(server) as fake:
                r = await fake.get(url)
            async with httpx.AsyncClient() as real:  # the callback is a real socket on 127.0.0.1
                await real.get(r.headers["location"])

        tasks.append(asyncio.run_coroutine_threadsafe(go(), loop))

    open_browser.tasks = tasks  # type: ignore[attr-defined]
    return open_browser

"""OAuth for remote MCP servers, per the MCP authorization spec.

The server is an OAuth *resource server*; someone else, the *authorization
server*, hands out tokens for it. golem is a public client: it has no secret
of its own, so it proves continuity with PKCE instead. Logging in:

 1. Ask the server for something without a token. It answers 401 with
    `WWW-Authenticate: Bearer resource_metadata="...", scope="..."`.
 2. Fetch that Protected Resource Metadata (RFC 9728), or look for it at the
    well-known URLs if the header didn't say. It names the authorization
    server(s) and the canonical URI of this resource.
 3. Fetch the authorization server's metadata (RFC 8414, or OpenID Connect
    discovery): its endpoints, and whether it does PKCE with S256. If it
    doesn't say it does, stop: the spec says a client must.
 4. Get a client id: one configured for this server (servers like GitHub's
    want an app registered by hand), or one from Dynamic Client Registration
    (RFC 7591) if the server offers it. (The newer alternative, a Client ID
    Metadata Document, means hosting a JSON file at an HTTPS URL: not
    something a command-line tool on your laptop can do.)
 5. Open the browser at the authorization endpoint with a PKCE challenge, a
    random state, the scopes, and `resource` (RFC 8707: the token is for this
    server and no other). Listen on 127.0.0.1 for the redirect back.
 6. Swap the code, and the PKCE verifier, for tokens.

Then every request carries `Authorization: Bearer <token>`. Before it expires
golem refreshes it; a 401 also prompts a refresh, and failing that, a new
login. Logging in needs a person and a browser, so it never happens in the
middle of a turn: the server is reported as needing it, and `golem mcp login
NAME` (or /mcp login NAME) does it.

Tokens are stored in golem's data directory, one file per server, readable
only by you: the same arrangement as gh and npm. A token is only ever sent to
the server it was issued for.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import json
import logging
import os
import re
import secrets
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlencode, urlsplit

import httpx

from golem.mcp.errors import McpError

log = logging.getLogger("golem.mcp")

LOGIN_TIMEOUT = 300.0  # seconds to wait for you to finish in the browser
EXPIRY_MARGIN = 60.0  # refresh this long before a token expires
_PARAM = re.compile(r'([A-Za-z_][A-Za-z0-9_-]*)\s*=\s*("(?:[^"\\]|\\.)*"|[^\s,]+)')


# --- what the server said ---------------------------------------------------------------


@dataclass(frozen=True)
class Challenge:
    resource_metadata: str | None = None
    scope: str | None = None
    error: str | None = None


def parse_challenge(header: str) -> Challenge | None:
    """The Bearer challenge in a WWW-Authenticate header, if there is one."""
    m = re.search(r"\bBearer\b", header, re.I)
    if not m:
        return None
    params = {k.lower(): v[1:-1].replace('\\"', '"') if v.startswith('"') else v
              for k, v in _PARAM.findall(header[m.end():])}
    return Challenge(params.get("resource_metadata"), params.get("scope"), params.get("error"))


# --- discovery ---------------------------------------------------------------------------------


def _origin(url: str) -> str:
    p = urlsplit(url)
    return f"{p.scheme}://{p.netloc}"


def _same_resource(resource: str, server_url: str) -> bool:
    """The metadata must be about this server: the same URL, or a prefix of it on the same origin."""
    a, b = resource.rstrip("/"), server_url.rstrip("/")
    return a == b or (_origin(a) == _origin(b) and b.startswith(a + "/"))


async def _get_json(http: httpx.AsyncClient, url: str) -> dict | None:
    try:
        r = await http.get(url, headers={"Accept": "application/json"})
    except httpx.HTTPError as e:
        log.debug("%s: %s", url, e)
        return None
    if r.status_code != 200:
        return None
    with contextlib.suppress(ValueError):
        data = r.json()
        return data if isinstance(data, dict) else None
    return None


async def resource_metadata(http: httpx.AsyncClient, server_url: str, challenge: Challenge | None) -> dict:
    """Protected Resource Metadata (RFC 9728): who issues tokens for this server."""
    if challenge and challenge.resource_metadata:
        candidates = [challenge.resource_metadata]
    else:
        path = urlsplit(server_url).path.rstrip("/")
        base = _origin(server_url) + "/.well-known/oauth-protected-resource"
        candidates = [base + path, base] if path else [base]
    for url in candidates:
        if (data := await _get_json(http, url)) is None:
            continue
        if not data.get("authorization_servers"):
            raise McpError(f"{url} names no authorization server")
        if data.get("resource") and not _same_resource(data["resource"], server_url):
            raise McpError(f"{url} is about {data['resource']}, not {server_url}: not trusting it")
        return data
    raise McpError(f"couldn't find how to log in to {server_url} (no protected resource metadata at "
                   f"{', '.join(candidates)})")


async def server_metadata(http: httpx.AsyncClient, issuer: str) -> dict:
    """Authorization server metadata (RFC 8414), or OpenID Connect discovery, in the order the spec gives."""
    origin, path = _origin(issuer), urlsplit(issuer).path.rstrip("/")
    if path:
        candidates = [f"{origin}/.well-known/oauth-authorization-server{path}",
                      f"{origin}/.well-known/openid-configuration{path}",
                      f"{origin}{path}/.well-known/openid-configuration"]
    else:
        candidates = [f"{origin}/.well-known/oauth-authorization-server", f"{origin}/.well-known/openid-configuration"]
    for url in candidates:
        if (data := await _get_json(http, url)) is None:
            continue
        for key in ("authorization_endpoint", "token_endpoint"):
            if not data.get(key):
                raise McpError(f"{url} has no {key}")
        if "S256" not in data.get("code_challenge_methods_supported", []):
            raise McpError(f"{issuer} doesn't say it supports PKCE (S256), so golem can't log in safely")
        return data
    raise McpError(f"couldn't find the authorization server's metadata for {issuer} (tried {', '.join(candidates)})")


# --- the browser's way back ---------------------------------------------------------------------------


PAGE = (b"HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nConnection: close\r\n\r\n"
        b"<!doctype html><title>golem</title><p>%s You can close this window.</p>")


class Callback:
    """Listens on 127.0.0.1 for the authorization server's redirect, and takes the code from it."""

    def __init__(self, server: asyncio.Server, port: int):
        self.server = server
        self.port = port
        self.result: asyncio.Future[dict[str, str]] = asyncio.get_running_loop().create_future()

    @property
    def redirect_uri(self) -> str:
        return f"http://127.0.0.1:{self.port}/callback"

    @classmethod
    async def listen(cls, port: int = 0) -> Callback:
        holder: list[Callback] = []

        async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            try:
                line = (await asyncio.wait_for(reader.readline(), 10)).decode("latin-1")
                target = line.split(" ")[1] if line.count(" ") >= 2 else ""
                if urlsplit(target).path == "/callback" and not holder[0].result.done():
                    params = {k: v[0] for k, v in parse_qs(urlsplit(target).query).items()}
                    holder[0].result.set_result(params)
                    message = b"Logged in." if "code" in params else b"That didn't work; see golem for why."
                else:
                    message = b"Nothing here."
                writer.write(PAGE % message)
                await writer.drain()
            except (asyncio.TimeoutError, ConnectionError, IndexError):
                pass
            finally:
                writer.close()

        try:
            server = await asyncio.start_server(handle, "127.0.0.1", port)
        except OSError as e:
            raise McpError(f"can't listen on 127.0.0.1:{port} for the login redirect: {e}") from e
        callback = cls(server, server.sockets[0].getsockname()[1])
        holder.append(callback)
        return callback

    async def wait(self, state: str, timeout: float = LOGIN_TIMEOUT) -> str:
        try:
            params = await asyncio.wait_for(asyncio.shield(self.result), timeout)
        except asyncio.TimeoutError:
            raise McpError(f"no login after {timeout:.0f}s; giving up") from None
        if params.get("state") != state:
            raise McpError("the login redirect didn't carry our state: not using it")
        if "error" in params:
            raise McpError(f"login refused: {params['error']} {params.get('error_description', '')}".strip())
        if not params.get("code"):
            raise McpError("the login redirect had no code in it")
        return params["code"]

    async def aclose(self) -> None:
        self.server.close()
        await self.server.wait_closed()


def pkce() -> tuple[str, str]:
    """A verifier, and its S256 challenge."""
    verifier = secrets.token_urlsafe(64)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
    return verifier, challenge


# --- storing what we got ------------------------------------------------------------------------------


def tokens_dir(env: Mapping[str, str] = os.environ) -> Path:
    base = env.get("XDG_DATA_HOME") or str(Path(env.get("HOME", "~")).expanduser() / ".local" / "share")
    return Path(base) / "golem" / "mcp-auth"


class TokenStore:
    """One JSON file per server URL, readable only by you."""

    def __init__(self, directory: Path | None = None):
        self.directory = directory or tokens_dir()

    def _path(self, key: str) -> Path:
        return self.directory / (hashlib.sha256(key.encode()).hexdigest()[:24] + ".json")

    def load(self, key: str) -> dict | None:
        with contextlib.suppress(OSError, ValueError):
            data = json.loads(self._path(key).read_text("utf-8"))
            return data if isinstance(data, dict) and data.get("server_url") == key else None
        return None

    def save(self, key: str, data: dict) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        os.chmod(self.directory, 0o700)
        path = self._path(key)
        tmp = path.with_suffix(".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump({**data, "server_url": key}, f, indent=1)
        os.replace(tmp, path)

    def delete(self, key: str) -> bool:
        try:
            self._path(key).unlink()
            return True
        except FileNotFoundError:
            return False


# --- the client -----------------------------------------------------------------------------------------


class OAuth:
    """Tokens for one server: using them, refreshing them, and getting them in the first place."""

    def __init__(self, server: str, url: str, store: TokenStore | None = None, *,
                 client_id: str | None = None, client_secret: str | None = None, scopes: tuple[str, ...] = (),
                 callback_port: int | None = None, http: httpx.AsyncClient | None = None,
                 clock: Callable[[], float] = time.time):
        self.server = server
        self.url = url
        self.store = store or TokenStore()
        self.client_id = client_id
        self.client_secret = client_secret
        self.scopes = scopes
        self.callback_port = callback_port
        self.http = http
        self.clock = clock
        self._refreshing: asyncio.Lock | None = None

    def _http(self) -> httpx.AsyncClient:
        return self.http or httpx.AsyncClient(timeout=30.0)

    async def _close_http(self, http: httpx.AsyncClient) -> None:
        if http is not self.http:
            await http.aclose()

    def stored(self) -> dict:
        return self.store.load(self.url) or {}

    def has_tokens(self) -> bool:
        return bool(self.stored().get("access_token"))

    async def access_token(self) -> str | None:
        data = self.stored()
        token = data.get("access_token")
        expires = data.get("expires_at")
        if token and expires and expires - EXPIRY_MARGIN < self.clock() and data.get("refresh_token"):
            if await self.refresh():
                token = self.stored().get("access_token")
        return token

    async def refresh_after_refusal(self) -> bool:
        """The server refused our token. True if a refresh got us a new one worth trying."""
        return bool(self.stored().get("refresh_token")) and await self.refresh()

    async def refresh(self) -> bool:
        self._refreshing = self._refreshing or asyncio.Lock()
        async with self._refreshing:  # several calls at once: one refresh
            data = self.stored()
            if not data.get("refresh_token"):
                return False
            if data.get("refreshed_at", 0) > self.clock() - 5:
                return True  # someone else just did
            form = {"grant_type": "refresh_token", "refresh_token": data["refresh_token"], "resource": data["resource"]}
            http = self._http()
            try:
                tokens = await self._token_request(http, data, form)
            except McpError as e:
                log.info("%s: refreshing the token failed: %s", self.server, e)
                self.store.save(self.url, {k: v for k, v in data.items()
                                           if k not in ("access_token", "refresh_token", "expires_at")})
                return False
            finally:
                await self._close_http(http)
            self.store.save(self.url, {**data, **self._keep(tokens, data), "refreshed_at": self.clock()})
            return True

    def _keep(self, tokens: dict, previous: dict) -> dict:
        if not tokens.get("access_token"):
            raise McpError("the token response had no access_token")
        out = {"access_token": tokens["access_token"],
               "refresh_token": tokens.get("refresh_token") or previous.get("refresh_token"),  # may not rotate
               "scope": tokens.get("scope") or previous.get("scope")}
        out["expires_at"] = self.clock() + float(tokens["expires_in"]) if tokens.get("expires_in") else None
        return out

    async def _token_request(self, http: httpx.AsyncClient, client: dict, form: dict) -> dict:
        form = {**form, "client_id": client["client_id"]}
        auth = None
        secret = client.get("client_secret")
        if secret:
            if client.get("auth_method") == "client_secret_post":
                form["client_secret"] = secret
            else:
                auth = httpx.BasicAuth(client["client_id"], secret)
        try:
            r = await http.post(client["token_endpoint"], data=form, auth=auth, headers={"Accept": "application/json"})
        except httpx.HTTPError as e:
            raise McpError(f"couldn't reach {client['token_endpoint']}: {e}") from e
        try:
            body = r.json()
        except ValueError:
            body = {k: v[0] for k, v in parse_qs(r.text).items()}  # some (GitHub) answer form-encoded
        if r.status_code != 200 or "error" in body:
            raise McpError(f"the token endpoint said {r.status_code}: {body.get('error', '')} "
                           f"{body.get('error_description', '')}".strip())
        return body

    async def probe(self, http: httpx.AsyncClient) -> Challenge | None:
        """Ask the server for something with no token, to see what it wants. None: it didn't refuse."""
        body = {"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {
            "protocolVersion": "2025-11-25", "capabilities": {}, "clientInfo": {"name": "golem", "version": "0.1"}}}
        try:
            r = await http.post(self.url, json=body, headers={"Accept": "application/json, text/event-stream"})
        except httpx.HTTPError as e:
            raise McpError(f"couldn't reach {self.url}: {e}") from e
        if r.status_code not in (401, 403):
            return None
        return parse_challenge(r.headers.get("www-authenticate", "")) or Challenge()

    async def login(self, open_browser: Callable[[str], Any], say: Callable[[str], None],
                    scope: str | None = None) -> str:
        """The whole dance. Returns what was granted."""
        http = self._http()
        callback: Callback | None = None
        try:
            challenge = await self.probe(http)
            if challenge is None and not scope:
                return "nothing: it didn't ask for credentials"
            prm = await resource_metadata(http, self.url, challenge)
            issuer = prm["authorization_servers"][0]
            meta = await server_metadata(http, issuer)
            resource = prm.get("resource") or self.url
            wanted = scope or (challenge.scope if challenge else None) or " ".join(self.scopes) \
                or " ".join(prm.get("scopes_supported") or []) or None

            previous = self.stored()
            port = self.callback_port or (previous.get("port") if previous.get("issuer") == issuer else 0) or 0
            try:
                callback = await Callback.listen(port)
            except McpError:
                if self.callback_port:
                    raise
                callback = await Callback.listen(0)  # the old port's taken: a new one, and a new registration
            client = await self._client(http, meta, issuer, callback.redirect_uri, previous)

            verifier, challenge_s256 = pkce()
            state = secrets.token_urlsafe(24)
            query = {"response_type": "code", "client_id": client["client_id"], "redirect_uri": callback.redirect_uri,
                     "code_challenge": challenge_s256, "code_challenge_method": "S256", "state": state,
                     "resource": resource, **({"scope": wanted} if wanted else {})}
            url = meta["authorization_endpoint"] + ("&" if "?" in meta["authorization_endpoint"] else "?") + urlencode(query)
            say(f"Opening your browser to log in to {self.server}. If it doesn't open, go to:\n{url}")
            # In a thread, and not waited for: some browsers (lynx, or a BROWSER command) don't return
            # until the page is done, and the page can't be done until we answer the redirect.
            opening = asyncio.ensure_future(asyncio.to_thread(open_browser, url))
            opening.add_done_callback(lambda f: f.cancelled() or f.exception())  # its failures don't matter
            code = await callback.wait(state)
            tokens = await self._token_request(http, client, {
                "grant_type": "authorization_code", "code": code, "redirect_uri": callback.redirect_uri,
                "code_verifier": verifier, "resource": resource})
            self.store.save(self.url, {**client, "issuer": issuer, "resource": resource, "port": callback.port,
                                       **self._keep(tokens, {})})
            return self.stored().get("scope") or wanted or "access"
        finally:
            if callback is not None:
                await callback.aclose()
            await self._close_http(http)

    async def _client(self, http: httpx.AsyncClient, meta: dict, issuer: str, redirect_uri: str, previous: dict) -> dict:
        """Who we are to the authorization server: configured, remembered, or newly registered."""
        base = {"token_endpoint": meta["token_endpoint"]}
        methods = meta.get("token_endpoint_auth_methods_supported") or ["client_secret_basic"]
        if self.client_id:
            method = "client_secret_basic" if "client_secret_basic" in methods else "client_secret_post"
            return {**base, "client_id": self.client_id, "client_secret": self.client_secret, "auth_method": method,
                    "redirect_uri": redirect_uri}
        if previous.get("issuer") == issuer and previous.get("redirect_uri") == redirect_uri and previous.get("client_id"):
            return {**base, **{k: previous[k] for k in ("client_id", "client_secret", "auth_method", "redirect_uri")
                               if k in previous}}
        if not meta.get("registration_endpoint"):
            raise McpError(f"{issuer} doesn't let clients register themselves: register an OAuth app there with "
                           f"redirect URI {redirect_uri}, then set client_id (and callback_port = "
                           f"{urlsplit(redirect_uri).port}, and client_secret if it needs one) for {self.server}")
        public = "none" in methods
        registration = {"client_name": "golem", "redirect_uris": [redirect_uri],
                        "grant_types": ["authorization_code", "refresh_token"], "response_types": ["code"],
                        "token_endpoint_auth_method": "none" if public else methods[0]}
        try:
            r = await http.post(meta["registration_endpoint"], json=registration)
        except httpx.HTTPError as e:
            raise McpError(f"couldn't register with {issuer}: {e}") from e
        if r.status_code not in (200, 201):
            raise McpError(f"{issuer} refused to register golem: {r.status_code} {r.text[:200]}")
        got = r.json()
        return {**base, "client_id": got["client_id"], "client_secret": got.get("client_secret"),
                "auth_method": got.get("token_endpoint_auth_method", registration["token_endpoint_auth_method"]),
                "redirect_uri": redirect_uri}

    def logout(self) -> bool:
        return self.store.delete(self.url)

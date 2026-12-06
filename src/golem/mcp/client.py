"""MCP servers, and what they offer: tools for the model, resources and prompts for you.

The conversation with a server, whichever transport carries it:

    -> initialize {protocolVersion, capabilities, clientInfo}
    <- {protocolVersion, capabilities, serverInfo}   the version it speaks; we check we do too
    -> notifications/initialized
    -> tools/list, resources/list, prompts/list (each following nextCursor), as it offers them
    -> tools/call, resources/read, prompts/get  ...as needed
    <- notifications/{tools,resources,prompts}/list_changed   list that again
    -> notifications/cancelled {requestId}   when we give up on a call (timeout, Ctrl-C)

Each tool joins the registry as mcp__<server>__<tool>, with the schema the
server gave, and goes through permissions like any other. Resources are the
server's data (files, pages, records): you pull one into a prompt with
@server:uri, and the model can list and read them with mcp_list_resources and
mcp_read_resource. Prompts are the server's canned requests: /mcp prompt.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from golem.mcp.config import ServerConfig, server_headers
from golem.mcp.errors import SESSION_EXPIRED, McpAuthRequired, McpError
from golem.mcp.http import HttpTransport
from golem.mcp.jsonrpc import Connection, StdioTransport, Transport
from golem.mcp.oauth import OAuth, TokenStore
from golem.messages import Text, ToolSpec
from golem.tools import Tool, ToolOutput, ToolRegistry

log = logging.getLogger("golem.mcp")

PROTOCOL_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")  # newest first
CLIENT_INFO = {"name": "golem", "version": "0.1"}
MAX_RESTARTS, RESTART_WINDOW = 3, 300.0
MAX_TOOL_NAME = 64  # what the strictest provider allows
MAX_RESOURCE_CHARS = 100_000  # of one resource pulled into a prompt
READ_TIMEOUT = 60.0  # seconds, for reading a resource or prompt outside a turn
LISTS = {"tools": "tools", "resources": "resources", "prompts": "prompts"}  # capability -> list method prefix


@dataclass
class McpServer:
    config: ServerConfig
    root: Path
    on_change: Callable[[McpServer], None] = lambda server: None
    environ: Any = field(default_factory=lambda: os.environ)
    store: TokenStore | None = None
    http: Any = None  # an httpx.AsyncClient to use, for tests
    state: str = "stopped"  # stopped | running | failed | needs_login
    error: str = ""
    tools: list[dict] = field(default_factory=list)
    resources: list[dict] = field(default_factory=list)
    prompts: list[dict] = field(default_factory=list)
    server_info: dict = field(default_factory=dict)
    protocol_version: str = ""
    capabilities: dict = field(default_factory=dict)
    needed_scope: str | None = None  # what a 403 said it wants, for the next login
    _conn: Connection | None = None
    _starts: list[float] = field(default_factory=list)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    _refresh: dict[str, asyncio.Task] = field(default_factory=dict)

    def __post_init__(self) -> None:
        c = self.config
        uses_header = any(k.lower() == "authorization" for k, _ in c.headers)
        self.auth = OAuth(
            c.name, c.url, self.store, client_id=c.client_id,
            client_secret=self._secret(), scopes=c.scopes, callback_port=c.callback_port, http=self.http,
        ) if c.remote and c.oauth and not uses_header else None

    def _secret(self) -> str | None:
        from golem.mcp.config import expand

        if not self.config.client_secret:
            return None
        try:
            return expand(self.name, "client_secret", self.config.client_secret, self.environ)
        except McpError:
            return None  # reported when it's needed

    @property
    def name(self) -> str:
        return self.config.name

    @property
    def running(self) -> bool:
        return self._conn is not None and not self._conn.closed

    async def start(self) -> None:
        """Connect (if we aren't), shake hands and list what it offers."""
        async with self._lock:
            if self.running:
                return
            now = time.monotonic()
            self._starts = [t for t in self._starts if now - t < RESTART_WINDOW] + [now]
            if len(self._starts) > MAX_RESTARTS + 1:
                self.state = "failed"
                raise McpError(f"{self.name}: failed {MAX_RESTARTS} times in {RESTART_WINDOW / 60:.0f} minutes; "
                               "not starting it again" + (f" (last: {self.error})" if self.error else ""))
            if self._conn is not None:
                await self._conn.aclose()  # the remains of the last one
                self._conn = None
            try:
                self._conn = Connection(await self._transport(), self.name, self._notified)
                await self._handshake()
                for kind in LISTS:
                    setattr(self, kind, await self._list(kind))
            except BaseException as e:
                detail = self._conn.transport.detail() if self._conn else ""
                if isinstance(e, McpAuthRequired):
                    self.state, self.error, self.needed_scope = "needs_login", str(e), e.scope
                    self._starts.pop()  # not a crash
                elif isinstance(e, asyncio.TimeoutError):
                    self.state, self.error = "failed", f"no answer within {self.config.startup_timeout:.0f}s (startup_timeout)"
                else:
                    self.state = "failed"
                    self.error = str(e) if isinstance(e, McpError) else f"{type(e).__name__}: {e}"
                if detail and detail not in self.error and not isinstance(e, McpAuthRequired):
                    self.error += f" | {detail}"
                if self._conn is not None:
                    await self._conn.aclose()
                if isinstance(e, McpAuthRequired):
                    raise
                if isinstance(e, (McpError, OSError, asyncio.TimeoutError)):
                    raise McpError(f"{self.name}: couldn't start: {self.error}") from e
                raise
            self.state, self.error = "running", ""

    async def _transport(self) -> Transport:
        c = self.config
        if c.remote:
            return HttpTransport(c.url, c.name, server_headers(c, self.environ), self.auth, self.http)  # type: ignore[arg-type]
        return await StdioTransport.spawn(c, self.root, self.environ)

    async def _handshake(self) -> None:
        assert self._conn is not None
        result = await self._conn.request("initialize", {
            "protocolVersion": PROTOCOL_VERSIONS[0], "capabilities": {}, "clientInfo": CLIENT_INFO,
        }, timeout=self.config.startup_timeout, cancellable=False)  # the spec: never cancel initialize
        version = result.get("protocolVersion")
        if version not in PROTOCOL_VERSIONS:
            raise McpError(f"it speaks MCP {version!r}; golem speaks {', '.join(PROTOCOL_VERSIONS)}")
        self.protocol_version = version
        self.server_info = result.get("serverInfo") or {}
        self.capabilities = result.get("capabilities") or {}
        await self._conn.notify("notifications/initialized")
        await self._conn.transport.initialized(version)

    async def _list(self, kind: str) -> list[dict]:
        if kind not in self.capabilities:
            return []
        assert self._conn is not None
        items: list[dict] = []
        cursor = None
        for _ in range(100):  # a server that pages for ever isn't worth waiting for
            result = await self._conn.request(f"{LISTS[kind]}/list", {"cursor": cursor} if cursor else None,
                                              timeout=self.config.startup_timeout)
            items += [x for x in result.get(kind, []) if isinstance(x, dict) and (x.get("name") or x.get("uri"))]
            cursor = result.get("nextCursor")
            if not cursor:
                break
        return items

    def _notified(self, method: str, params: dict) -> None:
        if m := re.fullmatch(r"notifications/(tools|resources|prompts)/list_changed", method):
            kind = m.group(1)
            if kind not in self._refresh or self._refresh[kind].done():
                self._refresh[kind] = asyncio.create_task(self._relist(kind))
        elif method == "notifications/message":
            log.info("%s: %s", self.name, params.get("data"))

    async def _relist(self, kind: str) -> None:
        try:
            setattr(self, kind, await self._list(kind))
        except (McpError, asyncio.TimeoutError) as e:
            log.warning("%s: couldn't list its changed %s: %s", self.name, kind, e)
            return
        self.on_change(self)

    async def request(self, method: str, params: dict, timeout: float | None = None) -> dict:
        """A request, (re)connecting first if need be; once more if the server forgot our session."""
        for attempt in (1, 2):
            if not self.running:
                await self.start()
            assert self._conn is not None
            try:
                return await self._conn.request(method, params, timeout=timeout)
            except McpError as e:
                if e.code == SESSION_EXPIRED and attempt == 1:
                    self._starts.pop() if self._starts else None  # not a crash either
                    continue
                if isinstance(e, McpAuthRequired):
                    self.state, self.error, self.needed_scope = "needs_login", str(e), e.scope
                raise
        raise AssertionError("unreachable")

    async def call_tool(self, name: str, arguments: dict, timeout: float | None = None) -> tuple[str, bool]:
        """The result as text, and whether it's an error."""
        result = await self.request("tools/call", {"name": name, "arguments": arguments}, timeout)
        return result_text(result), bool(result.get("isError"))

    async def read_resource(self, uri: str) -> list[dict]:
        return (await self.request("resources/read", {"uri": uri}, self.config.timeout or READ_TIMEOUT)).get("contents") or []

    async def get_prompt(self, name: str, arguments: dict[str, str]) -> dict:
        return await self.request("prompts/get", {"name": name, "arguments": arguments}, self.config.timeout or READ_TIMEOUT)

    async def stop(self) -> None:
        for task in self._refresh.values():
            task.cancel()
        if self._conn is not None:
            await self._conn.aclose()
        if self.state == "running":
            self.state = "stopped"

    def describe(self) -> str:
        info = self.server_info
        who = f"{info.get('name', '?')} {info.get('version', '')}".strip()
        where = self.config.url or self.config.command
        match self.state:
            case "running":
                offers = [f"{len(self.tools)} tool(s)"]
                offers += [f"{len(self.resources)} resource(s)"] if "resources" in self.capabilities else []
                offers += [f"{len(self.prompts)} prompt(s)"] if "prompts" in self.capabilities else []
                return f"{self.name}: running ({who}, MCP {self.protocol_version}), {', '.join(offers)}"
            case "failed":
                return f"{self.name}: failed: {self.error}"
            case "needs_login":
                return f"{self.name}: {self.error.removeprefix(self.name + ' ')}"
        return f"{self.name}: not started ({where})" if self.config.enabled else f"{self.name}: disabled"


def result_text(result: dict) -> str:
    """A tools/call result as text for the model. Pictures and binaries are described, not sent."""
    parts = [_content_text(block) for block in result.get("content") or []]
    if not parts and result.get("structuredContent") is not None:
        parts.append(json.dumps(result["structuredContent"], ensure_ascii=False))
    return "\n".join(parts) or "(no output)"


def _content_text(block: dict) -> str:
    match block.get("type"):
        case "text":
            return block.get("text", "")
        case "image" | "audio" as kind:
            size = len(block.get("data", "")) * 3 // 4
            return f"[{kind}: {block.get('mimeType', '?')}, {size:,} bytes, not shown]"
        case "resource":
            return resource_text(block.get("resource") or {})
        case "resource_link":
            return f"[resource: {block.get('name', '')} {block.get('uri', '')}]".replace("  ", " ")
        case other:
            return f"[{other} content, not shown]"


def resource_text(contents: dict) -> str:
    if "text" in contents:
        return contents["text"]
    size = len(contents.get("blob", "")) * 3 // 4
    return f"[binary resource {contents.get('uri', '')}, {contents.get('mimeType', '?')}, {size:,} bytes, not shown]"


# --- tools in the registry ------------------------------------------------------------------


def tool_name(server: str, tool: str) -> str:
    """mcp__server__tool, made safe for every provider: [A-Za-z0-9_-], at most 64 characters."""
    name = f"mcp__{server}__{re.sub(r'[^A-Za-z0-9_-]', '_', tool)}"
    if len(name) > MAX_TOOL_NAME:
        digest = hashlib.sha256(tool.encode()).hexdigest()[:8]
        name = name[: MAX_TOOL_NAME - 9] + "_" + digest
    return name


def _input_schema(schema: Any) -> dict:
    schema = dict(schema) if isinstance(schema, dict) else {}
    schema.pop("$schema", None)  # not every provider accepts it
    schema["type"] = "object"
    schema.setdefault("properties", {})
    return schema


@dataclass
class McpTool(Tool):
    server: McpServer | None = None
    remote_name: str = ""

    def validate(self, args: dict[str, Any]) -> str | None:
        # The server validates against its own schema; just catch what we can cheaply.
        if "__invalid_json__" in args:
            return f"Arguments were not valid JSON: {args['__invalid_json__'][:200]}"
        missing = [p for p in self.spec.input_schema.get("required", []) if p not in args]
        if missing:
            return f"Missing required arguments: {', '.join(missing)}"
        return None


def _subject(args: dict) -> str:
    return json.dumps(args, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def make_tool(server: McpServer, spec: dict) -> McpTool:
    remote = spec["name"]
    annotations = spec.get("annotations") or {}
    read_only = server.config.read_only_hints and annotations.get("readOnlyHint") is True
    title = spec.get("title") or annotations.get("title")
    description = (f"{title}: " if title else "") + (spec.get("description") or "")
    description = f"[MCP server {server.name}] {description}".strip()

    async def call(**arguments: Any) -> ToolOutput:
        text, is_error = await server.call_tool(remote, arguments, timeout=None)  # the registry times it
        return ToolOutput(text, is_error=is_error)

    return McpTool(
        ToolSpec(tool_name(server.name, remote), description, _input_schema(spec.get("inputSchema"))),
        call, mutating=not read_only, subject=_subject,
        preview=lambda args: json.dumps(args, indent=2, ensure_ascii=False), preview_lexer="json",
        timeout=server.config.timeout, server=server, remote_name=remote,
    )


# --- all of them -----------------------------------------------------------------------------------


MENTION = re.compile(r"(?<![\w@])@([A-Za-z0-9][A-Za-z0-9_-]*):(\S+)")


class McpManager:
    """The configured servers, their tools in a registry, and their resources and prompts for the UI."""

    def __init__(self, configs: list[ServerConfig], root: Path, environ: Any = None,
                 store: TokenStore | None = None, http: Any = None):
        environ = environ if environ is not None else os.environ
        self.servers = [McpServer(c, root, self._changed, environ, store, http) for c in configs]
        self.registry: ToolRegistry | None = None
        self._started = False

    def get(self, name: str) -> McpServer:
        server = next((s for s in self.servers if s.name == name), None)
        if server is None:
            known = ", ".join(s.name for s in self.servers) or "none"
            raise McpError(f"no MCP server called {name!r} (configured: {known})")
        return server

    def attach(self, registry: ToolRegistry) -> McpManager:
        self.registry = registry
        registry.on_prepare(self.prepare)
        registry.on_close(self.aclose)
        registry.mcp = self  # type: ignore[attr-defined]  # for /mcp
        return self

    async def prepare(self) -> list[str]:
        """Start every enabled server once, together. Returns a line for each that didn't."""
        if self._started:
            return []
        self._started = True
        servers = [s for s in self.servers if s.config.enabled]
        outcomes = await asyncio.gather(*(s.start() for s in servers), return_exceptions=True)
        problems = []
        for server, outcome in zip(servers, outcomes):
            if isinstance(outcome, BaseException):
                if not isinstance(outcome, Exception):
                    raise outcome  # cancelled: leave
                problems.append(f"MCP {outcome}; its tools aren't available" if not isinstance(outcome, McpAuthRequired)
                                else f"MCP: {outcome}")
            self._register(server)
        return problems

    def _changed(self, server: McpServer) -> None:
        self._register(server)

    def _register(self, server: McpServer) -> None:
        if self.registry is None:
            return
        prefix = f"mcp__{server.name}__"
        for name in [n for n in self.registry.names if n.startswith(prefix)]:
            self.registry.remove(name)
        for spec in server.tools:
            tool = make_tool(server, spec)
            if self.registry.get(tool.spec.name) is None:  # two names that clean up the same: first wins
                self.registry.add(tool)
        self._resource_tools()

    def _resource_tools(self) -> None:
        """mcp_list_resources and mcp_read_resource, while some server offers resources."""
        assert self.registry is not None
        offering = [s for s in self.servers if s.running and "resources" in s.capabilities]
        for name in ("mcp_list_resources", "mcp_read_resource"):
            self.registry.remove(name)
        if not offering:
            return
        names = ", ".join(s.name for s in offering)

        async def mcp_list_resources(server: str = "") -> str:
            """List the resources (documents, files, records) MCP servers offer: their URIs, names and descriptions."""
            lines = []
            for s in [self.get(server)] if server else offering:
                for r in s.resources:
                    lines.append(f"{s.name}  {r.get('uri')}  {r.get('name', '')}  {r.get('description', '')}".rstrip())
            return "\n".join(lines) or "No resources."

        async def mcp_read_resource(server: str, uri: str) -> str:
            """Read one resource from an MCP server, by its URI (see mcp_list_resources)."""
            contents = await self.get(server).read_resource(uri)
            return "\n".join(resource_text(c) for c in contents) or "(empty)"

        for fn in (mcp_list_resources, mcp_read_resource):
            tool = Tool.from_function(fn, subject=lambda args: f"{args.get('server', '')}:{args.get('uri', '')}")
            tool.spec = ToolSpec(tool.spec.name, f"{tool.spec.description} Servers: {names}.", tool.spec.input_schema)
            self.registry.add(tool)

    async def restart(self, name: str) -> str:
        server = self.get(name)
        await server.stop()
        server._starts.clear()
        try:
            await server.start()
        finally:
            self._register(server)
        return server.describe()

    async def login(self, name: str, open_browser: Callable[[str], Any], say: Callable[[str], None]) -> str:
        server = self.get(name)
        if server.auth is None:
            raise McpError(f"{name} doesn't log in with OAuth" + (" (it's a local server)" if not server.config.remote
                                                                   else " (oauth = false, or its headers carry credentials)"))
        granted = await server.auth.login(open_browser, say, scope=server.needed_scope)
        say(f"Logged in to {name}: {granted}.")
        return await self.restart(name)

    def logout(self, name: str) -> bool:
        server = self.get(name)
        return bool(server.auth and server.auth.logout())

    async def aclose(self) -> None:
        await asyncio.gather(*(s.stop() for s in self.servers), return_exceptions=True)

    def describe(self) -> list[str]:
        return [s.describe() for s in self.servers] or ["No MCP servers configured ([mcp.servers.NAME] in user config)."]

    # --- resources and prompts, for the person at the keyboard ---

    async def expand_mentions(self, text: str) -> tuple[list[Text], list[str]]:
        """@server:uri in a prompt: each resource, read, as a block to send with it. And any problems."""
        found = [(m.group(1), m.group(2).rstrip(".,;:!?)]}'\"")) for m in MENTION.finditer(text)]
        found = [(s, u) for s, u in dict.fromkeys(found) if any(x.name == s for x in self.servers)]
        if not found:
            return [], []
        problems = await self.prepare()
        blocks = []
        for server, uri in found:
            try:
                contents = await self.get(server).read_resource(uri)
            except McpError as e:
                problems.append(f"couldn't read @{server}:{uri}: {e}")
                continue
            body = "\n".join(resource_text(c) for c in contents)
            if len(body) > MAX_RESOURCE_CHARS:
                body = body[:MAX_RESOURCE_CHARS] + f"\n[truncated: {len(body) - MAX_RESOURCE_CHARS:,} more characters]"
            mime = next((c.get("mimeType") for c in contents if c.get("mimeType")), "")
            attrs = f' mimeType="{mime}"' if mime else ""
            blocks.append(Text(f'<resource server="{server}" uri="{uri}"{attrs}>\n{body}\n</resource>'))
        return blocks, problems

    async def prompt_text(self, server: str, name: str, arguments: dict[str, str]) -> str:
        """A server's prompt, filled in, as the text of a message from you."""
        result = await self.get(server).get_prompt(name, arguments)
        messages = result.get("messages") or []
        parts = []
        for m in messages:
            text = _content_text(m.get("content") or {})
            parts.append(text if m.get("role") == "user" or len(messages) == 1 else f"[{m.get('role')}]\n{text}")
        return "\n\n".join(parts)

    def resource_lines(self, server: str | None = None) -> list[str]:
        servers = [self.get(server)] if server else self.servers
        lines = [f"@{s.name}:{r.get('uri')}  {r.get('name', '')}  {r.get('description', '')}".rstrip()
                 for s in servers for r in s.resources]
        return (lines or ["No resources."]) + self._not_running(servers)

    def _not_running(self, servers: list[McpServer]) -> list[str]:
        return [f"({s.describe()})" for s in servers if not s.running and s.config.enabled]

    def prompt_lines(self) -> list[str]:
        lines = []
        for s in self.servers:
            for p in s.prompts:
                args = " ".join(f"{a['name']}={'…' if a.get('required') else '[…]'}" for a in p.get("arguments") or [])
                lines.append(f"{s.name} {p['name']} {args}  {p.get('description', '')}".rstrip())
        return (lines or ["No prompts."]) + self._not_running(self.servers)


async def list_servers(configs: list[ServerConfig], root: Path) -> list[str]:
    """For `golem mcp`: start each, list what it offers, stop it."""
    manager = McpManager(configs, root)
    registry = ToolRegistry()
    manager.attach(registry)
    lines: list[str] = []
    try:
        await manager.prepare()  # each server's line says why, if it didn't start
        for server in manager.servers:
            lines.append(server.describe())
            for spec in server.tools:
                tool = registry.get(tool_name(server.name, spec["name"]))
                if tool is not None:
                    access = "asks" if tool.mutating else "read-only"
                    first = (spec.get("description") or "").strip().split("\n")[0][:90]
                    lines.append(f"  {tool.spec.name}  [{access}]  {first}")
            for r in server.resources[:20]:
                lines.append(f"  @{server.name}:{r.get('uri')}  {r.get('name', '')}")
            if len(server.resources) > 20:
                lines.append(f"  ...and {len(server.resources) - 20} more resources")
            for p in server.prompts:
                lines.append(f"  prompt {p['name']}  {(p.get('description') or '').split(chr(10))[0][:90]}")
    finally:
        await manager.aclose()
    return lines

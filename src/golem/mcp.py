"""MCP client: other people's tools, over stdio, by hand.

An MCP server is a program golem starts and talks to over its stdin and stdout:
JSON-RPC 2.0, one message per line. In user config:

    [mcp.servers.filesystem]
    command = "npx"
    args = ["-y", "@modelcontextprotocol/server-filesystem", "/home/me/notes"]

    [mcp.servers.github]
    command = "github-mcp-server"
    args = ["stdio"]
    env = { GITHUB_PERSONAL_ACCESS_TOKEN = "${GITHUB_TOKEN}" }   # from golem's environment

The conversation with a server:

    -> initialize {protocolVersion, capabilities, clientInfo}
    <- {protocolVersion, capabilities, serverInfo}   the version it speaks; we check we do too
    -> notifications/initialized
    -> tools/list (and again with nextCursor, until there isn't one)
    -> tools/call {name, arguments}  ...as the model asks
    <- notifications/tools/list_changed   whenever its tools change: list them again
    -> notifications/cancelled {requestId}   when we give up on a call (timeout, Ctrl-C)

Requests can go both ways: a server may ping us. We offer no client
capabilities (roots, sampling, elicitation), so that's all it may ask.

Each tool joins the registry as mcp__<server>__<tool>, with the schema the
server gave, and goes through permissions like any other. They ask before
running unless allowed by a rule (`permissions.allow = ["mcp__filesystem__read_*"]`),
or the server says a tool is read-only and you've said to believe it
(`read_only_hints = true`). Rule patterns match the arguments as compact JSON:
`mcp__filesystem__write_file(*"path":"/tmp/*)`.

Servers start at the first prompt, not before, so `golem config` and friends
don't launch anything; one that won't start is reported and left out. If a
server dies, the call in flight fails (it may have done something, so it isn't
retried) and the next call starts it again, up to MAX_RESTARTS times in
RESTART_WINDOW. At exit: close its stdin, then SIGTERM, then SIGKILL, as the
spec asks.

Servers get a minimal environment (PATH, HOME and the like) plus what their
`env` adds: not golem's whole environment, which holds your API keys. Values
naming a secret (KEY, TOKEN, SECRET, PASSWORD) must be `${VAR}` references,
for the same reason keys don't go in config files.

Only from user config: project config arrives with whatever repo you cloned,
and a server is a program golem would run.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import itertools
import json
import logging
import os
import re
import signal
import sys
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from golem.tools import Tool, ToolOutput, ToolRegistry

log = logging.getLogger(__name__)

PROTOCOL_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")  # newest first
CLIENT_INFO = {"name": "golem", "version": "0.1"}
MAX_LINE = 64 * 1024 * 1024  # a message is one line, and a file's contents can be big
MAX_RESTARTS, RESTART_WINDOW = 3, 300.0
STOP_GRACE = 2.0  # seconds after each step of shutting a server down
SAFE_ENV = ("HOME", "LOGNAME", "PATH", "SHELL", "TERM", "USER", "LANG", "LC_ALL", "LC_CTYPE", "TMPDIR",
            "SYSTEMROOT", "APPDATA", "LOCALAPPDATA", "USERPROFILE", "PROGRAMFILES", "TEMP", "TMP",
            # How to reach the network (npx fetching a server, a server calling its API): not secrets
            # for any one service, and without them nothing behind a proxy starts.
            "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "no_proxy",
            "SSL_CERT_FILE", "SSL_CERT_DIR", "NODE_EXTRA_CA_CERTS", "REQUESTS_CA_BUNDLE")
SECRET_NAME = re.compile(r"KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL", re.I)
REFERENCE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
NAME = re.compile(r"^[A-Za-z0-9-]+(_[A-Za-z0-9-]+)*$")  # no "__": that separates server from tool
MAX_TOOL_NAME = 64  # what the strictest provider allows


class McpError(Exception):
    def __init__(self, message: str, code: int | None = None):
        super().__init__(message)
        self.code = code


# --- configuration ---------------------------------------------------------------------


@dataclass(frozen=True)
class ServerConfig:
    name: str
    command: str
    args: tuple[str, ...] = ()
    env: tuple[tuple[str, str], ...] = ()
    cwd: str | None = None
    timeout: float | None = None  # per tool call; unset: tools.timeout
    startup_timeout: float = 60.0  # npx may have a package to download first
    read_only_hints: bool = False  # believe the server when it says a tool only reads
    enabled: bool = True


_FIELDS = {"command": str, "args": list, "env": dict, "cwd": str, "timeout": (int, float),
           "startup_timeout": (int, float), "read_only_hints": bool, "enabled": bool}


def parse_servers(data: Any) -> list[ServerConfig]:
    """mcp.servers from config, checked. Raises ValueError with what's wrong."""
    if not isinstance(data, dict):
        raise ValueError("should be a table of servers: [mcp.servers.NAME]")
    servers = []
    for name, spec in data.items():
        where = f"server {name!r}"
        if not NAME.match(name):
            raise ValueError(f"{where}: names are letters, digits, - and single _")
        if not isinstance(spec, dict):
            raise ValueError(f"{where}: should be a table with at least `command`")
        for key, value in spec.items():
            if key not in _FIELDS:
                raise ValueError(f"{where}: unknown setting {key!r} (known: {', '.join(_FIELDS)})")
            if not isinstance(value, _FIELDS[key]) or (isinstance(value, bool) and _FIELDS[key] is not bool):
                raise ValueError(f"{where}: {key} has the wrong type")
        if not spec.get("command"):
            raise ValueError(f"{where}: needs a command")
        args = spec.get("args", [])
        env = spec.get("env", {})
        if not all(isinstance(a, str) for a in args):
            raise ValueError(f"{where}: args should be strings")
        for var, value in env.items():
            if not isinstance(value, str):
                raise ValueError(f"{where}: env {var} should be a string")
            if SECRET_NAME.search(var) and not REFERENCE.fullmatch(value.strip()):
                raise ValueError(f"{where}: env {var} looks like a secret: write \"${{{var}}}\" and set it in "
                                 "your environment, rather than putting it in a config file")
        servers.append(ServerConfig(
            name, spec["command"], tuple(args), tuple(env.items()), spec.get("cwd"),
            float(spec["timeout"]) if "timeout" in spec else None, float(spec.get("startup_timeout", 60.0)),
            spec.get("read_only_hints", False), spec.get("enabled", True)))
    return servers


def server_env(config: ServerConfig, environ: dict[str, str] | os._Environ = os.environ) -> dict[str, str]:
    env = {k: environ[k] for k in SAFE_ENV if k in environ}
    for var, value in config.env:
        def expand(m: re.Match) -> str:
            if m.group(1) not in environ:
                raise McpError(f"{config.name}: env {var} refers to ${{{m.group(1)}}}, which isn't set")
            return environ[m.group(1)]

        env[var] = REFERENCE.sub(expand, value)
    return env


# --- JSON-RPC over a pipe ------------------------------------------------------------------


class Connection:
    """JSON-RPC 2.0 over a process's stdin and stdout, one message per line."""

    def __init__(
        self,
        process: asyncio.subprocess.Process,
        name: str,
        on_notification: Callable[[str, dict], None] = lambda method, params: None,
    ):
        self.process = process
        self.name = name
        self.on_notification = on_notification
        self.stderr: deque[str] = deque(maxlen=20)  # for saying why it died
        self.closed = False
        self._ids = itertools.count(1)
        self._pending: dict[int, asyncio.Future] = {}
        self._tasks = [asyncio.create_task(self._read()), asyncio.create_task(self._read_stderr())]

    def _send(self, message: dict) -> None:
        if self.closed or self.process.stdin is None or self.process.stdin.is_closing():
            raise McpError(f"{self.name}: the server isn't running")
        self.process.stdin.write(json.dumps({"jsonrpc": "2.0", **message}).encode() + b"\n")

    async def notify(self, method: str, params: dict | None = None) -> None:
        self._send({"method": method, **({"params": params} if params is not None else {})})
        await self.process.stdin.drain()  # type: ignore[union-attr]

    async def request(self, method: str, params: dict | None = None, timeout: float | None = None,
                      cancellable: bool = True) -> dict:
        """Send a request and wait for its result. Giving up (timeout, cancelled) tells the server."""
        rid = next(self._ids)
        future = asyncio.get_running_loop().create_future()
        self._pending[rid] = future
        try:
            self._send({"id": rid, "method": method, **({"params": params} if params is not None else {})})
            await self.process.stdin.drain()  # type: ignore[union-attr]
            return await asyncio.wait_for(future, timeout)
        except (asyncio.CancelledError, asyncio.TimeoutError):
            answered = future.done() and not future.cancelled()  # wait_for cancels the future it gave up on
            if cancellable and not answered:
                with contextlib.suppress(Exception):  # it may be gone; we're leaving either way
                    self._send({"method": "notifications/cancelled",
                                "params": {"requestId": rid, "reason": "the client gave up waiting"}})
            raise
        finally:
            self._pending.pop(rid, None)

    async def _read(self) -> None:
        assert self.process.stdout is not None
        try:
            while line := await self.process.stdout.readline():
                try:
                    message = json.loads(line)
                except json.JSONDecodeError:
                    log.debug("%s: not JSON on stdout: %r", self.name, line[:200])
                    continue
                if isinstance(message, dict):
                    await self._dispatch(message)
        except (ValueError, asyncio.LimitOverrunError) as e:  # a line longer than MAX_LINE
            log.warning("%s: unreadable output (%s); disconnecting", self.name, e)
        finally:
            self._close(self._exit_reason())

    async def _dispatch(self, message: dict) -> None:
        if "method" not in message:  # a response
            future = self._pending.get(message.get("id"))  # type: ignore[arg-type]
            if future is None or future.done():
                return  # one we gave up on
            if "error" in message:
                err = message["error"] or {}
                future.set_exception(McpError(f"{self.name}: {err.get('message', 'error')}", err.get("code")))
            else:
                future.set_result(message.get("result") or {})
        elif "id" in message:  # a request from the server
            if message["method"] == "ping":
                reply: dict = {"id": message["id"], "result": {}}
            else:
                reply = {"id": message["id"], "error": {"code": -32601, "message": f"Method not found: {message['method']}"}}
            with contextlib.suppress(McpError):
                self._send(reply)
        else:
            self.on_notification(message["method"], message.get("params") or {})

    async def _read_stderr(self) -> None:
        assert self.process.stderr is not None
        with contextlib.suppress(ValueError, asyncio.LimitOverrunError):
            while line := await self.process.stderr.readline():
                text = line.decode("utf-8", "replace").rstrip()
                self.stderr.append(text)
                log.debug("%s stderr: %s", self.name, text)

    def _exit_reason(self) -> str:
        code = self.process.returncode
        why = f"{self.name}: the server " + ("closed its output" if code is None else f"exited ({code})")
        return why + (": " + " | ".join(list(self.stderr)[-3:]) if self.stderr else "")

    def _close(self, reason: str) -> None:
        if self.closed:
            return
        self.closed = True
        for future in self._pending.values():
            if not future.done():
                future.set_exception(McpError(reason))

    async def aclose(self) -> None:
        """Close stdin and wait; then SIGTERM; then SIGKILL."""
        self._close(f"{self.name}: shut down")
        p = self.process
        if p.stdin and not p.stdin.is_closing():
            p.stdin.close()
        for step in (None, signal.SIGTERM, signal.SIGKILL):
            if step is not None and p.returncode is None:
                _signal_group(p, step)
            try:
                await asyncio.wait_for(p.wait(), STOP_GRACE)
                break
            except asyncio.TimeoutError:
                continue
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)


def _signal_group(p: asyncio.subprocess.Process, sig: int) -> None:
    # Its own process group, so `npx`'s child goes too.
    with contextlib.suppress(ProcessLookupError, PermissionError):
        if sys.platform != "win32":
            os.killpg(p.pid, sig)
        elif sig == signal.SIGTERM:
            p.terminate()
        else:
            p.kill()


# --- one server ---------------------------------------------------------------------------


@dataclass
class McpServer:
    config: ServerConfig
    root: Path
    on_tools_changed: Callable[[McpServer], None] = lambda server: None
    environ: Any = field(default_factory=lambda: os.environ)
    state: str = "stopped"  # stopped | running | failed
    error: str = ""
    tools: list[dict] = field(default_factory=list)
    server_info: dict = field(default_factory=dict)
    protocol_version: str = ""
    _capabilities: dict = field(default_factory=dict)
    _conn: Connection | None = None
    _starts: list[float] = field(default_factory=list)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    _refresh: asyncio.Task | None = None

    @property
    def name(self) -> str:
        return self.config.name

    @property
    def running(self) -> bool:
        return self._conn is not None and not self._conn.closed

    async def start(self) -> None:
        """Start it (if it isn't running), shake hands and list its tools."""
        async with self._lock:
            if self.running:
                return
            now = time.monotonic()
            self._starts = [t for t in self._starts if now - t < RESTART_WINDOW] + [now]
            if len(self._starts) > MAX_RESTARTS + 1:
                self.state = "failed"
                raise McpError(f"{self.name}: crashed {MAX_RESTARTS} times in {RESTART_WINDOW / 60:.0f} minutes; "
                               "not starting it again" + (f" (last: {self.error})" if self.error else ""))
            if self._conn is not None:
                await self._conn.aclose()  # the remains of the last one
            try:
                self._conn = await self._spawn()
                await self._handshake()
                self.tools = await self._list_tools()
            except BaseException as e:
                if isinstance(e, asyncio.TimeoutError):
                    self.error = f"no answer within {self.config.startup_timeout:.0f}s (startup_timeout)"
                else:
                    self.error = str(e) if isinstance(e, McpError) else f"{type(e).__name__}: {e}"
                self.state = "failed"
                if self._conn is not None:
                    await self._conn.aclose()
                    if self._conn.stderr and isinstance(e, (McpError, asyncio.TimeoutError)):
                        self.error += " | stderr: " + " | ".join(list(self._conn.stderr)[-3:])
                if isinstance(e, (McpError, OSError, asyncio.TimeoutError)):
                    raise McpError(f"{self.name}: couldn't start: {self.error}") from e
                raise
            self.state, self.error = "running", ""

    async def _spawn(self) -> Connection:
        c = self.config
        env = server_env(c, self.environ)
        cwd = Path(c.cwd).expanduser() if c.cwd else self.root
        try:
            process = await asyncio.create_subprocess_exec(
                c.command, *c.args, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE, env=env, cwd=cwd, limit=MAX_LINE,
                start_new_session=sys.platform != "win32",  # Ctrl-C in golem shouldn't reach it
            )
        except FileNotFoundError as e:
            raise McpError(f"command not found: {c.command}") from e
        return Connection(process, self.name, self._notified)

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
        self._capabilities = result.get("capabilities") or {}
        await self._conn.notify("notifications/initialized")

    async def _list_tools(self) -> list[dict]:
        if "tools" not in self._capabilities:
            return []
        assert self._conn is not None
        tools: list[dict] = []
        cursor = None
        for _ in range(100):  # a server that pages for ever isn't worth waiting for
            result = await self._conn.request("tools/list", {"cursor": cursor} if cursor else None,
                                              timeout=self.config.startup_timeout)
            tools += [t for t in result.get("tools", []) if isinstance(t, dict) and t.get("name")]
            cursor = result.get("nextCursor")
            if not cursor:
                break
        return tools

    def _notified(self, method: str, params: dict) -> None:
        if method == "notifications/tools/list_changed":
            if self._refresh is None or self._refresh.done():
                self._refresh = asyncio.create_task(self._relist())
        elif method == "notifications/message":
            log.info("%s: %s", self.name, params.get("data"))

    async def _relist(self) -> None:
        try:
            self.tools = await self._list_tools()
        except (McpError, asyncio.TimeoutError) as e:
            log.warning("%s: couldn't list its changed tools: %s", self.name, e)
            return
        self.on_tools_changed(self)

    async def call_tool(self, name: str, arguments: dict, timeout: float | None = None) -> tuple[str, bool]:
        """The result as text, and whether it's an error."""
        if not self.running:
            await self.start()  # it died since: try again
        assert self._conn is not None
        result = await self._conn.request("tools/call", {"name": name, "arguments": arguments}, timeout=timeout)
        return result_text(result), bool(result.get("isError"))

    async def stop(self) -> None:
        if self._refresh:
            self._refresh.cancel()
        if self._conn is not None:
            await self._conn.aclose()
        if self.state == "running":
            self.state = "stopped"

    def describe(self) -> str:
        info = self.server_info
        who = f"{info.get('name', '?')} {info.get('version', '')}".strip()
        match self.state:
            case "running":
                return f"{self.name}: running ({who}, MCP {self.protocol_version}), {len(self.tools)} tool(s)"
            case "failed":
                return f"{self.name}: failed: {self.error}"
        return f"{self.name}: not started" + ("" if self.config.enabled else " (disabled)")


def result_text(result: dict) -> str:
    """A tools/call result as text for the model. Pictures and binaries are described, not sent."""
    parts = []
    for block in result.get("content") or []:
        match block.get("type"):
            case "text":
                parts.append(block.get("text", ""))
            case "image" | "audio" as kind:
                size = len(block.get("data", "")) * 3 // 4
                parts.append(f"[{kind}: {block.get('mimeType', '?')}, {size:,} bytes, not shown]")
            case "resource":
                res = block.get("resource") or {}
                parts.append(res["text"] if "text" in res else f"[binary resource {res.get('uri', '')}, not shown]")
            case "resource_link":
                parts.append(f"[resource: {block.get('name', '')} {block.get('uri', '')}]".replace("  ", " "))
            case other:
                parts.append(f"[{other} content, not shown]")
    if not parts and result.get("structuredContent") is not None:
        parts.append(json.dumps(result["structuredContent"], ensure_ascii=False))
    return "\n".join(parts) or "(no output)"


# --- tools in the registry --------------------------------------------------------------------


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
    from golem.messages import ToolSpec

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


class McpManager:
    """The configured servers, and their tools in a registry."""

    def __init__(self, configs: list[ServerConfig], root: Path, environ: Any = None):
        self.servers = [McpServer(c, root, self._tools_changed, environ if environ is not None else os.environ)
                        for c in configs]
        self.registry: ToolRegistry | None = None
        self._started = False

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
                problems.append(f"MCP {outcome if isinstance(outcome, McpError) else server.describe()}; "
                                "its tools aren't available")
            self._register(server)
        return problems

    def _tools_changed(self, server: McpServer) -> None:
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

    async def restart(self, name: str) -> str:
        server = next((s for s in self.servers if s.name == name), None)
        if server is None:
            raise McpError(f"no MCP server called {name!r}")
        await server.stop()
        server._starts.clear()
        await server.start()
        self._register(server)
        return server.describe()

    async def aclose(self) -> None:
        await asyncio.gather(*(s.stop() for s in self.servers), return_exceptions=True)

    def describe(self) -> list[str]:
        return [s.describe() for s in self.servers] or ["No MCP servers configured ([mcp.servers.NAME] in user config)."]


async def list_servers(configs: list[ServerConfig], root: Path) -> list[str]:
    """For `golem mcp`: start each, list its tools, stop it."""
    manager = McpManager(configs, root)
    registry = ToolRegistry()
    manager.attach(registry)
    lines: list[str] = []
    try:
        problems = await manager.prepare()
        for server in manager.servers:
            lines.append(server.describe())
            for spec in server.tools:
                tool = registry.get(tool_name(server.name, spec["name"]))
                if tool is not None:
                    access = "asks" if tool.mutating else "read-only"
                    first = (spec.get("description") or "").strip().split("\n")[0][:90]
                    lines.append(f"  {tool.spec.name}  [{access}]  {first}")
        if problems:
            lines += ["", *problems]
    finally:
        await manager.aclose()
    return lines


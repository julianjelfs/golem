"""JSON-RPC 2.0, independent of how messages travel, and the stdio transport.

A transport moves whole messages: `send` one, and hand each one received to
`deliver`. The Connection on top matches responses to requests, answers the
server's own requests, and passes notifications on.
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import json
import logging
import os
import signal
import sys
from collections import deque
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Protocol

from golem.mcp.config import ServerConfig, server_env
from golem.mcp.errors import McpError

log = logging.getLogger("golem.mcp")

MAX_LINE = 64 * 1024 * 1024  # a stdio message is one line, and a file's contents can be big
STOP_GRACE = 2.0  # seconds after each step of shutting a local server down

Deliver = Callable[[dict], Awaitable[None]]


class Transport(Protocol):
    closed: bool

    def start(self, deliver: Deliver, on_close: Callable[[str], None]) -> None: ...
    async def send(self, message: dict) -> None: ...
    def send_soon(self, message: dict) -> None:
        """Send without waiting, for when we can't (we're being cancelled) or mustn't (inside a read)."""
    async def initialized(self, protocol_version: str) -> None:
        """The handshake is done: e.g. start listening for what the server says unprompted."""
    def detail(self) -> str:
        """Anything that might explain a failure (stderr, the last HTTP error)."""
    async def aclose(self) -> None: ...


class Connection:
    def __init__(self, transport: Transport, name: str,
                 on_notification: Callable[[str, dict], None] = lambda method, params: None):
        self.transport = transport
        self.name = name
        self.on_notification = on_notification
        self.closed = False
        self._ids = itertools.count(1)
        self._pending: dict[int, asyncio.Future] = {}
        transport.start(self._dispatch, self._close)

    async def notify(self, method: str, params: dict | None = None) -> None:
        await self.transport.send({"jsonrpc": "2.0", "method": method, **({"params": params} if params is not None else {})})

    async def request(self, method: str, params: dict | None = None, timeout: float | None = None,
                      cancellable: bool = True) -> dict:
        """Send a request and wait for its result. Giving up (timeout, cancelled) tells the server."""
        if self.closed:
            raise McpError(f"{self.name}: not connected")
        rid = next(self._ids)
        future = asyncio.get_running_loop().create_future()
        self._pending[rid] = future
        try:
            await self.transport.send({"jsonrpc": "2.0", "id": rid, "method": method,
                                       **({"params": params} if params is not None else {})})
            return await asyncio.wait_for(future, timeout)
        except (asyncio.CancelledError, asyncio.TimeoutError):
            answered = future.done() and not future.cancelled()  # wait_for cancels the future it gave up on
            if cancellable and not answered and not self.closed:
                self.transport.send_soon({"jsonrpc": "2.0", "method": "notifications/cancelled",
                                          "params": {"requestId": rid, "reason": "the client gave up waiting"}})
            raise
        finally:
            self._pending.pop(rid, None)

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
        elif "id" in message:  # a request from the server; we offer nothing but ping
            if message["method"] == "ping":
                reply: dict = {"jsonrpc": "2.0", "id": message["id"], "result": {}}
            else:
                reply = {"jsonrpc": "2.0", "id": message["id"],
                         "error": {"code": -32601, "message": f"Method not found: {message['method']}"}}
            self.transport.send_soon(reply)
        else:
            self.on_notification(message["method"], message.get("params") or {})

    def _close(self, reason: str) -> None:
        if self.closed:
            return
        self.closed = True
        for future in self._pending.values():
            if not future.done():
                future.set_exception(McpError(reason))

    async def aclose(self) -> None:
        self._close(f"{self.name}: shut down")
        await self.transport.aclose()


# --- stdio --------------------------------------------------------------------------------


class StdioTransport:
    """A local server: a process golem starts, one JSON message per line each way."""

    def __init__(self, process: asyncio.subprocess.Process, name: str):
        self.process = process
        self.name = name
        self.stderr: deque[str] = deque(maxlen=20)  # for saying why it died
        self.closed = False
        self._tasks: list[asyncio.Task] = []

    @classmethod
    async def spawn(cls, config: ServerConfig, root: Path, environ) -> StdioTransport:
        assert config.command
        cwd = Path(config.cwd).expanduser() if config.cwd else root
        try:
            process = await asyncio.create_subprocess_exec(
                config.command, *config.args, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE, env=server_env(config, environ), cwd=cwd, limit=MAX_LINE,
                start_new_session=sys.platform != "win32",  # Ctrl-C in golem shouldn't reach it
            )
        except FileNotFoundError as e:
            raise McpError(f"command not found: {config.command}") from e
        return cls(process, config.name)

    def start(self, deliver: Deliver, on_close: Callable[[str], None]) -> None:
        self._tasks = [asyncio.create_task(self._read(deliver, on_close)), asyncio.create_task(self._read_stderr())]

    def _write(self, message: dict) -> None:
        stdin = self.process.stdin
        if self.closed or stdin is None or stdin.is_closing():
            raise McpError(f"{self.name}: the server isn't running")
        stdin.write(json.dumps(message).encode() + b"\n")

    async def send(self, message: dict) -> None:
        self._write(message)
        await self.process.stdin.drain()  # type: ignore[union-attr]

    def send_soon(self, message: dict) -> None:
        with contextlib.suppress(Exception):  # it may be gone; nothing to be done about it
            self._write(message)

    async def initialized(self, protocol_version: str) -> None:
        pass

    def detail(self) -> str:
        return " | ".join(list(self.stderr)[-3:])

    async def _read(self, deliver: Deliver, on_close: Callable[[str], None]) -> None:
        assert self.process.stdout is not None
        try:
            while line := await self.process.stdout.readline():
                try:
                    message = json.loads(line)
                except json.JSONDecodeError:
                    log.debug("%s: not JSON on stdout: %r", self.name, line[:200])
                    continue
                if isinstance(message, dict):
                    await deliver(message)
        except (ValueError, asyncio.LimitOverrunError) as e:  # a line longer than MAX_LINE
            log.warning("%s: unreadable output (%s); disconnecting", self.name, e)
        finally:
            self.closed = True
            code = self.process.returncode
            why = f"{self.name}: the server " + ("closed its output" if code is None else f"exited ({code})")
            on_close(why + (": " + self.detail() if self.stderr else ""))

    async def _read_stderr(self) -> None:
        assert self.process.stderr is not None
        with contextlib.suppress(ValueError, asyncio.LimitOverrunError):
            while line := await self.process.stderr.readline():
                text = line.decode("utf-8", "replace").rstrip()
                self.stderr.append(text)
                log.debug("%s stderr: %s", self.name, text)

    async def aclose(self) -> None:
        """Close stdin and wait; then SIGTERM; then SIGKILL."""
        self.closed = True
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

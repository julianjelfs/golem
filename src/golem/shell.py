"""The shell tool: run a command in the project, and make sure it stops when we say so.

Each command runs in its own session (so its own process group, with no
controlling terminal). That does three jobs: Ctrl-C at the REPL doesn't reach it
directly, so we decide what happens; killing the group takes its children with
it; and nothing can open /dev/tty to ask for a password and hang.
"""

from __future__ import annotations

import asyncio
import os
import re
import shlex
import signal
from pathlib import Path

from golem.credentials import ENV_VARS
from golem.tools import Tool, ToolRegistry

DEFAULT_TIMEOUT = 120
MAX_TIMEOUT = 600
HEAD_BYTES = 4_000
TAIL_BYTES = 12_000  # the end of a log is usually the useful bit
KILL_GRACE = 2.0  # seconds between SIGTERM and SIGKILL

# Make tools behave as they would in CI: no pagers, prompts or colour codes.
QUIET_ENV = {
    "PAGER": "cat",
    "GIT_PAGER": "cat",
    "GIT_TERMINAL_PROMPT": "0",
    "CI": "1",
    "NO_COLOR": "1",
    "TERM": "dumb",
}

# --- splitting commands, for permission rules ---------------------------------------

_SEPARATORS = {";", "&&", "||", "|", "&", "|&", ";;"}
# Redirections that can't change anything: to /dev/null, or between file descriptors.
_HARMLESS_REDIRECT = re.compile(r"\d*(?:>&\d+|<&\d+|&>>?\s*/dev/null|>>?\s*/dev/null)(?=\s|$|[;&|])")
_UNANALYSABLE = ("$(", "`", "<(", ">(")


def split_command(command: str) -> list[str] | None:
    """The simple commands in a command line, or None if we can't be sure what it runs.

    `git status && uv run pytest -x | tail` -> ["git status", "uv run pytest -x", "tail"].
    None for command substitution, subshells and redirection into files: an allow
    rule for `echo*` must not vouch for `echo x > ~/.bashrc`.
    """
    if any(token in command for token in _UNANALYSABLE):
        return None
    cleaned = _HARMLESS_REDIRECT.sub(" ", command).replace("\n", " ; ")
    lexer = shlex.shlex(cleaned, posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    lexer.commenters = ""
    try:
        tokens = list(lexer)
    except ValueError:  # unbalanced quotes
        return None
    parts: list[list[str]] = [[]]
    for token in tokens:
        if token in _SEPARATORS:
            parts.append([])
        elif token and set(token) <= set("();<>|&"):
            return None  # subshell, redirection, or something we don't recognise
        else:
            parts[-1].append(token)
    return [" ".join(p) for p in parts if p]


# --- running them ---------------------------------------------------------------------


class _Capture:
    """Keeps the first and last few KB of a stream, however long it runs."""

    def __init__(self, head: int, tail: int):
        self.head_cap, self.tail_cap = head, tail
        self.head = bytearray()
        self.tail = bytearray()
        self.total = 0

    def feed(self, chunk: bytes) -> None:
        self.total += len(chunk)
        room = self.head_cap - len(self.head)
        if room > 0:
            self.head += chunk[:room]
            chunk = chunk[room:]
        if chunk:
            self.tail += chunk
            del self.tail[: max(0, len(self.tail) - self.tail_cap)]

    def text(self) -> str:
        head = self.head.decode("utf-8", "replace")
        omitted = self.total - len(self.head) - len(self.tail)
        tail = self.tail.decode("utf-8", "replace")
        if omitted > 0:
            return f"{head}\n[... {omitted:,} bytes omitted ...]\n{tail}"
        return head + tail


def _kill_group(pid: int, sig: int) -> None:
    try:
        os.killpg(pid, sig)
    except (ProcessLookupError, PermissionError):
        pass


class ShellTool:
    def __init__(self, root: Path, max_timeout: int = MAX_TIMEOUT):
        self.root = root.resolve()
        self.max_timeout = max_timeout
        self.env = {k: v for k, v in os.environ.items() if k not in ENV_VARS.values()} | QUIET_ENV

    def register(self, registry: ToolRegistry) -> None:
        registry.add(
            Tool.from_function(
                self.shell,
                mutating=True,
                subject=lambda args: args["command"],
                parts=split_command,
                preview=self.preview,
                preview_lexer="bash",
                timeout=self.max_timeout + KILL_GRACE + 5,  # we enforce our own
            )
        )

    def preview(self, args: dict) -> str | None:
        command = args["command"]
        # Short one-liners are shown in full in the tool call line already.
        return command if len(command) > 80 or "\n" in command else None

    async def shell(self, command: str, timeout: int = DEFAULT_TIMEOUT) -> str:
        """Run a bash command in the project root and return its exit code and output.

        stdout and stderr are combined, in order. There is no stdin, so interactive
        programs fail rather than hang: pass flags such as `--yes` or `-m "message"`.
        Pagers are disabled and CI=1 is set. Each call starts afresh in the project
        root: `cd` doesn't carry over, so use `cd dir && command`.

        Long output keeps the first 4 KB and the last 12 KB. For big outputs, filter
        (`| grep`, `| tail -50`) rather than relying on that. Prefer the file tools
        for reading and searching files. `timeout` is in seconds (default 120,
        maximum 600); the whole process tree is killed when it expires.
        """
        timeout = max(1, min(timeout, self.max_timeout))
        proc = await asyncio.create_subprocess_exec(
            "bash", "-c", command,
            cwd=self.root,
            env=self.env,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            start_new_session=True,
        )
        capture = _Capture(HEAD_BYTES, TAIL_BYTES)

        async def read() -> None:
            assert proc.stdout
            while chunk := await proc.stdout.read(65536):
                capture.feed(chunk)

        reader = asyncio.create_task(read())
        timed_out = False
        try:
            try:
                await asyncio.wait_for(proc.wait(), timeout)
            except asyncio.TimeoutError:
                timed_out = True
                await self._terminate(proc)
        except BaseException:  # cancelled (Ctrl-C) or anything else: leave nothing behind
            await asyncio.shield(self._terminate(proc))
            reader.cancel()
            raise
        # Background children (`server &`) would keep the pipe open forever: no
        # long-running processes yet, so whatever is left of the group goes.
        _kill_group(proc.pid, signal.SIGKILL)
        try:
            await asyncio.wait_for(reader, 1.0)
        except asyncio.TimeoutError:
            pass  # something escaped the group and holds the pipe; stop listening

        if timed_out:
            status = f"Timed out after {timeout}s; the command and its children were killed."
        elif proc.returncode is not None and proc.returncode < 0:
            status = f"Killed by {signal.Signals(-proc.returncode).name}."
        else:
            status = f"Exit code {proc.returncode}"
        output = capture.text().rstrip("\n")
        return f"{status}\n{output}" if output else f"{status} (no output)"

    async def _terminate(self, proc: asyncio.subprocess.Process) -> None:
        _kill_group(proc.pid, signal.SIGTERM)
        try:
            await asyncio.wait_for(proc.wait(), KILL_GRACE)
        except asyncio.TimeoutError:
            pass
        _kill_group(proc.pid, signal.SIGKILL)
        await proc.wait()

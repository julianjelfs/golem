"""The local web UI: the same agent and session, driven from a browser.

    golem --web          # prints http://127.0.0.1:PORT/?token=… and opens it

The browser is just another consumer of the agent's event stream (golem.agent),
as the terminal is. WebSession turns events into JSON messages over a
websocket, and asks the browser where the REPL would ask the terminal: tool
approvals, and whether to carry on after max_turns. Nothing about running the
agent lives here; what happens around a run is shared with the REPL
(golem.turns), and so is the wording of notices (golem.ui.render).

Security. This server can run shell commands, and every web page open in your
browser can make requests to 127.0.0.1. So:

- **It listens on 127.0.0.1 only.** There's no option to change that.
- **A random token is required** on every request, in the URL golem prints (as
  Jupyter does). The page swaps it for a cookie (HttpOnly, SameSite=Strict)
  and takes it out of the address bar, so reloads work and it doesn't linger in
  history. Tokens are compared in constant time.
- **Host must be 127.0.0.1:PORT or localhost:PORT.** Otherwise DNS rebinding
  could point evil.example at 127.0.0.1 and make the browser treat this server
  as that site.
- **Origin must be this server's, and the websocket requires one.** Browsers
  let any page open a websocket anywhere, and no CORS check applies, so the
  server has to look. A SameSite=Strict cookie isn't sent from other sites
  either.
- **The page can't be framed** (frame-ancestors 'none'), so no clickjacking of
  the approval buttons. Its Content-Security-Policy allows only its own nonce'd
  script and style, and connections back to this server. Model output is
  rendered as markdown with raw HTML off.
- **Referrer-Policy: no-referrer**, so the token never leaves in a Referer
  header.
"""

from __future__ import annotations

import asyncio
import hmac
import itertools
import json
import secrets
import socket
import sys
import webbrowser
from collections.abc import Awaitable, Callable
from importlib import resources

import httpx

from golem.agent import (
    Agent,
    RunDone,
    RunResult,
    ToolDenied,
    ToolFinished,
    ToolProgress,
    ToolStarted,
)
from golem.conversation import Conversation
from golem.messages import (
    MessageStop,
    StopReason,
    StreamReset,
    TextDelta,
    ThinkingDelta,
    ToolCall,
    ToolCallStart,
    ToolResult,
)
from golem.permissions import Answer, Approval, Verdict
from golem.pricing import Meter, format_dollars
from golem.providers import ProviderError
from golem.redact import redact
from golem.tools import Tool
from golem.turns import (
    TAKEN_BACK,
    continue_question,
    prepare_continue,
    take_back_refused,
)
from golem.ui.render import _summarise_args, _summarise_result, notice, run_summary

COOKIE = "golem_token"
Send = Callable[[dict], Awaitable[None]]


def markdown_html(text: str) -> str:
    """Model output as HTML: CommonMark plus tables, raw HTML off, code highlighted."""
    from markdown_it import MarkdownIt
    from pygments import highlight
    from pygments.formatters import HtmlFormatter
    from pygments.lexers import get_lexer_by_name
    from pygments.util import ClassNotFound

    def code(source: str, lang: str, attrs: str) -> str:
        try:
            lexer = get_lexer_by_name(lang) if lang else None
        except ClassNotFound:
            lexer = None
        return highlight(source, lexer, HtmlFormatter(nowrap=True)) if lexer else ""  # "": markdown-it escapes it

    md = MarkdownIt("commonmark", {"html": False, "highlight": code}).enable("table").enable("strikethrough")
    return md.render(text)


def pygments_css() -> str:
    from pygments.formatters import HtmlFormatter

    return HtmlFormatter(style="github-dark").get_style_defs("pre code")


class WebSession:
    """One conversation, driven by whichever browser tab is connected."""

    def __init__(self, agent: Agent, conversation: Conversation, meter: Meter | None = None,
                 title: str = "golem", session_id: str | None = None):
        self.agent = agent
        self.conversation = conversation
        self.meter = meter
        self.title = title
        self.session_id = session_id
        agent.approver = self.approve
        self.turn: asyncio.Task | None = None
        self._send: Send | None = None
        self._close_previous: Callable[[], Awaitable[None]] | None = None
        self._questions: dict[str, tuple[dict, asyncio.Future]] = {}
        self._ids = itertools.count(1)
        self._text = ""  # the text block being streamed
        self._cancel_requested = False

    # --- the connection ---

    async def connect(self, send: Send, close: Callable[[], Awaitable[None]]) -> None:
        """A tab connected: it takes over from any other, and gets the story so far."""
        previous, self._close_previous = self._close_previous, close
        self._send = send
        if previous is not None:
            try:
                await previous()
            except Exception:  # noqa: BLE001 - it may be gone already
                pass
        await send({"type": "hello", "title": self.title, "model": self.agent.model,
                    "provider": self.agent.provider.name, "session": self.session_id,
                    "history": history(self.conversation), "busy": self.busy,
                    "pending": [m for m, _ in self._questions.values()]})

    def disconnect(self, send: Send) -> None:
        if self._send is send:
            self._send = None
            self._close_previous = None

    @property
    def busy(self) -> bool:
        return self.turn is not None and not self.turn.done()

    async def emit(self, message: dict) -> None:
        if self._send is None:
            return  # nobody watching; the turn carries on, and a reconnecting tab gets the history
        try:
            await self._send(message)
        except Exception:  # noqa: BLE001 - a tab closing mid-send
            pass

    async def receive(self, message: dict) -> None:
        match message.get("type"):
            case "prompt":
                text = str(message.get("text", "")).strip()
                if not text:
                    return
                if self.busy:
                    await self.emit({"type": "error", "text": "Still working on the last one: wait, or cancel it."})
                    return
                self.turn = asyncio.create_task(self._turn(text))
            case "answer":
                entry = self._questions.get(str(message.get("id")))
                if entry and not entry[1].done():
                    entry[1].set_result(message)
            case "cancel":
                if self.busy:
                    self._cancel_requested = True
                    self.turn.cancel()  # type: ignore[union-attr]

    async def close(self) -> None:
        if self.busy:
            self.turn.cancel()  # type: ignore[union-attr]
            await asyncio.gather(self.turn, return_exceptions=True)  # type: ignore[arg-type]

    # --- asking ---

    async def _ask(self, message: dict) -> dict:
        qid = str(next(self._ids))
        message = {**message, "id": qid}
        future: asyncio.Future = asyncio.get_running_loop().create_future()
        self._questions[qid] = (message, future)
        try:
            await self.emit(message)
            return await future
        finally:
            self._questions.pop(qid, None)
            await self.emit({"type": "answered", "id": qid})

    async def approve(self, call: ToolCall, tool: Tool, verdict: Verdict) -> Answer:
        await self._flush()
        name = tool.spec.name
        reply = await self._ask({
            "type": "approval", "call": call.id, "tool": name, "args": redact(_summarise_args(call.input, 300)),
            "reason": verdict.reason, "preview": redact(verdict.preview) if verdict.preview else None,
            "lexer": tool.preview_lexer, "exact": f"{name}({verdict.subject})" if verdict.subject else name,
        })
        try:
            approval = Approval(reply.get("answer"))
        except ValueError:
            approval = Approval.DENY
        if approval is Approval.DENY:
            return Answer(Approval.DENY, str(reply.get("reason") or "").strip() or None)
        return Answer(approval)

    async def _confirm(self, question: str) -> bool:
        reply = await self._ask({"type": "confirm", "question": question})
        return reply.get("answer") == "yes"

    # --- a turn ---

    async def _turn(self, text: str) -> None:
        await self.emit({"type": "user", "text": text})
        await self.emit({"type": "busy"})
        try:
            before = list(self.conversation.messages)
            self.conversation.add_user_text(text, await self._mentioned(text))
            sent = list(self.conversation.messages)
            continuing = False
            while (result := await self._run(continuing)) is not None:
                if result.stop_reason is StopReason.REFUSAL:
                    if take_back_refused(self.conversation, before, sent):
                        await self.emit({"type": "notice", "style": "dim", "text": TAKEN_BACK})
                    return
                question = continue_question(result, self.agent)
                if question is None or not await self._confirm(question):
                    return
                prepare_continue(result, self.conversation)
                continuing = True
        finally:
            await self.emit({"type": "idle"})

    async def _mentioned(self, text: str) -> list:
        manager = getattr(self.agent.tools, "mcp", None)
        if manager is None:
            return []
        blocks, problems = await manager.expand_mentions(text)
        for problem in problems:
            await self.emit({"type": "notice", "style": "yellow", "text": problem})
        for block in blocks:
            await self.emit({"type": "notice", "style": "dim", "text": f"[attached {block.text.splitlines()[0]}]"})
        return blocks

    async def _run(self, continuing: bool) -> RunResult | None:
        """One run of the agent. None if it was cancelled or failed."""
        start = self.meter.cost.total if self.meter else None
        result = None
        try:
            async for event in self.agent.stream(self.conversation, continuing=continuing):
                if isinstance(event, RunDone):
                    result = event.result
                await self._event(event, start)
            return result
        except asyncio.CancelledError:
            self.conversation.repair()
            if not self._cancel_requested:
                raise  # shutting down, not the user cancelling
            self._cancel_requested = False
            asyncio.current_task().uncancel()  # type: ignore[union-attr]
            self._text = ""
            await self.emit({"type": "notice", "style": "yellow", "text": "[cancelled]"})
            return None
        except (ProviderError, httpx.TransportError) as e:
            self.conversation.repair(note=None)
            await self._flush()
            await self.emit({"type": "error", "text": redact(f"Request failed: {e}. Your message is kept; send another to retry.")})
            return None

    async def _flush(self) -> None:
        if self._text.strip():
            await self.emit({"type": "text_done", "html": markdown_html(redact(self._text))})
        self._text = ""

    async def _event(self, event: object, cost_at_start: float | None) -> None:
        match event:
            case TextDelta(text=text):
                self._text += text
                await self.emit({"type": "text", "text": redact(text)})
                return
            case ThinkingDelta(text=text):
                await self.emit({"type": "thinking", "text": redact(text)})
                return
            case ToolProgress(call=call, text=text):
                await self.emit({"type": "progress", "id": call.id, "text": redact(text)})
                return
            case StreamReset(quiet=quiet):
                self._text = ""
                await self.emit({"type": "reset"})
                if not quiet and (said := notice(event)):
                    await self.emit({"type": "notice", "style": said[0], "text": said[1]})
                return
        await self._flush()
        match event:
            case ToolCallStart(name=name):
                await self.emit({"type": "status", "text": f"Preparing {name}"})
            case ToolStarted(call=call):
                await self.emit(tool_message(call))
            case ToolFinished(call=call, result=result):
                await self.emit(result_message(call, result))
            case ToolDenied(call=call, reason=reason):
                await self.emit({**tool_message(call), "type": "tool_denied", "reason": redact(reason)})
            case RunDone(result=result):
                cost = None
                if self.meter is not None:
                    now = self.meter.cost.total
                    turn = "cost unknown" if now is None or cost_at_start is None else format_dollars(now - cost_at_start)
                    cost = turn if not cost_at_start or now is None else f"{turn} (session {format_dollars(now)})"
                await self.emit({"type": "done", "summary": run_summary(result, cost)})
                for warning in self.meter.take_warnings() if self.meter else []:
                    await self.emit({"type": "notice", "style": "yellow", "text": warning})
            case MessageStop():
                pass
            case _:
                if said := notice(event):
                    await self.emit({"type": "notice", "style": said[0], "text": said[1]})


def tool_message(call: ToolCall) -> dict:
    return {"type": "tool", "id": call.id, "name": call.name, "args": redact(_summarise_args(call.input, 200)),
            "input": redact(json.dumps(call.input, indent=2, ensure_ascii=False))}


def result_message(call: ToolCall, result: ToolResult) -> dict:
    return {"type": "tool_done", "id": call.id, "summary": redact(_summarise_result(result.content)),
            "content": redact(result.content), "is_error": result.is_error,
            "display": redact(result.display) if result.display else None}


def history(conversation: Conversation) -> list[dict]:
    """The conversation so far, as the messages a tab would have seen: for a resumed session, or a reload."""
    out: list[dict] = []
    calls: dict[str, ToolCall] = {}
    for m in conversation.messages:
        if m.role == "assistant":
            if m.text.strip():
                out.append({"type": "text_done", "html": markdown_html(redact(m.text))})
            for call in m.tool_calls:
                calls[call.id] = call
                out.append(tool_message(call))
            continue
        for block in m.content:
            if isinstance(block, ToolResult) and block.tool_call_id in calls:
                out.append(result_message(calls[block.tool_call_id], block))
        if m.text.strip():
            out.append({"type": "user", "text": redact(m.text)})
    return out


# --- the server ---------------------------------------------------------------------------------------


def create_app(session: WebSession, token: str, port: int):
    from starlette.applications import Starlette
    from starlette.requests import HTTPConnection, Request
    from starlette.responses import HTMLResponse, PlainTextResponse
    from starlette.routing import Route, WebSocketRoute
    from starlette.websockets import WebSocket, WebSocketDisconnect

    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    origins = {f"http://{h}" for h in hosts}
    page_template = resources.files("golem").joinpath("ui/web.html").read_text(encoding="utf-8")
    css = pygments_css()

    def refusal(conn: HTTPConnection, origin_required: bool) -> str | None:
        """Why this request isn't allowed, or None if it is."""
        if conn.headers.get("host") not in hosts:
            return "unexpected Host header"
        origin = conn.headers.get("origin")
        if (origin is None and origin_required) or (origin is not None and origin not in origins):
            return "request from another site"
        supplied = conn.query_params.get("token") or conn.cookies.get(COOKIE) or ""
        if not hmac.compare_digest(supplied.encode(), token.encode()):
            return "no valid token: open the URL golem printed"
        return None

    async def page(request: Request):
        if why := refusal(request, origin_required=False):
            return PlainTextResponse(f"Forbidden: {why}.", status_code=403)
        nonce = secrets.token_urlsafe(16)
        html = page_template.replace("{{nonce}}", nonce).replace("{{pygments}}", css)
        connect = " ".join(f"ws://{h}" for h in sorted(hosts))
        response = HTMLResponse(html, headers={
            "Content-Security-Policy": (
                f"default-src 'none'; script-src 'nonce-{nonce}'; style-src 'nonce-{nonce}'; "
                f"connect-src {connect}; img-src data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"),
            "X-Frame-Options": "DENY",
            "Referrer-Policy": "no-referrer",
            "X-Content-Type-Options": "nosniff",
            "Cache-Control": "no-store",
        })
        response.set_cookie(COOKIE, token, httponly=True, samesite="strict", path="/")
        return response

    async def ws(websocket: WebSocket):
        if refusal(websocket, origin_required=True):
            await websocket.close(code=1008)  # before accepting: the handshake is refused with a 403
            return
        await websocket.accept()

        async def send(message: dict) -> None:
            await websocket.send_text(json.dumps(message))

        async def close() -> None:
            await websocket.close(code=4000, reason="opened in another tab")

        await session.connect(send, close)
        try:
            while True:
                try:
                    message = json.loads(await websocket.receive_text())
                except (json.JSONDecodeError, TypeError):
                    continue
                if isinstance(message, dict):
                    await session.receive(message)
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            session.disconnect(send)

    return Starlette(routes=[Route("/", page), WebSocketRoute("/ws", ws)])


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


async def serve(session: WebSession, port: int = 0, open_browser: bool = True) -> None:
    try:
        import uvicorn
    except ImportError:
        sys.exit("golem --web needs the web extra: pip install 'golem[web]' (or uv sync --extra web)")
    port = port or free_port()
    token = secrets.token_urlsafe(32)
    url = f"http://127.0.0.1:{port}/?token={token}"
    config = uvicorn.Config(create_app(session, token, port), host="127.0.0.1", port=port, log_level="warning",
                            lifespan="off", ws="websockets-sansio")
    server = uvicorn.Server(config)
    print(f"golem web UI: {url}\nCtrl-C to stop.", file=sys.stderr, flush=True)
    if open_browser:
        # In a thread, not awaited: a browser command that blocks mustn't stop the server answering it.
        asyncio.get_running_loop().run_in_executor(None, webbrowser.open, url)
    try:
        await server.serve()
    finally:
        await session.close()


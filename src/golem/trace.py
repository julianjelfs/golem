"""A record of exactly what went over the wire, for working out why the agent did something daft.

The tracer is an httpx transport wrapped around the real one, so it sees the
actual bytes: the request body as sent, the response status and headers, and
every line of a streamed response with the time it arrived. That makes it
provider-agnostic, and it means a trace can be replayed through the same
parsers the providers use (`golem trace show`), or saved as a test fixture.

Each HTTP exchange writes two records to a JSON Lines file: `request` when it's
sent (so a call that hangs still shows up) and `response` when it ends, however
it ends. Credentials are never recorded, and anything that looks like a key is
redacted from bodies too.

Traces are big: every request carries the whole conversation so far. They're
off unless asked for (--trace, or `trace = true`).
"""

from __future__ import annotations

import json
import os
import time
import zlib
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Iterator, Mapping

import httpx

from golem.redact import REDACTED, redact

SECRET_HEADERS = {"authorization", "x-api-key", "api-key", "cookie", "set-cookie", "proxy-authorization"}


def traces_dir(env: Mapping[str, str] = os.environ) -> Path:
    base = env.get("XDG_DATA_HOME") or str(Path(env.get("HOME", "~")).expanduser() / ".local" / "share")
    return Path(base) / "golem" / "traces"


def _headers(headers: httpx.Headers) -> dict[str, str]:
    return {k: (REDACTED if k.lower() in SECRET_HEADERS else redact(v)) for k, v in headers.items()}


def _body(content: bytes) -> Any:
    text = redact(content.decode("utf-8", "replace"))
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


class Tracer:
    """Appends records to a trace file. Never lets a failure to write get in the way."""

    def __init__(self, path: Path):
        self.path = path
        self.calls = 0
        self.failed = False

    def write(self, record: dict[str, Any]) -> None:
        if self.failed:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
            with os.fdopen(fd, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError:
            self.failed = True


class TracingTransport(httpx.AsyncBaseTransport):
    def __init__(self, inner: httpx.AsyncBaseTransport, tracer: Tracer):
        self.inner = inner
        self.tracer = tracer

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.tracer.calls += 1
        n = self.tracer.calls
        started = time.monotonic()
        self.tracer.write({
            "type": "request",
            "n": n,
            "time": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "method": request.method,
            "url": str(request.url),
            "headers": _headers(request.headers),
            "body": _body(request.content),
        })
        try:
            response = await self.inner.handle_async_request(request)
        except BaseException as e:
            self._finish(n, started, None, [], error=e)
            raise
        return httpx.Response(
            status_code=response.status_code,
            headers=response.headers,
            stream=_Tee(self, n, started, response),
            extensions=response.extensions,
            request=request,
        )

    def _finish(self, n: int, started: float, response: httpx.Response | None,
                lines: list[list[Any]], error: BaseException | None = None, complete: bool = True) -> None:
        record: dict[str, Any] = {"type": "response", "n": n, "elapsed_ms": _ms(started)}
        if response is not None:
            record["status"] = response.status_code
            record["headers"] = _headers(response.headers)
        if lines:
            record["lines"] = lines  # [ms since the request was sent, line], as received
        if error is not None:
            detail = redact(str(error))
            record["error"] = type(error).__name__ + (f": {detail}" if detail else "")
        if not complete:
            record["incomplete"] = True  # the reader stopped early: cancelled, or gave up
        self.tracer.write(record)

    async def aclose(self) -> None:
        await self.inner.aclose()


def _ms(since: float) -> int:
    return round((time.monotonic() - since) * 1000)


class _Tee(httpx.AsyncByteStream):
    """Passes the response through untouched, noting each line and when it arrived."""

    def __init__(self, transport: TracingTransport, n: int, started: float, response: httpx.Response):
        self.transport, self.n, self.started, self.response = transport, n, started, response
        self.lines: list[list[Any]] = []
        self.buffer = b""
        self.done = False
        # What's passed on is untouched; what's recorded is decompressed so it can be read.
        encoding = response.headers.get("content-encoding", "").lower()
        self.decompress = zlib.decompressobj(47) if encoding in ("gzip", "deflate") else None
        self.undecoded = encoding not in ("", "identity", "gzip", "deflate")

    async def __aiter__(self) -> AsyncIterator[bytes]:
        error: BaseException | None = None
        finished = False
        try:
            async for chunk in self.response.stream:  # not aiter_raw: that refuses a body already read
                try:
                    self.buffer += self.decompress.decompress(chunk) if self.decompress else chunk
                except zlib.error:  # the record is best-effort; the response itself is unaffected
                    self.decompress, self.undecoded = None, True
                if self.undecoded:
                    self.buffer = b""
                    yield chunk
                    continue
                *complete, self.buffer = self.buffer.split(b"\n")
                stamp = _ms(self.started)
                self.lines += [[stamp, redact(line.decode("utf-8", "replace").rstrip("\r"))] for line in complete]
                yield chunk
            finished = True
        except BaseException as e:
            error = e
            raise
        finally:
            if self.undecoded:
                self.lines.append([_ms(self.started), f"[{self.response.headers['content-encoding']}-encoded body not recorded]"])
                self.buffer = b""
            if self.buffer:
                self.lines.append([_ms(self.started), redact(self.buffer.decode("utf-8", "replace"))])
                self.buffer = b""
            self._record(error, complete=finished)

    def _record(self, error: BaseException | None, complete: bool) -> None:
        if not self.done:
            self.done = True
            self.transport._finish(self.n, self.started, self.response, self.lines, error, complete)

    async def aclose(self) -> None:
        self._record(None, complete=False)  # a no-op if the stream already finished
        await self.response.aclose()


# --- reading traces --------------------------------------------------------------------


@dataclass
class Exchange:
    n: int
    request: dict[str, Any]
    response: dict[str, Any] | None  # None: no response recorded (golem died mid-call)

    @property
    def provider(self) -> str:
        url = self.request.get("url", "")
        return "anthropic" if "/v1/messages" in url else "openai" if "/chat/completions" in url else "unknown"

    @property
    def raw(self) -> str:
        """The response body exactly as received: an SSE stream for a streamed call."""
        return "\n".join(line for _, line in (self.response or {}).get("lines", []))


def read_trace(path: Path) -> list[Exchange]:
    exchanges: dict[int, Exchange] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue  # a line cut off by a crash
        if record.get("type") == "request":
            exchanges[record["n"]] = Exchange(record["n"], record, None)
        elif record.get("type") == "response" and record.get("n") in exchanges:
            exchanges[record["n"]].response = record
    return [exchanges[n] for n in sorted(exchanges)]


def _data_lines(exchange: Exchange) -> Iterator[tuple[int, dict[str, Any] | str]]:
    for ms, line in (exchange.response or {}).get("lines", []):
        if line.startswith("data:"):
            payload = line[5:].strip()
            try:
                yield ms, json.loads(payload)
            except json.JSONDecodeError:
                yield ms, payload  # e.g. OpenAI's [DONE]


@dataclass
class Timing:
    total_ms: int | None
    first_token_ms: int | None  # the first text, thinking or tool input
    output_tokens: int | None

    @property
    def tokens_per_second(self) -> float | None:
        if not (self.total_ms and self.first_token_ms is not None and self.output_tokens):
            return None
        generating = (self.total_ms - self.first_token_ms) / 1000
        return self.output_tokens / generating if generating > 0 else None


def _is_content(data: dict[str, Any] | str) -> bool:
    if not isinstance(data, dict):
        return False
    if data.get("type") == "content_block_delta":  # Anthropic
        return True
    for choice in data.get("choices") or []:  # OpenAI
        delta = choice.get("delta") or {}
        if delta.get("content") or delta.get("tool_calls"):
            return True
    return False


def timing(exchange: Exchange) -> Timing:
    response = exchange.response or {}
    first = next((ms for ms, data in _data_lines(exchange) if _is_content(data)), None)
    output = None
    for _, data in _data_lines(exchange):
        if isinstance(data, dict):
            usage = data.get("usage") or (data.get("message") or {}).get("usage") or {}
            output = usage.get("output_tokens") or usage.get("completion_tokens") or output
    return Timing(response.get("elapsed_ms"), first, output)


def reassemble(exchange: Exchange) -> Any:
    """The response the provider would have built from this stream, or why it couldn't."""
    from golem.providers import anthropic, openai
    from golem.providers.sse import SSEEvent

    state = {"anthropic": anthropic._StreamState, "openai": openai._StreamState}.get(exchange.provider)
    if state is None:
        return None
    parser = state()
    final = None
    event = "message"
    try:
        for _, line in (exchange.response or {}).get("lines", []):
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:"):
                for e in parser.feed(SSEEvent(event, line[5:].strip())):
                    final = getattr(e, "response", final)
                event = "message"
    except Exception as e:  # noqa: BLE001 - an error event, or a stream cut off mid-line
        return f"{type(e).__name__}: {e}"
    return final


# --- showing traces ----------------------------------------------------------------------


def _short(text: Any, limit: int = 80) -> str:
    text = " ".join(str(text).split())
    return json.dumps(text if len(text) <= limit else text[: limit - 1] + "…", ensure_ascii=False)


def _args(value: Any, limit: int = 80) -> str:
    text = json.dumps(value, ensure_ascii=False) if not isinstance(value, str) else value
    return text if len(text) <= limit else text[: limit - 1] + "…"


def describe_block(block: Any) -> str:
    """One line for a content block in either provider's wire format."""
    if isinstance(block, str):
        return f"text {_short(block)}"
    kind = block.get("type")
    match kind:
        case "text":
            return f"text {_short(block.get('text', ''))}"
        case "tool_use":
            return f"{block.get('name')}({_args(block.get('input'))})"
        case "tool_result":
            content = block.get("content")
            error = " error" if block.get("is_error") else ""
            return f"result{error}[{block.get('tool_use_id')}] {_short(content if isinstance(content, str) else json.dumps(content))}"
        case "thinking" | "redacted_thinking":
            return f"{kind} ({len(block.get('thinking') or block.get('data') or '')} chars)"
    return f"{kind} block"


def describe_message(message: dict[str, Any]) -> list[str]:
    role = message.get("role")
    content = message.get("content")
    parts: list[str] = []
    if isinstance(content, list):
        parts += [describe_block(b) for b in content]
    elif content:
        parts.append(f"text {_short(content)}")
    for call in message.get("tool_calls") or []:  # OpenAI
        fn = call.get("function") or {}
        parts.append(f"{fn.get('name')}({_args(fn.get('arguments'))})")
    if role == "tool":
        return [f"result[{message.get('tool_call_id')}] {_short(content)}"]
    return [f"{role}: {p}" for p in parts]


def _unmarked(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _unmarked(v) for k, v in value.items() if k != "cache_control"}
    if isinstance(value, list):
        return [_unmarked(v) for v in value]
    return value


def show(exchanges: list[Exchange]) -> Iterator[str]:
    """A readable account of a trace: what was sent that's new, what came back, how long it took."""
    previous: list[Any] | None = None
    for ex in exchanges:
        body = ex.request.get("body") if isinstance(ex.request.get("body"), dict) else {}
        messages = body.get("messages") or []
        response = ex.response or {}
        t = timing(ex)
        when = ex.request.get("time", "")[11:19]
        status = response.get("status", "—")
        facts = [f"#{ex.n}", when, ex.provider, str(body.get("model", "")), f"HTTP {status}"]
        if t.first_token_ms is not None:
            facts.append(f"first token {t.first_token_ms / 1000:.1f}s")
        if t.total_ms is not None:
            facts.append(f"total {t.total_ms / 1000:.1f}s")
        if t.tokens_per_second:
            facts.append(f"{t.tokens_per_second:.0f} tok/s")
        yield "  ".join(facts)

        # What's new in this request. Everything before it should be exactly the
        # previous request's history; if not, the prompt cache missed.
        if previous is not None and _unmarked(messages[: len(previous)]) == _unmarked(previous):
            new = messages[len(previous):]
            yield f"  → {len(messages)} messages, {len(new)} new:"
        else:
            new = messages
            if previous is not None:
                yield "  → history differs from the previous request (expect a prompt cache miss); all messages:"
            else:
                yield f"  → {len(messages)} message{'s' if len(messages) != 1 else ''}:"
        for m in new:
            for line in describe_message(m):
                yield f"      {line}"
        previous = messages

        reply = reassemble(ex) if response.get("lines") else None
        if response.get("error"):
            yield f"  ✗ {response['error']}"
        if response.get("incomplete"):
            yield "  ✗ stopped reading before the response finished (cancelled, or abandoned for a retry)"
        if not ex.response:
            yield "  ✗ no response recorded: golem stopped while this call was in flight"
        if status not in (200, "—") and response.get("lines"):
            yield f"  ← {_short(ex.raw, 300)}"
        elif isinstance(reply, str):
            yield f"  ✗ couldn't reassemble the response: {reply}"
        elif reply is not None:
            u = reply.usage
            cached = f" (+{u.cache_read_tokens:,} cached, {u.cache_write_tokens:,} written)" if u.cache_read_tokens or u.cache_write_tokens else ""
            yield f"  ← {reply.stop_reason.value}: {u.input_tokens:,} in{cached}, {u.output_tokens:,} out"
            raw = reply.raw if isinstance(reply.raw, dict) else {}
            wire = raw.get("content") if "content" in raw else None
            lines = [describe_block(b) for b in wire] if isinstance(wire, list) else []
            if not lines:  # OpenAI: describe from the neutral message
                lines = [f"text {_short(b.text)}" if hasattr(b, "text") else
                         f"{b.name}({_args(b.input)})" if hasattr(b, "name") else type(b).__name__
                         for b in reply.message.content]
            for line in lines:
                yield f"      {line}"
        request_id = (response.get("headers") or {}).get("request-id") or (response.get("headers") or {}).get("x-request-id")
        if request_id:
            yield f"  request id {request_id}"
        yield ""

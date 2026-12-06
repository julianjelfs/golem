"""The trace records what really went over the wire, and can be read back through the providers' own parsers."""

import asyncio
import json
from pathlib import Path

import httpx
import pytest

from golem import Message, Request
from golem.messages import MessageStop, StopReason, Text, ToolCall, ToolResult
from golem.providers.anthropic import AnthropicProvider
from golem.providers.openai import OpenAIProvider
from golem.trace import Tracer, TracingTransport, read_trace, show, timing
from test_streaming import ANTHROPIC_STREAM, OPENAI_STREAM, chunked, drain

KEY = "sk-ant-api03-" + "x" * 40


def traced(cls, handler, path: Path, key: str = KEY):
    tracer = Tracer(path)
    client = httpx.AsyncClient(transport=TracingTransport(httpx.MockTransport(handler), tracer))
    return cls(api_key=key, client=client), tracer


def streaming(body: bytes, status: int = 200, headers: dict | None = None):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, headers={"content-type": "text/event-stream", **(headers or {})},
                              content=chunked(body))

    return handler


def records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


async def test_a_streamed_call_is_recorded_whole_and_replays_to_the_same_response(tmp_path):
    path = tmp_path / "t.jsonl"
    provider, tracer = traced(AnthropicProvider, streaming(ANTHROPIC_STREAM, headers={"request-id": "req_1"}), path)
    events = await drain(provider.stream(Request("claude-opus-5-5", [Message.user("hi")])))
    response = events[-1].response

    request, reply = records(path)
    assert request["type"] == "request" and request["n"] == reply["n"] == 1 and tracer.calls == 1
    assert request["body"]["messages"][0]["content"][0]["text"] == "hi"  # the body exactly as sent
    assert reply["status"] == 200 and "incomplete" not in reply and "error" not in reply
    # Every line, in order, each stamped with when it arrived; chunk boundaries don't matter.
    (exchange,) = read_trace(path)
    assert exchange.raw.encode() + b"\n" == ANTHROPIC_STREAM
    stamps = [ms for ms, _ in reply["lines"]]
    assert stamps == sorted(stamps) and all(isinstance(ms, int) for ms in stamps)
    # Fed back through the provider's parser, it's the response golem acted on.
    from golem.trace import reassemble
    assert reassemble(exchange) == response


async def test_credentials_never_reach_the_file(tmp_path):
    path = tmp_path / "t.jsonl"
    provider, _ = traced(AnthropicProvider, streaming(ANTHROPIC_STREAM, headers={"set-cookie": "session=abc"}), path)
    request = Request("claude-opus-5-5", [Message.user(f"my key is {KEY}, don't tell anyone")])
    await drain(provider.stream(request))
    text = path.read_text()
    assert KEY not in text and "session=abc" not in text
    sent, received = records(path)
    assert sent["headers"]["x-api-key"] == "[REDACTED]" and received["headers"]["set-cookie"] == "[REDACTED]"
    assert "my key is [REDACTED]" in json.dumps(sent["body"])


async def test_openai_traffic_is_traced_the_same_way(tmp_path):
    path = tmp_path / "t.jsonl"
    provider, _ = traced(OpenAIProvider, streaming(OPENAI_STREAM), path, key="sk-" + "y" * 40)
    events = await drain(provider.stream(Request("some-model", [Message.user("hi")])))
    (exchange,) = read_trace(path)
    assert exchange.provider == "openai"
    assert exchange.request["headers"]["authorization"] == "[REDACTED]"
    from golem.trace import reassemble
    assert reassemble(exchange) == events[-1].response
    assert timing(exchange).output_tokens == 9


async def test_a_call_that_is_cancelled_part_way_says_so(tmp_path):
    path = tmp_path / "t.jsonl"

    async def slow():
        yield b'event: message_start\ndata: {"type": "message_start", "message": {"model": "m", "usage": {"input_tokens": 5, "output_tokens": 0}}}\n\n'
        await asyncio.sleep(10)
        yield b"never"

    provider, _ = traced(AnthropicProvider, lambda r: httpx.Response(200, content=slow()), path)

    async def consume():
        async for _ in provider.stream(Request("m", [Message.user("hi")])):
            pass

    task = asyncio.create_task(consume())
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    reply = records(path)[-1]
    assert reply["type"] == "response" and reply["incomplete"] is True
    assert reply["lines"][0][1].startswith("event: message_start")
    lines = list(show(read_trace(path)))
    assert any("stopped reading before the response finished" in line for line in lines)


async def test_a_call_that_fails_to_connect_is_recorded_with_its_error(tmp_path):
    path = tmp_path / "t.jsonl"

    def refuse(request):
        raise httpx.ConnectError(f"connection refused (key {KEY})")

    tracer = Tracer(path)
    client = httpx.AsyncClient(transport=TracingTransport(httpx.MockTransport(refuse), tracer))
    with pytest.raises(httpx.ConnectError):
        await client.post("https://api.anthropic.com/v1/messages", json={"model": "m", "messages": []})
    reply = records(path)[-1]
    assert reply["error"] == "ConnectError: connection refused (key [REDACTED])" and "status" not in reply


async def test_an_http_error_shows_the_body(tmp_path):
    path = tmp_path / "t.jsonl"
    body = json.dumps({"type": "error", "error": {"type": "invalid_request_error", "message": "messages: roles must alternate"}})
    provider, _ = traced(AnthropicProvider, lambda r: httpx.Response(400, content=body.encode()), path)
    with pytest.raises(Exception):
        await drain(provider.stream(Request("m", [Message.user("hi")])))
    text = "\n".join(show(read_trace(path)))
    assert "HTTP 400" in text and "roles must alternate" in text


async def test_a_compressed_response_is_recorded_readably_and_passed_on_untouched(tmp_path):
    import gzip

    path = tmp_path / "t.jsonl"
    provider, _ = traced(AnthropicProvider, lambda r: httpx.Response(
        200, headers={"content-type": "text/event-stream", "content-encoding": "gzip"},
        content=chunked(gzip.compress(ANTHROPIC_STREAM), 50)), path)
    events = await drain(provider.stream(Request("claude-opus-5-5", [Message.user("hi")])))
    assert isinstance(events[-1], MessageStop)
    assert read_trace(path)[0].raw.encode() + b"\n" == ANTHROPIC_STREAM


def test_a_call_still_in_flight_when_golem_died(tmp_path):
    path = tmp_path / "t.jsonl"
    Tracer(path).write({"type": "request", "n": 1, "time": "2026-12-05T10:00:00.000+00:00", "method": "POST",
                        "url": "https://api.anthropic.com/v1/messages", "headers": {}, "body": {"model": "m", "messages": []}})
    with path.open("a") as f:
        f.write('{"type": "response", "n": 1, "lin')  # cut off by the crash
    (exchange,) = read_trace(path)
    assert exchange.response is None
    assert any("no response recorded" in line for line in show([exchange]))


# --- reading: what's new each call, and noticing when history changes ------------------------------


def _exchange_lines(stop: str, text: str, out: int) -> list:
    events = [
        ("message_start", {"type": "message_start", "message": {"model": "m", "usage": {"input_tokens": 10, "output_tokens": 1}}}),
        ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
        ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}}),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        ("message_delta", {"type": "message_delta", "delta": {"stop_reason": stop}, "usage": {"output_tokens": out}}),
        ("message_stop", {"type": "message_stop"}),
    ]
    lines, ms = [], 0
    for name, data in events:
        ms += 100
        lines += [[ms, f"event: {name}"], [ms, f"data: {json.dumps(data)}"], [ms, ""]]
    return lines


def _write_exchange(tracer: Tracer, n: int, messages: list, reply: str) -> None:
    tracer.write({"type": "request", "n": n, "time": "2026-12-05T10:00:00.000+00:00", "method": "POST",
                  "url": "https://api.anthropic.com/v1/messages", "headers": {}, "body": {"model": "m", "messages": messages}})
    tracer.write({"type": "response", "n": n, "elapsed_ms": 1100, "status": 200,
                  "headers": {"request-id": f"req_{n}"}, "lines": _exchange_lines("end_turn", reply, 50)})


def test_show_lists_only_whats_new_and_flags_a_changed_history(tmp_path):
    tracer = Tracer(tmp_path / "t.jsonl")
    first = [{"role": "user", "content": [{"type": "text", "text": "hello", "cache_control": {"type": "ephemeral"}}]}]
    second = [{"role": "user", "content": [{"type": "text", "text": "hello"}]},
              {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "shell", "input": {"command": "ls"}}]},
              {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "a.py", "is_error": True}]}]
    third = [{"role": "user", "content": [{"type": "text", "text": "hello, edited"}]}, *second[1:]]
    for n, messages in enumerate((first, second, third), 1):
        _write_exchange(tracer, n, messages, f"reply {n}")
    text = "\n".join(show(read_trace(tracer.path)))

    assert "#1  10:00:00  anthropic  m  HTTP 200  first token 0.3s  total 1.1s" in text
    assert "→ 3 messages, 2 new:" in text  # a moved cache marker doesn't count as a change
    assert 'assistant: shell({"command": "ls"})' in text and 'user: result error[t1] "a.py"' in text
    assert "history differs from the previous request (expect a prompt cache miss)" in text
    assert '← end_turn: 10 in, 50 out' in text and 'text "reply 2"' in text and "request id req_3" in text


def test_timing_from_the_line_stamps(tmp_path):
    tracer = Tracer(tmp_path / "t.jsonl")
    _write_exchange(tracer, 1, [], "hi")
    t = timing(read_trace(tracer.path)[0])
    assert (t.first_token_ms, t.total_ms, t.output_tokens) == (300, 1100, 50)
    assert t.tokens_per_second == pytest.approx(50 / 0.8)


# --- the command line ---------------------------------------------------------------------------


@pytest.fixture
def recorded(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    from golem.trace import traces_dir

    tracer = Tracer(traces_dir() / "20261205-100000-abcd.jsonl")
    _write_exchange(tracer, 1, [{"role": "user", "content": "hi"}], "hello there")
    return tracer.path


def _run(argv, capsys) -> str:
    from golem.__main__ import _trace_command

    _trace_command(argv)
    return capsys.readouterr().out


def test_golem_trace_show(recorded, capsys):
    for argv in ([], ["show"], ["show", "latest"], ["20261205-10"], [str(recorded)]):
        out = _run(argv, capsys)
        assert out.startswith(str(recorded)) and 'user: text "hi"' in out and 'text "hello there"' in out


def test_golem_trace_raw_is_the_sse_body_ready_to_use_as_a_fixture(recorded, capsys):
    out = _run(["--raw", "1"], capsys)
    assert out.startswith("event: message_start\ndata: {")
    events = [json.loads(line[5:]) for line in out.splitlines() if line.startswith("data:")]
    assert events[-1] == {"type": "message_stop"}


def test_golem_trace_full_and_a_missing_call(recorded, capsys):
    full = json.loads(_run(["show", "--full", "1"], capsys))
    assert full["request"]["body"]["messages"] == [{"role": "user", "content": "hi"}]
    assert full["response"]["status"] == 200
    with pytest.raises(SystemExit, match="no call 7"):
        _run(["--raw", "7"], capsys)
    with pytest.raises(SystemExit, match="no trace matching 'nope'"):
        _run(["nope"], capsys)


# --- wiring -----------------------------------------------------------------------------------------


def test_trace_file_is_named_after_the_session_and_private(tmp_path, monkeypatch):
    import stat

    from golem.app import build_tracer, new_conversation
    from golem.config import load_config
    from golem.sessions import SessionStore

    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    config = load_config(tmp_path, env={"HOME": str(tmp_path)})
    conversation = new_conversation(config, tmp_path, SessionStore(tmp_path / "sessions"))
    tracer = build_tracer(conversation)
    assert tracer.path.stem == conversation.journal.id
    tracer.write({"type": "request", "n": 1})
    assert stat.S_IMODE(tracer.path.stat().st_mode) == 0o600


def test_tracing_is_off_unless_asked_for(tmp_path):
    from golem.config import load_config

    assert load_config(tmp_path, env={"HOME": str(tmp_path)})["trace"] is False
    assert load_config(tmp_path, env={"HOME": str(tmp_path), "GOLEM_TRACE": "true"})["trace"] is True

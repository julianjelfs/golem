"""Both OpenAI adapters, Chat Completions and Responses, held to the same scripted conversations.

A conversation is scripted once, neutrally: what the model says each turn. Each
API has a fake that renders a turn in its own wire format, and a decoder that
reads what golem sent back into the same neutral form. The tests then assert the
same things of both: if an adapter needs a different assertion, the message
model isn't as neutral as it claims.
"""

import json
from dataclasses import dataclass, field

import httpx
import pytest
from test_streaming import chunked, drain, sse

from golem import Agent, Message, StopReason, Text, ToolRegistry, Usage
from golem.messages import (
    Effort,
    MessageStop,
    Opaque,
    Request,
    TextDelta,
    ThinkingDelta,
    ToolCall,
    ToolCallStart,
    ToolSpec,
)
from golem.providers import (
    OpenAIProvider,
    OpenAIResponsesProvider,
    ProviderError,
    StreamIncomplete,
)
from golem.providers import anthropic as anthropic_wire
from golem.providers import openai as chat_wire
from golem.providers import openai_responses as responses_wire


@dataclass
class Turn:
    """What the model does in one reply."""

    text: str = ""
    calls: list[tuple[str, str, str]] = field(default_factory=list)  # (id, name, raw JSON arguments)
    stop: str = "end"  # end | tool | length | refusal | filter
    refusal: str = ""
    usage: tuple[int, int, int] = (100, 40, 20)  # input including cached, cached, output


# --- Chat Completions, faked -----------------------------------------------------------------------


def halves(s):
    return [s[: len(s) // 2], s[len(s) // 2:]] if s else []


def chat_stream(turn: Turn) -> bytes:
    def chunk(delta=None, finish=None, usage=None):
        return {"id": "c", "object": "chat.completion.chunk", "model": "gpt-test",
                "choices": [] if delta is None and finish is None else [{"index": 0, "delta": delta or {}, "finish_reason": finish}],
                **({"usage": usage} if usage else {})}

    events = [chunk({"role": "assistant", "content": ""})]
    events += [chunk({"content": part}) for part in halves(turn.text)]
    if turn.refusal:
        events.append(chunk({"refusal": turn.refusal}))
    for n, (cid, name, args) in enumerate(turn.calls):
        events.append(chunk({"tool_calls": [{"index": n, "id": cid, "type": "function", "function": {"name": name, "arguments": ""}}]}))
        events += [chunk({"tool_calls": [{"index": n, "function": {"arguments": part}}]}) for part in halves(args)]
    finish = {"end": "stop", "refusal": "stop", "tool": "tool_calls", "length": "length", "filter": "content_filter"}[turn.stop]
    events.append(chunk({}, finish=finish))
    total, cached, output = turn.usage
    events.append(chunk(usage={"prompt_tokens": total, "completion_tokens": output,
                               "prompt_tokens_details": {"cached_tokens": cached}}))
    return sse([(None, e) for e in events] + [(None, "[DONE]")])


def chat_view(body: dict) -> list:
    out = []
    for m in body["messages"]:
        if m["role"] == "assistant":
            calls = [(c["id"], c["function"]["name"], json.loads(c["function"]["arguments"])) for c in m.get("tool_calls", [])]
            out.append(("assistant", m.get("content") or "", calls))
        elif m["role"] == "tool":
            out.append(("result", m["tool_call_id"], m["content"]))
        else:
            out.append((m["role"], m["content"]))
    return out


# --- Responses, faked ------------------------------------------------------------------------------


REASONING = {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "gAAAA-secret-thoughts"}


def responses_items(turn: Turn) -> list[dict]:
    items = [dict(REASONING)]  # every reply starts with reasoning, as a reasoning model's does
    if turn.text or turn.refusal:
        content = ([{"type": "output_text", "text": turn.text, "annotations": []}] if turn.text else []) + \
                  ([{"type": "refusal", "refusal": turn.refusal}] if turn.refusal else [])
        items.append({"type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
                      "phase": "final_answer", "content": content})
    for cid, name, args in turn.calls:
        items.append({"type": "function_call", "id": f"fc_{cid}", "call_id": cid, "name": name,
                      "arguments": args, "status": "completed"})
    return items


def responses_stream(turn: Turn, cut: bool = False) -> bytes:
    items = responses_items(turn)
    events = [{"type": "response.created", "response": {"status": "in_progress", "output": []}}]
    for i, item in enumerate(items):
        if item["type"] == "message":
            events.append({"type": "response.output_item.added", "output_index": i,
                           "item": {**item, "content": [], "status": "in_progress"}})
            events += [{"type": "response.output_text.delta", "item_id": item["id"], "output_index": i,
                        "content_index": 0, "delta": part, "logprobs": []} for part in halves(turn.text)]
            if turn.refusal:
                events.append({"type": "response.refusal.delta", "item_id": item["id"], "output_index": i,
                               "content_index": 0, "delta": turn.refusal})
        elif item["type"] == "function_call":
            events.append({"type": "response.output_item.added", "output_index": i,
                           "item": {**item, "arguments": "", "status": "in_progress"}})
            events += [{"type": "response.function_call_arguments.delta", "item_id": item["id"], "output_index": i,
                        "delta": part} for part in halves(item["arguments"])]
        else:
            events.append({"type": "response.output_item.added", "output_index": i, "item": item})
        events.append({"type": "response.output_item.done", "output_index": i, "item": item})
    total, cached, output = turn.usage
    status, reason = {"length": ("incomplete", "max_output_tokens"),
                      "filter": ("incomplete", "content_filter")}.get(turn.stop, ("completed", None))
    response = {"id": "resp_1", "object": "response", "model": "gpt-test", "status": status,
                "incomplete_details": {"reason": reason} if reason else None, "output": items,
                "usage": {"input_tokens": total, "input_tokens_details": {"cached_tokens": cached},
                          "output_tokens": output, "output_tokens_details": {"reasoning_tokens": 7},
                          "total_tokens": total + output}}
    events.append({"type": f"response.{status}", "response": response})
    if cut:
        events = events[:-1]
    for n, e in enumerate(events):
        e["sequence_number"] = n
    return sse([(e["type"], e) for e in events])


def responses_view(body: dict) -> list:
    out: list = [("system", body["instructions"])] if "instructions" in body else []
    for item in body["input"]:
        kind = item.get("type")
        if kind == "message" and item["role"] == "user":
            out.append(("user", "".join(p["text"] for p in item["content"])))
        elif kind in ("message", "function_call", "reasoning"):
            if not out or out[-1][0] != "assistant" or (kind == "message" and out[-1][1]):
                out.append(("assistant", "", []))
            _, text, calls = out[-1]
            if kind == "message":
                out[-1] = ("assistant", text + "".join(p["text"] for p in item["content"]), calls)
            elif kind == "function_call":
                calls.append((item["call_id"], item["name"], json.loads(item["arguments"])))
        elif kind == "function_call_output":
            out.append(("result", item["call_id"], item["output"]))
    return out


def chat_effort(body):
    return body.get("reasoning_effort")


def responses_effort(body):
    return (body.get("reasoning") or {}).get("effort")


@dataclass
class Api:
    name: str
    provider: type
    stream: object
    view: object
    effort: object
    stream_error: dict
    cut: object


APIS = [
    Api("chat", OpenAIProvider, chat_stream, chat_view, chat_effort,
        {"error": {"type": "server_error", "message": "boom"}},
        lambda turn: chat_stream(turn).rsplit(b"data: [DONE]", 1)[0]),
    Api("responses", OpenAIResponsesProvider, responses_stream, responses_view, responses_effort,
        {"type": "error", "code": "server_error", "message": "boom", "param": None},
        lambda turn: responses_stream(turn, cut=True)),
]


@pytest.fixture(params=APIS, ids=lambda a: a.name)
def api(request):
    return request.param


class Fake:
    """A scripted OpenAI endpoint for one API. Each item: a Turn, raw bytes, or an httpx.Response."""

    def __init__(self, api: Api, *script):
        self.api = api
        self.script = list(script)
        self.bodies: list[dict] = []
        self.paths: list[str] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.bodies.append(json.loads(request.content))
        self.paths.append(request.url.path)
        step = self.script.pop(0)
        if isinstance(step, httpx.Response):
            return step
        body = step if isinstance(step, bytes) else self.api.stream(step)
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=chunked(body))

    def provider(self):
        return self.api.provider(api_key="k", client=httpx.AsyncClient(transport=httpx.MockTransport(self.handler)))

    def views(self):
        return [self.api.view(b) for b in self.bodies]


def tools_for_test():
    tools = ToolRegistry()

    @tools.tool
    def read_file(path: str) -> str:
        """Read a file."""
        if path == "missing.txt":
            raise FileNotFoundError(path)
        return f"contents of {path}"

    return tools


# --- the shared conversations ---------------------------------------------------------------------


async def test_a_text_reply_streams_and_usage_means_the_same(api):
    fake = Fake(api, Turn(text="Hello there.", usage=(100, 40, 20)))
    events = await drain(fake.provider().stream(Request("gpt-test", [Message.user("hi")], system="Be brief.")))
    assert "".join(e.text for e in events if isinstance(e, TextDelta)) == "Hello there."
    response = next(e.response for e in events if isinstance(e, MessageStop))
    assert response.message.text == "Hello there." and response.stop_reason is StopReason.END_TURN
    assert response.usage == Usage(input_tokens=60, output_tokens=20, cache_read_tokens=40)
    assert fake.views() == [[("system", "Be brief."), ("user", "hi")]]


async def test_parallel_tool_calls_and_their_results_round_trip(api):
    fake = Fake(api,
                Turn(text="Let me look.", stop="tool", calls=[("call_a", "read_file", '{"path": "a.txt"}'),
                                                              ("call_b", "read_file", '{"path": "missing.txt"}')]),
                Turn(text="a.txt is there; missing.txt isn't."))
    result = await Agent(fake.provider(), "gpt-test", tools_for_test(), system="sys").run("check both")
    assert result.text == "a.txt is there; missing.txt isn't." and result.turns == 2
    assert fake.views()[1] == [
        ("system", "sys"),
        ("user", "check both"),
        ("assistant", "Let me look.", [("call_a", "read_file", {"path": "a.txt"}),
                                       ("call_b", "read_file", {"path": "missing.txt"})]),
        ("result", "call_a", "contents of a.txt"),
        ("result", "call_b", "Error: FileNotFoundError: missing.txt"),  # no error flag in either API
    ]


async def test_a_three_turn_conversation_keeps_its_history_in_order(api):
    fake = Fake(api,
                Turn(stop="tool", calls=[("c1", "read_file", '{"path": "x"}')]),
                Turn(text="x read."),
                Turn(text="Done again."))
    agent = Agent(fake.provider(), "gpt-test", tools_for_test())
    first = await agent.run("read x")
    await agent.run([*first.messages, Message.user("and again?")])
    assert fake.views()[2] == [
        ("user", "read x"),
        ("assistant", "", [("c1", "read_file", {"path": "x"})]),
        ("result", "c1", "contents of x"),
        ("assistant", "x read.", []),
        ("user", "and again?"),
    ]


async def test_mangled_arguments_go_back_to_the_model_as_an_error(api):
    fake = Fake(api, Turn(stop="tool", calls=[("c1", "read_file", '{"path": "a.t')]), Turn(text="Sorry."))
    await Agent(fake.provider(), "gpt-test", tools_for_test()).run("go")
    (_, _, error) = fake.views()[1][-1]
    assert "JSON" in error or "json" in error


async def test_running_out_of_output_tokens(api):
    fake = Fake(api, Turn(text="This is going to be a long", stop="length"))
    response = next(e.response for e in await drain(fake.provider().stream(Request("gpt-test", [Message.user("hi")])))
                    if isinstance(e, MessageStop))
    assert response.stop_reason is StopReason.MAX_TOKENS


async def test_a_refusal_stops_the_run_and_stays_out_of_the_history(api):
    fake = Fake(api, Turn(refusal="I can't help with that.", stop="refusal"))
    result = await Agent(fake.provider(), "gpt-test").run("something bad")
    assert result.stop_reason is StopReason.REFUSAL
    assert result.refusal.explanation == "I can't help with that."
    assert [m.role for m in result.messages] == ["user"]


async def test_a_content_filter(api):
    fake = Fake(api, Turn(text="Well,", stop="filter"))
    result = await Agent(fake.provider(), "gpt-test").run("something bad")
    assert result.stop_reason is StopReason.REFUSAL and result.refusal.category == "content_filter"


async def test_rate_limited_before_streaming(api):
    fake = Fake(api, httpx.Response(429, headers={"retry-after": "3"},
                                    json={"error": {"type": "requests", "code": "rate_limit_exceeded", "message": "slow down"}}))
    with pytest.raises(ProviderError) as e:
        await drain(fake.provider().stream(Request("gpt-test", [Message.user("hi")])))
    assert e.value.status == 429 and e.value.retryable and e.value.retry_after == 3


async def test_an_error_part_way_through_the_stream(api):
    fake = Fake(api, sse([(None if api.name == "chat" else "error", api.stream_error)]))
    with pytest.raises(ProviderError) as e:
        await drain(fake.provider().stream(Request("gpt-test", [Message.user("hi")])))
    assert e.value.status == 500 and e.value.retryable


async def test_a_stream_cut_off_before_the_end(api):
    fake = Fake(api, api.cut(Turn(text="Half a")))
    with pytest.raises(StreamIncomplete):
        await drain(fake.provider().stream(Request("gpt-test", [Message.user("hi")])))


async def test_effort_reaches_the_api(api):
    fake = Fake(api, Turn(text="ok"))
    await drain(fake.provider().stream(Request("gpt-test", [Message("user", [Effort("high"), Text("hi")])])))
    assert api.effort(fake.bodies[0]) == "high"


async def test_tool_calls_stream_as_they_form(api):
    fake = Fake(api, Turn(stop="tool", calls=[("c1", "read_file", '{"path": "a"}')]))
    events = await drain(fake.provider().stream(Request("gpt-test", [Message.user("hi")])))
    (start,) = [e for e in events if isinstance(e, ToolCallStart)]
    assert (start.id, start.name) == ("c1", "read_file")


# --- what only the Responses API has -----------------------------------------------------------------


async def test_responses_sends_reasoning_back_verbatim_with_item_ids_and_phase():
    api = APIS[1]
    fake = Fake(api, Turn(text="Looking.", stop="tool", calls=[("c1", "read_file", '{"path": "x"}')]), Turn(text="ok"))
    await Agent(fake.provider(), "gpt-test", tools_for_test()).run("go")
    sent = fake.bodies[1]["input"]
    assert [i.get("type") for i in sent] == ["message", "reasoning", "message", "function_call", "function_call_output"]
    assert sent[1] == REASONING  # encrypted reasoning, untouched, in its place
    assert sent[2] == {"type": "message", "role": "assistant", "id": "msg_1", "phase": "final_answer",
                       "content": [{"type": "output_text", "text": "Looking."}]}
    assert sent[3] == {"type": "function_call", "id": "fc_c1", "call_id": "c1", "name": "read_file",
                       "arguments": '{"path": "x"}'}
    body = fake.bodies[0]
    assert fake.paths[0] == "/v1/responses"
    assert body["store"] is False and body["include"] == ["reasoning.encrypted_content"] and body["stream"] is True
    assert body["tools"] == [{"type": "function", "name": "read_file", "description": "Read a file.",
                              "parameters": body["tools"][0]["parameters"], "strict": False}]


async def test_responses_shows_reasoning_summaries_when_asked():
    stream = sse([(e["type"], e) for e in [
        {"type": "response.output_item.added", "output_index": 0, "item": {"type": "reasoning", "id": "rs", "summary": []}},
        {"type": "response.reasoning_summary_text.delta", "item_id": "rs", "output_index": 0, "summary_index": 0,
         "delta": "Considering the options."},
        {"type": "response.completed", "response": {"status": "completed", "output": [], "usage": {}}},
    ]])
    fake = Fake(APIS[1], stream)
    events = await drain(fake.provider().stream(Request("gpt-test", [Message.user("hi")], show_thinking=True)))
    assert [e.text for e in events if isinstance(e, ThinkingDelta)] == ["Considering the options."]
    assert fake.bodies[0]["reasoning"] == {"summary": "auto"}


def test_responses_only_blocks_stay_with_the_responses_api():
    reasoning = Opaque(responses_wire.OPAQUE, dict(REASONING))
    ids = Opaque(responses_wire.OPAQUE, {"type": responses_wire.ITEM_IDS, "messages": [["msg_1", None]], "calls": {}})
    history = [Message.user("hi"), Message("assistant", [reasoning, Text("Hello."), ids]), Message.user("more")]
    request = Request("m", history, tools=[ToolSpec("t", "T.", {"type": "object", "properties": {}})])
    # Chat Completions and Anthropic see the text alone.
    assert chat_wire.messages_to_wire(request)[1] == {"role": "assistant", "content": "Hello."}
    assert anthropic_wire.request_to_wire(request)["messages"][1]["content"] == [{"type": "text", "text": "Hello."}]
    # A message golem got from another provider has no ids to send.
    plain = Request("m", [Message.user("hi"), Message("assistant", [Text("Hi."), ToolCall("t1", "t", {})])])
    assert responses_wire.input_to_wire(plain)[1:] == [
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Hi."}]},
        {"type": "function_call", "call_id": "t1", "name": "t", "arguments": "{}"},
    ]


def test_another_models_reasoning_is_dropped_on_a_switch():
    from golem.router import RoutedProvider, Target

    a, b = Target("openai", "gpt-big"), Target("openai", "gpt-small")
    router = RoutedProvider("main", [a, b], lambda t, n: None)
    message = Message("assistant", [Opaque(responses_wire.OPAQUE, dict(REASONING)), Text("Hi.")])
    router._made_by[id(message)] = (a, message)
    (sent,) = router._messages_for(Request("gpt-big", [message]), b)
    assert sent.content == [Text("Hi.")]


def test_the_config_chooses_the_api(tmp_path, monkeypatch):
    from golem import app
    from golem.config import load_config

    home = tmp_path / "home"
    (home / ".config" / "golem").mkdir(parents=True)
    (home / ".config" / "golem" / "config.toml").write_text(
        'provider = "openai"\nmodel = "gpt-test"\n[providers.openai]\napi = "responses"\n')
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    config = load_config(tmp_path, {"HOME": str(home)})
    pool = app.ProviderPool(config)
    inner = pool.inner("openai")
    while hasattr(inner, "inner"):
        inner = inner.inner
    assert isinstance(inner, OpenAIResponsesProvider)

"""Wire-format tests. Fixtures are hand-written from the API docs, not recorded:
replace them with real recorded responses once there are API keys to hand."""

import json

import httpx
import pytest

from golem import Message, Request, StopReason, Text, ToolCall, ToolResult, Usage
from golem.messages import Opaque, ToolSpec
from golem.providers import AnthropicProvider, OpenAIProvider, ProviderError
from golem.providers import anthropic as anth
from golem.providers import openai as oai

HISTORY = [
    Message.user("weather in Paris?"),
    Message(
        "assistant",
        [
            Opaque("anthropic", {"type": "thinking", "thinking": "", "signature": "sig"}),
            Text("Checking."),
            ToolCall("t1", "weather", {"city": "Paris"}),
        ],
    ),
    Message("user", [ToolResult("t1", "rain", is_error=False)]),
]
SPEC = ToolSpec("weather", "Get weather", {"type": "object", "properties": {"city": {"type": "string"}}})


def test_anthropic_request_wire():
    body = anth.request_to_wire(Request("claude-opus-5-5", HISTORY, system="be brief", tools=[SPEC]))
    assert body["system"] == "be brief"
    assert body["tools"][0]["input_schema"] == SPEC.input_schema
    assistant = body["messages"][1]["content"]
    # Thinking block passed back untouched, first.
    assert assistant[0] == {"type": "thinking", "thinking": "", "signature": "sig"}
    assert assistant[2] == {"type": "tool_use", "id": "t1", "name": "weather", "input": {"city": "Paris"}}
    assert body["messages"][2]["content"][0]["tool_use_id"] == "t1"


def test_anthropic_response_wire():
    r = anth.response_from_wire(
        {
            "model": "claude-opus-5-5",
            "stop_reason": "tool_use",
            "content": [
                {"type": "thinking", "thinking": "", "signature": "s"},
                {"type": "tool_use", "id": "t2", "name": "weather", "input": {"city": "Rome"}},
            ],
            "usage": {
                "input_tokens": 100,
                "output_tokens": 20,
                "cache_read_input_tokens": 50,
                "cache_creation_input_tokens": None,
            },
        }
    )
    assert r.stop_reason is StopReason.TOOL_USE
    assert isinstance(r.message.content[0], Opaque)
    assert r.message.tool_calls == [ToolCall("t2", "weather", {"city": "Rome"})]
    assert r.usage == Usage(100, 20, 50, 0)


def test_openai_request_wire_drops_foreign_blocks_and_splits_tool_results():
    msgs = oai.request_to_wire(Request("some-model", HISTORY, system="be brief", tools=[SPEC]))["messages"]
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "tool"]
    assistant = msgs[2]
    assert assistant["content"] == "Checking."
    assert json.loads(assistant["tool_calls"][0]["function"]["arguments"]) == {"city": "Paris"}
    assert msgs[3] == {"role": "tool", "tool_call_id": "t1", "content": "rain"}


def test_openai_response_wire_normalises_usage_and_bad_json():
    r = oai.response_from_wire(
        {
            "model": "m",
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {"id": "c1", "type": "function", "function": {"name": "weather", "arguments": '{"city": "Oslo"}'}},
                            {"id": "c2", "type": "function", "function": {"name": "weather", "arguments": '{"city": '}},
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 100, "completion_tokens": 7, "prompt_tokens_details": {"cached_tokens": 60}},
        }
    )
    assert r.stop_reason is StopReason.TOOL_USE
    c1, c2 = r.message.tool_calls
    assert c1.input == {"city": "Oslo"}
    assert "__invalid_json__" in c2.input
    assert r.usage == Usage(input_tokens=40, output_tokens=7, cache_read_tokens=60)


async def test_anthropic_http_headers_and_errors():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(request.headers)
        return httpx.Response(429, headers={"retry-after": "12"}, text='{"error": "rate_limit"}')

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = AnthropicProvider(api_key="k", client=client)
    with pytest.raises(ProviderError) as exc:
        await provider.complete(Request("claude-opus-5-5", [Message.user("hi")]))
    assert exc.value.retryable and exc.value.retry_after == 12.0
    assert seen["x-api-key"] == "k"
    assert seen["anthropic-version"] == anth.API_VERSION


async def test_openai_http_auth_header():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == "Bearer k"
        return httpx.Response(
            200,
            json={"model": "m", "choices": [{"finish_reason": "stop", "message": {"content": "hi"}}], "usage": {}},
        )

    provider = OpenAIProvider(api_key="k", client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    r = await provider.complete(Request("m", [Message.user("hi")]))
    assert r.message.text == "hi"

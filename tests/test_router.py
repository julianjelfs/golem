"""Roles and fallbacks: golem.router, and how app wires it up."""

import json
from pathlib import Path

import httpx
import pytest
from test_streaming import ANTHROPIC_STREAM, OPENAI_STREAM, chunked, drain, sse
from test_window import long_history

from golem import Agent, Message, Response, StopReason, Text, ToolRegistry, Usage
from golem import app as golem_app
from golem.config import ConfigError, load_config
from golem.conversation import Conversation
from golem.credentials import CredentialError
from golem.messages import (
    MessageStop,
    ModelSwitch,
    Opaque,
    Request,
    StreamReset,
    TextDelta,
)
from golem.pricing import Meter, PriceTable
from golem.providers import (
    AnthropicProvider,
    OpenAIProvider,
    ProviderError,
    RetryingProvider,
    RetryPolicy,
)
from golem.providers.base import events_from_response
from golem.router import FOREVER, RoutedProvider, Target, fallback_reason, parse_target
from golem.window import ContextEvent

A, B, C = Target("anthropic", "big"), Target("anthropic", "medium"), Target("openai", "other")
REQ = Request("big", [Message.user("hi")])


def answer(text, stop=StopReason.END_TURN, model="m"):
    return Response(Message("assistant", [Text(text)]), stop, Usage(10, 5), model)


class Fake:
    """Plays a script, one item per call: a Response, an exception, or ("partial", text, exception)."""

    def __init__(self, *script):
        self.script = list(script)
        self.requests: list[Request] = []
        self.name = "fake"

    async def stream(self, request):
        self.requests.append(request)
        step = self.script.pop(0)
        if isinstance(step, BaseException):
            raise step
        if isinstance(step, tuple):
            _, text, error = step
            yield TextDelta(0, text)
            raise error
        async for event in events_from_response(step):
            yield event


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def routed(fakes: dict, chain=(A, B), clock=None, cooldown=300.0):
    connected = []

    def connect(target, has_next):
        connected.append((target, has_next))
        provider = fakes[target]
        if isinstance(provider, BaseException):
            raise provider
        return provider

    router = RoutedProvider("main", list(chain), connect, cooldown=cooldown, clock=clock or Clock())
    router.connected = connected
    return router


def final(events):
    return next(e.response for e in events if isinstance(e, MessageStop))


# --- classifying failures ----------------------------------------------------------------------


@pytest.mark.parametrize("error, bench", [
    (ProviderError("p", 401, "bad key"), FOREVER),
    (ProviderError("p", 403, "no"), FOREVER),
    (ProviderError("p", 404, "no such model"), FOREVER),
    (CredentialError("No API key"), FOREVER),
    (ProviderError("p", 529, '{"type":"overloaded_error"}'), 1.0),
    (ProviderError("p", 503, ""), 1.0),
    (ProviderError("p", 429, ""), 1.0),
    (ProviderError("p", 500, ""), 1.0),
    (ProviderError("p", 0, "cut off"), 1.0),
    (httpx.ConnectError("refused"), 1.0),
])
def test_what_falls_back_and_for_how_long(error, bench):
    assert fallback_reason(error)[1] == bench


@pytest.mark.parametrize("error", [ProviderError("p", 400, "bad request"), ValueError("a bug")])
def test_what_does_not_fall_back(error):
    assert fallback_reason(error) is None


def test_parse_target():
    assert parse_target("openai:gpt-x", "anthropic") == Target("openai", "gpt-x")
    assert parse_target(" claude-haiku-5-5 ", "anthropic") == Target("anthropic", "claude-haiku-5-5")
    with pytest.raises(ValueError):
        parse_target("openai:", "anthropic")


# --- the router ----------------------------------------------------------------------------------


async def test_the_primary_answers_without_fuss():
    router = routed({A: Fake(answer("hello")), B: Fake()})
    events = await drain(router.stream(REQ))
    assert final(events).message.text == "hello"
    assert not any(isinstance(e, ModelSwitch) for e in events)
    assert router.serving == A and router.connected == [(A, True)]


async def test_a_bad_key_falls_back_once_and_stays_fallen_back():
    primary, fallback = Fake(ProviderError("p", 401, "invalid x-api-key")), Fake(answer("from B"), answer("B again"))
    router = routed({A: primary, B: fallback})

    events = await drain(router.stream(REQ))
    (switch,) = [e for e in events if isinstance(e, ModelSwitch)]
    assert (switch.from_model, switch.to_model) == ("anthropic:big", "anthropic:medium")
    assert "401" in switch.reason
    assert final(events).message.text == "from B"
    assert fallback.requests[0].model == "medium"

    # Benched for good: the next call goes straight to B, with nothing to announce.
    events = await drain(router.stream(REQ))
    assert final(events).message.text == "B again"
    assert not any(isinstance(e, ModelSwitch) for e in events)
    assert len(primary.requests) == 1
    assert "benched: refused our credentials (401)" in router.describe()


async def test_an_overloaded_primary_is_benched_for_the_cooldown_then_comes_back():
    clock = Clock()
    primary = Fake(ProviderError("p", 529, "overloaded"), answer("A is back"))
    fallback = Fake(answer("B one"), answer("B two"))
    router = routed({A: primary, B: fallback}, clock=clock, cooldown=60)

    assert final(await drain(router.stream(REQ))).message.text == "B one"
    clock.now += 30
    assert final(await drain(router.stream(REQ))).message.text == "B two"
    assert "30s more" in router.describe()

    clock.now += 31
    events = await drain(router.stream(REQ))
    (switch,) = [e for e in events if isinstance(e, ModelSwitch)]
    assert (switch.from_model, switch.to_model) == ("anthropic:medium", "anthropic:big")
    assert "break is over" in switch.reason
    assert final(events).message.text == "A is back"
    assert router.benched == {} and router.serving == A


async def test_a_bad_request_does_not_fall_back():
    fallback = Fake()
    router = routed({A: Fake(ProviderError("p", 400, "messages: bad")), B: fallback})
    with pytest.raises(ProviderError):
        await drain(router.stream(REQ))
    assert fallback.requests == []


async def test_the_last_model_failing_raises_its_error():
    router = routed({A: Fake(ProviderError("p", 500, "a")), B: Fake(ProviderError("p", 500, "b"))})
    with pytest.raises(ProviderError) as e:
        await drain(router.stream(REQ))
    assert e.value.body == "b"


async def test_when_everything_is_benched_it_tries_them_all_anyway():
    clock = Clock()
    router = routed({A: Fake(ProviderError("p", 500, ""), answer("A")), B: Fake(ProviderError("p", 500, ""))}, clock=clock)
    with pytest.raises(ProviderError):
        await drain(router.stream(REQ))
    assert set(router.benched) == {A, B}
    assert final(await drain(router.stream(REQ))).message.text == "A"


async def test_output_already_shown_is_withdrawn_quietly():
    router = routed({A: Fake(("partial", "Half an ans", ProviderError("p", 0, "stream cut off"))), B: Fake(answer("whole"))})
    events = await drain(router.stream(REQ))
    kinds = [type(e).__name__ for e in events]
    assert kinds.index("TextDelta") < kinds.index("StreamReset") < kinds.index("ModelSwitch")
    (reset,) = [e for e in events if isinstance(e, StreamReset)]
    assert reset.quiet


async def test_a_refusal_falls_back_and_the_fallback_answers():
    router = routed({A: Fake(answer("I won't", StopReason.REFUSAL)), B: Fake(answer("Here you go"))})
    agent = Agent(router, "big", ToolRegistry())
    result = await agent.run("please")
    assert result.text == "Here you go" and result.stop_reason is StopReason.END_TURN
    # The refusal never reached the conversation.
    assert [m.text for m in result.messages if m.role == "assistant"] == ["Here you go"]
    assert router.benched[A][1] == "refused"


async def test_a_refusal_from_the_last_model_is_the_answer():
    router = routed({A: Fake(answer("no", StopReason.REFUSAL)), B: Fake(answer("no either", StopReason.REFUSAL))})
    events = await drain(router.stream(REQ))
    assert final(events).stop_reason is StopReason.REFUSAL
    assert final(events).message.text == "no either"


async def test_no_key_for_a_fallback_provider_is_passed_over():
    router = routed({A: CredentialError("No API key for anthropic"), C: Fake(answer("openai here"))}, chain=(A, C))
    events = await drain(router.stream(REQ))
    assert final(events).message.text == "openai here"
    assert router.benched[A] == (FOREVER, "no API key")

    router = routed({A: CredentialError("No API key for anthropic")}, chain=(A,))
    with pytest.raises(CredentialError):
        await drain(router.stream(REQ))


async def test_a_model_chosen_with_slash_model_goes_first_without_a_switch_notice():
    other = Target("openai", "picked")
    picked, fallback = Fake(answer("picked"), ProviderError("p", 503, "")), Fake(answer("B"))
    router = routed({other: picked, B: fallback})
    events = await drain(router.stream(Request("openai:picked", [Message.user("hi")])))
    assert final(events).message.text == "picked" and picked.requests[0].model == "picked"
    assert not any(isinstance(e, ModelSwitch) for e in events)
    # The chosen model's fallbacks are the chain's.
    events = await drain(router.stream(Request("openai:picked", [Message.user("hi")])))
    assert final(events).message.text == "B"
    assert router.targets("big") == [A, B]
    assert router.targets("medium")[0] == Target("anthropic", "medium")


async def test_thinking_written_by_another_model_is_dropped():
    thinking = Opaque("anthropic", {"type": "thinking", "thinking": "hmm", "signature": "SIG"})
    reply = Response(Message("assistant", [thinking, Text("done")]), StopReason.END_TURN, Usage(1, 1), "big")
    clock = Clock()
    primary, fallback = Fake(reply, ProviderError("p", 529, "")), Fake(answer("ok"))
    router = routed({A: primary, B: fallback}, clock=clock)

    first = final(await drain(router.stream(REQ)))
    history = [Message.user("hi"), first.message, Message.user("more")]
    await drain(router.stream(Request("big", history)))

    # A got its own thinking back; B (another model) gets the text alone.
    assert primary.requests[1].messages[1].content == [thinking, Text("done")]
    assert fallback.requests[0].messages[1].content == [Text("done")]
    # Thinking from an unknown writer (a resumed session) is left alone.
    resumed = Message("assistant", [thinking, Text("old")])
    sent = router._messages_for(Request("big", [resumed]), B)
    assert sent[0].content == [thinking, Text("old")]


# --- real providers, real retries ----------------------------------------------------------------


def counting(cls, status, body, calls):
    def handler(request):
        calls.append(json.loads(request.content)["model"])
        if status != 200:
            return httpx.Response(status, content=body)
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=chunked(body))

    return cls(api_key="k", client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))


async def test_overload_skips_the_retries_when_there_is_a_fallback():
    calls_a, calls_b, slept = [], [], []

    async def sleep(seconds):
        slept.append(seconds)

    overloaded = b'{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}'
    raw = {A: counting(AnthropicProvider, 529, overloaded, calls_a), B: counting(AnthropicProvider, 200, ANTHROPIC_STREAM, calls_b)}

    def connect(target, has_next):
        from golem.router import is_overloaded
        return RetryingProvider(raw[target], RetryPolicy(give_up=is_overloaded if has_next else None), sleep=sleep)

    router = RoutedProvider("main", [A, B], connect)
    events = await drain(router.stream(REQ))
    assert calls_a == ["big"] and slept == []  # one try, no backoff
    assert calls_b == ["medium"]
    assert any(isinstance(e, ModelSwitch) and "overloaded" in e.reason for e in events)


async def test_persistent_server_errors_are_retried_then_fall_back():
    calls_a, calls_b = [], []

    async def sleep(seconds):
        pass

    raw = {A: counting(AnthropicProvider, 500, b'{"error":{"type":"api_error"}}', calls_a),
           C: counting(OpenAIProvider, 200, OPENAI_STREAM, calls_b)}

    def connect(target, has_next):
        return RetryingProvider(raw[target], RetryPolicy(max_attempts=3), sleep=sleep)

    router = RoutedProvider("main", [A, C], connect)
    events = await drain(router.stream(REQ))
    assert calls_a == ["big"] * 3 and calls_b == ["other"]
    assert [e.text for e in events if isinstance(e, TextDelta)] == ["Two ", "files."]


# --- config and wiring --------------------------------------------------------------------------


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    (home / ".config" / "golem").mkdir(parents=True)
    (tmp_path / "work").mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    return home


def config_with(home: Path, text: str = "", **env):
    (home / ".config" / "golem" / "config.toml").write_text(text)
    return load_config(home.parent / "work", {"HOME": str(home), **env})


def test_default_roles(home):
    config = config_with(home)
    assert golem_app.role_chain(config, "main") == [Target("anthropic", "claude-opus-5-5")]
    assert golem_app.role_chain(config, "fast") == [Target("anthropic", "claude-haiku-5-5")]
    assert golem_app.role_chain(config, "summarise") == [Target("anthropic", "claude-haiku-5-5")]


def test_roles_main_sets_the_model_unless_model_is_set(home):
    config = config_with(home, '[roles]\nmain = ["openai:gpt-x", "anthropic:claude-opus-5-5"]\n')
    assert (config["provider"], config.model) == ("openai", "gpt-x")
    assert config.sources["model"] == "roles.main"
    # No cheap model known for OpenAI: fast falls back to main.
    assert golem_app.role_chain(config, "fast") == [Target("openai", "gpt-x"), Target("anthropic", "claude-opus-5-5")]

    config = config_with(home, 'model = "claude-sonnet-5-5"\n[roles]\nmain = ["claude-opus-5-5", "openai:gpt-x"]\n')
    assert golem_app.role_chain(config, "main") == [
        Target("anthropic", "claude-sonnet-5-5"), Target("anthropic", "claude-opus-5-5"), Target("openai", "gpt-x")]


def test_summary_model_still_works_and_roles_summarise_wins(home):
    config = config_with(home, '[context]\nsummary_model = "claude-sonnet-5-5"\n')
    assert golem_app.role_chain(config, "summarise") == [Target("anthropic", "claude-sonnet-5-5")]
    config = config_with(home, '[context]\nsummary_model = "claude-sonnet-5-5"\n[roles]\nsummarise = ["openai:cheap"]\n')
    assert golem_app.role_chain(config, "summarise") == [Target("openai", "cheap")]


@pytest.mark.parametrize("text", ['[roles]\nmain = ["nope:model"]\n', '[roles]\nfast = ["openai:"]\n',
                                  '[roles]\nmain = "claude-opus-5-5"\n'])
def test_bad_roles_are_refused(home, text):
    with pytest.raises(ConfigError):
        config_with(home, text)


def anthropic_answering(text):
    """An Anthropic stream that answers `text`, reporting whichever model was asked for."""
    def body(model):
        return sse([
            ("message_start", {"type": "message_start", "message": {
                "id": "msg", "type": "message", "role": "assistant", "model": model, "content": [],
                "stop_reason": None, "usage": {"input_tokens": 1000, "output_tokens": 1}}}),
            ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
            ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}}),
            ("content_block_stop", {"type": "content_block_stop", "index": 0}),
            ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 20}}),
            ("message_stop", {"type": "message_stop"}),
        ])
    return body


def fake_apis(monkeypatch, good_keys, calls):
    """Swap app's providers for ones on a mock transport: keys not in good_keys get a 401."""
    def make(cls, answer_for):
        def build(api_key, **kwargs):
            def handler(request):
                model = json.loads(request.content)["model"]
                calls.append((cls.__name__, model))
                if api_key not in good_keys:
                    return httpx.Response(401, content=b'{"type":"error","error":{"type":"authentication_error",'
                                                        b'"message":"invalid x-api-key"}}')
                return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=answer_for(model))
            kwargs["client"] = httpx.AsyncClient(transport=httpx.MockTransport(handler))
            return cls(api_key=api_key, **kwargs)
        return build

    monkeypatch.setattr(golem_app, "AnthropicProvider", make(AnthropicProvider, anthropic_answering("Summary, or an answer.")))
    monkeypatch.setattr(golem_app, "OpenAIProvider", make(OpenAIProvider, lambda model: OPENAI_STREAM))


async def test_done_when_a_bad_key_for_the_primary_falls_back_cleanly(home, monkeypatch, tmp_path):
    calls = []
    fake_apis(monkeypatch, {"good-openai"}, calls)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "revoked")
    monkeypatch.setenv("OPENAI_API_KEY", "good-openai")
    config = config_with(home, '[roles]\nmain = ["claude-opus-5-5", "openai:gpt-fallback"]\n')
    meter = Meter(PriceTable({}))
    agent = golem_app.build_agent(config, tmp_path, meter=meter)

    events = [e async for e in agent.stream(Conversation([Message.user("hello")]))]
    (switch,) = [e for e in events if isinstance(e, ModelSwitch)]
    assert (switch.from_model, switch.to_model) == ("anthropic:claude-opus-5-5", "openai:gpt-fallback")
    assert "401" in switch.reason
    # No retries on a 401; the rest are the fallback carrying on with its tool calls.
    assert calls[:2] == [("AnthropicProvider", "claude-opus-5-5"), ("OpenAIProvider", "gpt-fallback")]
    assert ("AnthropicProvider", "claude-opus-5-5") not in calls[1:]
    assert "Two files." in "".join(e.text for e in events if isinstance(e, TextDelta))


async def test_done_when_summaries_are_costed_under_the_cheap_model(home, monkeypatch, tmp_path):
    calls = []
    fake_apis(monkeypatch, {"good"}, calls)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "good")
    config = config_with(home, '[context]\nstrategy = "summarise"\ntrigger = 1000\n')
    meter = Meter(PriceTable.load())
    agent = golem_app.build_agent(config, tmp_path, meter=meter)

    conversation = Conversation(long_history())
    conversation.add_user_text("and now?")
    events = [e async for e in agent.stream(conversation)]

    assert [e.kind for e in events if isinstance(e, ContextEvent)] == ["summarised"]
    assert [model for _, model in calls] == ["claude-haiku-5-5", "claude-opus-5-5"]
    assert set(meter.lines) == {("anthropic", "claude-haiku-5-5"), ("anthropic", "claude-opus-5-5")}
    assert meter.lines[("anthropic", "claude-haiku-5-5")].calls == 1

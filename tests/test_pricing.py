import asyncio
import io
from pathlib import Path

import pytest
from rich.console import Console

from golem import Message, Response, StopReason, Text, Usage
from golem.messages import MessageStop, Request, StreamReset, UsageUpdate
from golem.pricing import (
    Cost,
    Meter,
    MeteredProvider,
    PriceTable,
    PricingError,
    cost_of,
    format_dollars,
)
from golem.providers import RetryingProvider, RetryPolicy, ScriptedProvider
from golem.providers.base import StreamIncomplete, events_from_response
from golem.ui.repl import cost_table

TABLE = PriceTable.load()
REQ = Request("claude-opus-5-5", [Message.user("hi")])


def test_packaged_prices_load_and_cost_every_kind_of_token():
    price = TABLE.find("anthropic", "claude-opus-5-5")
    usage = Usage(input_tokens=1_000_000, output_tokens=100_000, cache_read_tokens=2_000_000, cache_write_tokens=400_000)
    cost = cost_of(price, usage)
    assert cost == Cost(input=4.0, output=2.0, cache_read=0.4, cache_write=2.0)
    assert cost.total == pytest.approx(8.4)


def test_long_prompts_switch_every_rate_on_haiku():
    price = TABLE.find("anthropic", "claude-haiku-5-5")
    short = cost_of(price, Usage(input_tokens=50_000, cache_read_tokens=50_000, output_tokens=1_000))
    long = cost_of(price, Usage(input_tokens=50_000, cache_read_tokens=50_001, output_tokens=1_000))
    assert short.output == pytest.approx(1_000 * 0.50 / 1e6)
    assert long.output == pytest.approx(1_000 * 2.50 / 1e6)  # the cache reads count towards "prompt"
    assert long.cache_read == pytest.approx(50_001 * 0.05 / 1e6)


def test_dated_model_ids_find_their_price():
    assert TABLE.find("openai", "gpt-5-2025-08-07") is TABLE.find("openai", "gpt-5")
    assert TABLE.find("openai", "gpt-5") is not TABLE.find("openai", "gpt-5-mini")
    assert TABLE.find("anthropic", "claude-unknown-9") is None


def test_user_file_overrides_and_adds(tmp_path: Path):
    mine = tmp_path / "pricing.toml"
    mine.write_text('[anthropic.claude-opus-5-5]\ninput = 1\noutput = 2\n\n[local.llama]\ninput = 0\noutput = 0\n')
    table = PriceTable.load(mine, tmp_path / "missing.toml")
    assert table.find("anthropic", "claude-opus-5-5").standard.input == 1.0
    assert table.find("anthropic", "claude-opus-5-5").standard.cache_read is None  # replaced whole, not merged
    assert table.find("anthropic", "claude-sonnet-5-5") is not None
    assert table.find("local", "llama").standard.output == 0.0


@pytest.mark.parametrize(
    "text, message",
    [
        ("[anthropic.x]\ninput = 'cheap'\n", "non-negative number"),
        ("[anthropic.x]\ninptu = 1\n", "unknown field 'inptu'"),
        ("[anthropic.x]\ninput = 1\nlong_context = { input = 2 }\n", "needs `above`"),
        ("[anthropic\n", "pricing.toml"),
    ],
)
def test_bad_price_files_say_where(tmp_path: Path, text, message):
    bad = tmp_path / "pricing.toml"
    bad.write_text(text)
    with pytest.raises(PricingError, match=message):
        PriceTable.load(bad)


def test_unknown_models_count_tokens_warn_once_and_never_guess():
    meter = Meter(TABLE)
    for _ in range(3):
        meter.record("anthropic", "claude-unknown-9", Usage(10, 5))
    assert meter.usage == Usage(30, 15)
    assert meter.cost.total is None
    assert len(meter.take_warnings()) == 1 and meter.take_warnings() == []


def test_unpublished_rates_leave_only_that_part_unknown():
    meter = Meter(TABLE)  # gpt-5-pro publishes no cached-input price
    cost = meter.record("openai", "gpt-5-pro", Usage(input_tokens=1000, output_tokens=0, cache_read_tokens=500))
    assert cost.input == pytest.approx(0.015) and cost.cache_read is None and cost.total is None
    assert "cache read" in meter.take_warnings()[0]
    assert meter.record("openai", "gpt-5-pro", Usage(1000, 0)).total == pytest.approx(0.015)


def test_format_dollars():
    assert [format_dollars(x) for x in (None, 0, 0.0042, 0.31, 12.345)] == ["unknown", "$0.00", "$0.0042", "$0.31", "$12.35"]


# --- metering streams ------------------------------------------------------------------


def _resp(usage: Usage, model="claude-opus-5-5"):
    return Response(Message("assistant", [Text("ok")]), StopReason.END_TURN, usage, model)


class Flaky:
    """Reports input usage, then fails (or hangs), like a stream cut off part-way."""

    name = "anthropic"

    def __init__(self, then: Response | None = None, hang: bool = False):
        self.then, self.hang, self.calls = then, hang, 0

    async def stream(self, request):
        self.calls += 1
        if self.calls == 1:
            yield UsageUpdate(Usage(input_tokens=1000), "claude-opus-5-5")
            yield UsageUpdate(Usage(input_tokens=1000, output_tokens=200), "claude-opus-5-5")
            if self.hang:
                await asyncio.sleep(60)
            raise StreamIncomplete("anthropic", "cut off")
        async for event in events_from_response(self.then):
            yield event


async def drain(stream):
    return [e async for e in stream]


async def test_completed_calls_are_recorded_and_usage_events_dont_leak():
    meter = Meter(TABLE)
    inner = ScriptedProvider([_resp(Usage(1000, 100))])
    inner.name = "anthropic"
    events = await drain(MeteredProvider(inner, meter).stream(REQ))
    assert not any(isinstance(e, UsageUpdate) for e in events)
    line = meter.lines[("anthropic", "claude-opus-5-5")]
    assert (line.calls, line.incomplete, line.usage) == (1, 0, Usage(1000, 100))
    assert meter.cost.total == pytest.approx(1000 * 4 / 1e6 + 100 * 20 / 1e6)


async def test_a_failed_attempt_still_counts_and_retrying_it_isnt_a_reset():
    meter = Meter(TABLE)
    inner = Flaky(then=_resp(Usage(1000, 50)))

    async def no_sleep(_):
        pass

    provider = RetryingProvider(MeteredProvider(inner, meter), RetryPolicy(base_delay=0), sleep=no_sleep)
    events = await drain(provider.stream(REQ))
    assert isinstance(events[-1], MessageStop)
    assert not any(isinstance(e, StreamReset) for e in events)  # nothing visible had been shown
    line = meter.lines[("anthropic", "claude-opus-5-5")]
    assert (line.calls, line.incomplete) == (2, 1)
    assert line.usage == Usage(2000, 250)


async def test_cancelled_calls_still_count():
    meter = Meter(TABLE)

    async def consume():
        await drain(MeteredProvider(Flaky(hang=True), meter).stream(REQ))

    task = asyncio.create_task(consume())
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert meter.lines[("anthropic", "claude-opus-5-5")].usage == Usage(1000, 200)


async def test_anthropic_streams_report_usage_as_they_go():
    from test_streaming import ANTHROPIC_STREAM, provider_for
    from golem.providers import AnthropicProvider

    req = Request("claude-opus-5-5", [Message.user("hi")])
    events = await drain(provider_for(AnthropicProvider, ANTHROPIC_STREAM).stream(req))
    updates = [e.usage for e in events if isinstance(e, UsageUpdate)]
    assert updates == [
        Usage(input_tokens=100, output_tokens=1, cache_read_tokens=40),
        Usage(input_tokens=100, output_tokens=57, cache_read_tokens=40),
    ]


# --- showing it --------------------------------------------------------------------


async def test_footer_shows_turn_and_session_cost():
    from golem import Agent, ToolRegistry
    from golem.ui.render import TurnRenderer

    meter = Meter(TABLE)
    inner = ScriptedProvider([_resp(Usage(10_000, 1_000)), _resp(Usage(20_000, 1_000))])
    inner.name = "anthropic"
    agent = Agent(MeteredProvider(inner, meter), "claude-opus-5-5", ToolRegistry())
    out = Console(file=io.StringIO(), width=120)
    for prompt in ("one", "two"):
        with TurnRenderer(out, markdown=False, meter=meter) as r:
            async for e in agent.stream(prompt):
                r.handle(e)
    lines = [l for l in out.file.getvalue().splitlines() if "model call" in l]
    assert lines[0].endswith("$0.06")  # 10k in at $4/M + 1k out at $20/M
    assert lines[1].endswith("$0.10 (session $0.16)")


def test_cost_table_lists_models_and_incomplete_calls():
    meter = Meter(TABLE)
    meter.record("anthropic", "claude-opus-5-5", Usage(1000, 100, 5000, 0))
    meter.record("anthropic", "claude-opus-5-5", Usage(1000, 0), complete=False)
    meter.record("openai", "gpt-5", Usage(2000, 10))
    out = Console(file=io.StringIO(), width=160)
    out.print(cost_table(meter))
    text = out.file.getvalue()
    assert "anthropic/claude-opus-5-5" in text and "2 (1 incomplete)" in text
    assert "openai/gpt-5" in text and "total" in text
    assert "5,000" in text and "$0.0010" in text  # cache reads at $0.20/M

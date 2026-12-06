import io

import pytest
from rich.console import Console

from golem import (
    Agent,
    Message,
    Response,
    StopReason,
    Text,
    ToolCall,
    ToolRegistry,
    ToolResult,
    Usage,
)
from golem.budget import (
    BudgetError,
    BudgetEvent,
    BudgetGuard,
    Limits,
    Spent,
    limits_from,
    parse_amount,
)
from golem.conversation import Conversation
from golem.messages import Request
from golem.pricing import Meter, MeteredProvider, Price, PriceTable, Rates
from golem.providers import ScriptedProvider
from golem.providers.anthropic import TASK_BUDGET_BETA, betas, request_to_wire
from golem.ui.render import TurnRenderer
from golem.ui.repl import Repl

# $1 per token of input or output, so the sums are easy to do in your head.
PRICES = PriceTable({"scripted": {"m": Price(Rates(input=1e6, output=1e6, cache_read=1e6, cache_write=1e6))}})


def _resp(blocks, stop, usage=Usage(10, 5)):
    return Response(Message("assistant", blocks), stop, usage, "m")


def _loop(n):
    return [_resp([ToolCall(f"c{i}", "again", {})], StopReason.TOOL_USE) for i in range(n)]


def _tools():
    tools = ToolRegistry()

    seen = []

    @tools.tool
    def again() -> str:
        """Loop forever."""
        seen.append(1)
        return f"again ({len(seen)})"  # different each time, or the repeat guard stops it first

    return tools


def _agent(responses, run=Limits(), session=Limits(), prices=PRICES, **kw):
    meter = Meter(prices)
    scripted = ScriptedProvider(responses)
    guard = BudgetGuard(meter, run=run, session=session, **kw)
    return Agent(MeteredProvider(scripted, meter), "m", _tools(), budget=guard), scripted, guard


async def _drain(agent, conversation):
    return [e async for e in agent.stream(conversation)]


def _valid(messages):
    for i, m in enumerate(messages):
        if m.role == "assistant" and m.tool_calls:
            answered = {b.tool_call_id for b in messages[i + 1].content if isinstance(b, ToolResult)}
            assert {c.id for c in m.tool_calls} <= answered
    return True


# --- amounts -------------------------------------------------------------------


@pytest.mark.parametrize("text, expected", [
    ("$2", ("dollars", 2.0)), ("2.50$", ("dollars", 2.5)), ("3usd", ("dollars", 3.0)), ("$ 1", ("dollars", 1.0)),
    ("200k", ("tokens", 200_000.0)), ("1.5M", ("tokens", 1_500_000.0)), ("50,000", ("tokens", 50_000.0)),
    ("10k tokens", ("tokens", 10_000.0)),
])
def test_parse_amount(text, expected):
    assert parse_amount(text) == expected


@pytest.mark.parametrize("text", ["", "lots", "$", "2 quid", "-5"])
def test_parse_amount_refuses_nonsense(text):
    with pytest.raises(BudgetError):
        parse_amount(text)


def test_a_flag_overrides_only_its_own_unit():
    assert limits_from(5.0, 100_000, "$2") == Limits(tokens=100_000, dollars=2.0)
    assert limits_from(5.0, None, "50k") == Limits(tokens=50_000, dollars=5.0)
    assert not limits_from(None, None)
    assert Limits(tokens=1000, dollars=2).describe() == "$2.00 or 1k tokens"


# --- the guard -----------------------------------------------------------------


def _guard(usage, **kw):
    meter = Meter(PRICES)
    guard = BudgetGuard(meter, **kw)
    guard.start_run()
    meter.record("scripted", "m", usage)
    return guard


def test_counts_cache_reads_in_dollars_but_not_tokens():
    guard = _guard(Usage(input_tokens=10, output_tokens=5, cache_read_tokens=1000, cache_write_tokens=20))
    assert guard.spent() == Spent(35, 1035.0)


def test_warns_once_at_eighty_percent_then_stops_at_the_limit():
    meter = Meter(PRICES)
    guard = BudgetGuard(meter, run=Limits(tokens=100))
    guard.start_run()
    meter.record("scripted", "m", Usage(70, 0))
    assert guard.check() == []
    meter.record("scripted", "m", Usage(10, 0))
    [warn] = guard.check()
    assert warn.level == "warn" and "80 tokens of this prompt's budget of 100 tokens" in warn.message
    assert guard.check() == []  # once per run
    meter.record("scripted", "m", Usage(20, 0))
    [stop] = guard.check()
    assert stop.level == "stop" and "carry on" in stop.message


def test_dollar_limits_and_session_scope():
    guard = _guard(Usage(5, 0), session=Limits(dollars=5.0))
    [stop] = guard.check()
    assert stop.level == "stop" and "session budget of $5.00" in stop.message and "/budget session" in stop.message


def test_says_once_when_a_dollar_limit_cant_be_enforced():
    meter = Meter(PriceTable())
    guard = BudgetGuard(meter, run=Limits(dollars=1.0))
    guard.start_run()
    meter.record("scripted", "m", Usage(10, 0))
    [event] = guard.check()
    assert event.level == "unenforceable" and "no price" in event.message
    assert guard.check() == []


def test_run_budget_resets_per_prompt_but_session_budget_does_not():
    meter = Meter(PRICES)
    guard = BudgetGuard(meter, run=Limits(tokens=100), session=Limits(tokens=120))
    guard.start_run()
    meter.record("scripted", "m", Usage(100, 0))
    assert guard.check()[0].level == "stop"
    guard.start_run()
    assert guard.check() == [BudgetEvent("warn", "100 tokens of the session budget of 120 tokens spent.")]
    meter.record("scripted", "m", Usage(20, 0))
    assert "session budget" in guard.check()[0].message


# --- in the agent loop ---------------------------------------------------------


async def test_a_runaway_task_stops_at_its_budget_with_a_valid_history():
    # Each call costs 15 tokens (10 in, 5 out): 90 tokens after six calls.
    agent, scripted, _ = _agent(_loop(20), run=Limits(tokens=90))
    conversation = Conversation([Message.user("go")])
    events = await _drain(agent, conversation)

    result = events[-1].result
    assert result.stop_reason == "budget"
    assert result.turns == 6 and len(scripted.requests) == 6
    stops = [e for e in events if isinstance(e, BudgetEvent) and e.level == "stop"]
    assert len(stops) == 1
    # Stopped between calls: the last message holds the last call's results.
    assert conversation.messages[-1].role == "user" and _valid(conversation.messages)


async def test_the_model_is_told_once_by_a_note_appended_to_the_message_it_is_sent():
    agent, scripted, _ = _agent([*_loop(6), _resp([Text("done")], StopReason.END_TURN)], run=Limits(tokens=100))
    conversation = Conversation([Message.user("go")])
    await _drain(agent, conversation)

    noted = [i for i, r in enumerate(scripted.requests)
             if any(isinstance(b, Text) and b.text.startswith("[golem:") for b in r.messages[-1].content)]
    assert noted == [6]  # 90 of 100 tokens spent after six calls
    last = scripted.requests[6].messages[-1].content
    assert isinstance(last[0], ToolResult) and "Finish the step" in last[-1].text
    # Appended, not edited: everything sent before is unchanged in later requests.
    before = scripted.requests[5].messages
    assert scripted.requests[6].messages[:len(before)] == before


async def test_another_prompt_continues_with_a_fresh_run_budget():
    agent, scripted, _ = _agent([*_loop(2), _resp([Text("finished")], StopReason.END_TURN)], run=Limits(tokens=30))
    conversation = Conversation([Message.user("go")])
    assert (await _drain(agent, conversation))[-1].result.stop_reason == "budget"
    conversation.add_user_text("carry on")
    result = (await _drain(agent, conversation))[-1].result
    assert result.text == "finished"
    assert [m.role for m in scripted.requests[-1].messages] == ["user", "assistant", "user", "assistant", "user"]


async def test_an_exhausted_session_budget_stops_before_any_call():
    agent, scripted, guard = _agent(_loop(1), session=Limits(tokens=10))
    guard.meter.record("scripted", "m", Usage(10, 0))
    events = await _drain(agent, Conversation([Message.user("go")]))
    assert events[-1].result.stop_reason == "budget" and events[-1].result.turns == 0
    assert scripted.requests == []


async def test_the_budget_is_checked_before_paying_for_a_summary():
    class Context:
        summaries = 0

        async def at_turn_start(self, *args):
            self.summaries += 1
            return []

        def before_call(self, *args):
            return []

        def server_clearing(self, model):
            return None

        def observe(self, *args):
            return []

    agent, _, guard = _agent(_loop(1), session=Limits(tokens=10))
    agent.context = context = Context()
    guard.meter.record("scripted", "m", Usage(10, 0))
    await _drain(agent, Conversation([Message.user("go")]))
    assert context.summaries == 0


# --- task budgets (Anthropic beta) ----------------------------------------------


def test_task_budget_goes_on_the_wire_with_its_beta():
    guard = BudgetGuard(Meter(PRICES), run=Limits(tokens=5000), task_budget=True)
    assert guard.task_budget_tokens() == 20_000  # the API's minimum
    assert BudgetGuard(Meter(PRICES), run=Limits(tokens=5000)).task_budget_tokens() is None
    assert BudgetGuard(Meter(PRICES), run=Limits(dollars=1), task_budget=True).task_budget_tokens() is None

    req = Request(model="m", messages=[Message.user("hi")], task_budget=50_000)
    assert request_to_wire(req)["output_config"] == {"task_budget": {"type": "tokens", "total": 50_000}}
    assert TASK_BUDGET_BETA in betas(req)


async def test_the_agent_sends_the_task_budget():
    agent, scripted, _ = _agent([_resp([Text("ok")], StopReason.END_TURN)], run=Limits(tokens=30_000), task_budget=True)
    await _drain(agent, Conversation([Message.user("go")]))
    assert scripted.requests[0].task_budget == 30_000


# --- the UI ----------------------------------------------------------------------


def _console():
    return Console(file=io.StringIO(), width=200, color_system=None)


def test_renderer_shows_budget_events():
    out = _console()
    renderer = TurnRenderer(out)
    renderer.handle(BudgetEvent("warn", "80 tokens of this prompt's budget of 100 tokens spent."))
    renderer.handle(BudgetEvent("stop", "Stopped: this prompt's budget of 100 tokens is spent (100 tokens)."))
    text = out.file.getvalue()
    assert "[budget: 80 tokens of this prompt's budget of 100 tokens spent. The model has been told to wrap up.]" in text
    assert "[budget: Stopped:" in text


async def test_budget_command_shows_and_sets_limits():
    agent, _, guard = _agent([])
    out = _console()
    repl = Repl(agent, out, None)
    repl._budget_command("run $2")
    repl._budget_command("run 50k")
    repl._budget_command("session nonsense")
    assert guard.run == Limits(tokens=50_000, dollars=2.0)
    assert "Per prompt: $2.00 or 50k tokens" in out.file.getvalue()
    assert "Can't read 'nonsense'" in out.file.getvalue()
    repl._budget_command("run off")
    assert guard.run == Limits()

"""The agent loop: ask the model, run its tools, repeat until it stops asking.

`Agent.stream()` yields provider events (text as it arrives, tool calls forming)
interleaved with the agent's own (tools starting and finishing, the run ending).
A UI is just a consumer of that stream; `Agent.run()` is a consumer that ignores
everything but the end.
"""

from __future__ import annotations

import asyncio
import contextvars
import json
from contextlib import aclosing
from dataclasses import dataclass, field, replace
from typing import AsyncIterator

from golem.budget import BudgetEvent, BudgetGuard, note_for_model
from golem.conversation import CANCELLED_TOOL, Conversation
from golem.messages import (
    Effort,
    Message,
    MessageStop,
    Refusal,
    Request,
    Response,
    StopReason,
    StreamEvent,
    Text,
    ToolCall,
    ToolResult,
    Usage,
    current_effort,
)
from golem.permissions import (
    NO_ONE_TO_ASK,
    Approval,
    ApproverFn,
    Decision,
    PermissionPolicy,
    declined_message,
)
from golem.providers.base import Provider, StreamIncomplete
from golem.tools import PROGRESS, ToolRegistry
from golem.window import ContextEvent, ContextManager


@dataclass
class RunResult:
    messages: list[Message]
    usage: Usage
    turns: int
    # A StopReason, or ours: "max_turns", "budget", "repeating" when golem stopped it
    stop_reason: StopReason | str
    refusal: Refusal | None = None  # why, when stop_reason is REFUSAL

    @property
    def text(self) -> str:
        return self.messages[-1].text if self.messages else ""


@dataclass(frozen=True)
class ToolStarted:
    call: ToolCall


@dataclass(frozen=True)
class ToolFinished:
    call: ToolCall
    result: ToolResult


@dataclass(frozen=True)
class ToolProgress:
    """How a running tool is getting on (report_progress): for showing, not for the model."""

    call: ToolCall
    text: str


@dataclass(frozen=True)
class ToolDenied:
    """A tool call was refused (by a rule, or by the user) and will not run."""

    call: ToolCall
    reason: str


@dataclass(frozen=True)
class RunDone:
    result: RunResult


@dataclass(frozen=True)
class LoopNotice:
    """Something about how the run is going that the user should know about."""

    kind: str  # fallback | refusal | truncated | repeating | paused | context_window | unknown_stop | tools
    message: str


AgentEvent = StreamEvent | ToolStarted | ToolProgress | ToolFinished | ToolDenied | RunDone | ContextEvent | BudgetEvent | LoopNotice

_CUT_OFF = {
    StopReason.MAX_TOKENS: "the reply hit the output limit (max_tokens)",
    StopReason.CONTEXT_WINDOW: "the conversation filled the context window",
}

REPEAT_NOTE = (
    "[golem: You've made the same tool call{s} with the same arguments {n} times in a row, and got the same "
    "result each time. Doing it again won't change that. Try a different approach, or stop and tell the user "
    "what's blocking you. If you repeat it once more, the run will be stopped.]"
)


@dataclass
class Repeats:
    """Counts rounds of tool calls that are identical to the one before: same calls, same results.

    The results matter: polling something until it changes is fine, and so is
    re-reading a file that's been edited. Getting the same failure back for the
    same call is a loop. At `limit` the model is told; one more and it's stopped.
    """

    limit: int
    count: int = 0
    _last: object = None
    _calls: int = 0

    def see(self, calls: list[ToolCall], results: list[ToolResult | None]) -> str | None:
        signature = tuple(
            (c.name, json.dumps(c.input, sort_keys=True, default=str), r.content if r else None, r.is_error if r else None)
            for c, r in zip(calls, results)
        )
        self.count = self.count + 1 if signature == self._last else 1
        self._last, self._calls = signature, len(calls)
        if self.limit <= 0:
            return None
        if self.count == self.limit:
            return "nudge"
        if self.count > self.limit:
            return "stop"
        return None

    def note(self) -> str:
        return REPEAT_NOTE.format(s="s" if self._calls > 1 else "", n=self.count)


def describe_refusal(response: Response, partial: bool = False) -> str:
    r = response.refusal or Refusal()
    text = f"{response.model or 'The model'} declined"
    text += f" (category: {r.category})." if r.category else "."
    if r.explanation:
        text += f" {r.explanation}"
    if partial:
        text += " What it had written so far has been discarded."
    if r.recommended_model:
        text += f" It suggests trying {r.recommended_model} (/model {r.recommended_model})."
    return text


@dataclass
class Agent:
    provider: Provider
    model: str
    tools: ToolRegistry = field(default_factory=ToolRegistry)
    system: str | None = None
    max_turns: int = 25
    max_tokens: int = 64000
    permissions: PermissionPolicy = field(default_factory=PermissionPolicy)
    # Called for tool calls that need the user's say-so. None means nobody is
    # there to ask (piped, scripted), so those calls are refused.
    approver: ApproverFn | None = None
    # Keeps the conversation inside the context window. None: nothing does.
    context: ContextManager | None = None
    # Stops runs that spend too much. None: no limits.
    budget: BudgetGuard | None = None
    # Identical rounds of tool calls (same calls, same results) before the model
    # is told it's going round in circles; one more and the run stops. 0: off.
    max_repeats: int = 3
    # Server-side tool loops paused in a row before giving up.
    max_pauses: int = 5
    # How hard the model thinks and works: one of EFFORT_LEVELS, or None for the
    # model's default. A change applies from the next prompt.
    effort: str | None = None
    # Ask for readable reasoning, where the provider gives it.
    show_thinking: bool = False

    async def run(self, prompt: str | list[Message] | Conversation) -> RunResult:
        async for event in self.stream(prompt):
            if isinstance(event, RunDone):
                return event.result
        raise AssertionError("Agent.stream ended without RunDone")

    async def stream(
        self, prompt: str | list[Message] | Conversation, *, continuing: bool = False
    ) -> AsyncIterator[AgentEvent]:
        """Run until the model stops asking for tools.

        Given a Conversation, it is updated in place as the run goes, so if the
        run is cancelled the caller still has everything that completed.
        `continuing` carries on a run that stopped at max_turns: same run budget.
        """
        if isinstance(prompt, Conversation):
            conversation = prompt
        elif isinstance(prompt, str):
            conversation = Conversation([Message.user(prompt)])
        else:
            conversation = Conversation(list(prompt))
        messages = conversation.messages
        usage = Usage()
        if self.budget and not continuing:
            self.budget.start_run()
        repeats = Repeats(self.max_repeats)
        pauses = 0
        if not continuing:
            for problem in await self.tools.prepare():  # e.g. start MCP servers, the first time
                yield LoopNotice("tools", problem)

        def done(turns: int, stop: StopReason | str, refusal: Refusal | None = None) -> RunDone:
            return RunDone(RunResult(messages, usage, turns, stop, refusal))

        for turn in range(1, self.max_turns + 1):
            if self.budget:
                events = self.budget.check()
                for event in events:
                    yield event
                if any(e.level == "stop" for e in events):
                    # Between calls, so every tool call already has its result: the
                    # history is valid, and the next prompt carries on from it.
                    yield done(turn - 1, "budget")
                    return
                self._tell_the_model(conversation, [e for e in events if e.level == "warn"])
            if self.context and turn == 1 and not continuing:
                # A summary costs money too, so only once the budget says we may.
                for event in await self.context.at_turn_start(
                    conversation, self.provider, self.model, self.system, self.tools.specs
                ):
                    yield event
            if turn == 1 and not continuing:
                self._set_effort(conversation)
            if self.context:
                for event in self.context.before_call(conversation, self.model, self.system, self.tools.specs):
                    yield event
            request = Request(
                model=self.model,
                messages=list(messages),  # snapshot: we keep appending to ours
                system=self.system,
                tools=self.tools.specs,
                max_tokens=self.max_tokens,
                server_clearing=self.context.server_clearing(self.model) if self.context else None,
                task_budget=self.budget.task_budget_tokens() if self.budget else None,
                show_thinking=self.show_thinking,
            )
            response = None
            # aclosing: if our consumer abandons us mid-stream, close the provider's
            # stream (and its HTTP connection) now, not whenever the GC gets round to it.
            async with aclosing(self.provider.stream(request)) as events:
                async for event in events:
                    yield event
                    if isinstance(event, MessageStop):
                        response = event.response
            if response is None:
                raise StreamIncomplete(self.provider.name, "stream ended without MessageStop")

            usage += response.usage
            for fallback in response.fallbacks:
                yield LoopNotice("fallback", f"{fallback.from_model} declined; {fallback.to_model} answered instead.")
            stop = response.stop_reason

            if stop is StopReason.REFUSAL:
                # Not added to the history. A reply declined part-way is unfinished
                # and shouldn't be built on; removing the last message is safe even
                # where thinking is tied to the history (nothing after it changes).
                yield LoopNotice("refusal", describe_refusal(response, partial=bool(response.message.content)))
                yield done(turn, stop, response.refusal)
                return

            conversation.append(response.message)
            if self.context:
                for event in self.context.observe(messages, response):
                    yield event

            if stop is StopReason.PAUSE_TURN:
                # A server-side tool loop paused. Sending the reply back as it is
                # resumes it: no tool results, no "continue" from us.
                pauses += 1
                if pauses > self.max_pauses:
                    yield LoopNotice("paused", f"The model paused {pauses} times in a row; stopping.")
                    yield done(turn, stop)
                    return
                continue
            pauses = 0

            calls = response.message.tool_calls
            # Check the stop reason before running anything: a call cut off by
            # max_tokens may have truncated arguments.
            if stop is not StopReason.TOOL_USE or not calls:
                if calls:
                    # Unanswered calls make the history invalid, so answer them.
                    why = _CUT_OFF.get(stop, f"the reply ended with stop reason {response.raw_stop_reason!r}")
                    conversation.append(Message("user", [
                        ToolResult(c.id, f"Not run: {why} before this call was complete, so its arguments may "
                                         "be incomplete. If you still need it, make it again, smaller if you can "
                                         "(e.g. write a large file in parts).", is_error=True)
                        for c in calls
                    ]))
                    if stop is StopReason.MAX_TOKENS:
                        yield LoopNotice("truncated", f"The reply hit max_tokens ({self.max_tokens:,}) part-way "
                                         "through a tool call. It wasn't run, and the model has been told.")
                        continue  # it can try again
                if stop is StopReason.CONTEXT_WINDOW:
                    yield LoopNotice("context_window", "The conversation filled the model's context window "
                                     "part-way through a reply. /context shows what's using it; /clear starts afresh.")
                elif stop is StopReason.OTHER:
                    yield LoopNotice("unknown_stop", "The model stopped for a reason golem doesn't know: "
                                     f"{response.raw_stop_reason or 'none given'!r}.")
                yield done(turn, stop)
                return

            results: dict[str, ToolResult] = {}
            try:
                # Settle every permission question before running anything, so
                # nobody is asked to approve one call while another is already
                # changing things.
                allowed = []
                for call in calls:
                    refusal = await self._authorise(call)
                    if refusal is None:
                        allowed.append(call)
                    else:
                        results[call.id] = ToolResult(call.id, refusal, is_error=True)
                        yield ToolDenied(call, refusal)
                async with aclosing(self._run_tools(allowed)) as tool_events:
                    async for event in tool_events:
                        if isinstance(event, ToolFinished):
                            results[event.call.id] = event.result
                        yield event
            finally:
                # Every result goes back in a single user message, in call order.
                # In `finally` so a cancelled turn still records what completed:
                # if a tool wrote a file before the cancel, the model should know.
                conversation.append(
                    Message(
                        "user",
                        [results.get(c.id) or ToolResult(c.id, CANCELLED_TOOL, is_error=True) for c in calls],
                    )
                )

            match repeats.see(calls, [results.get(c.id) for c in calls]):
                case "nudge":
                    last = messages[-1]  # not sent yet, so adding to it changes nothing the model has seen
                    conversation.replace_last(Message("user", [*last.content, Text(repeats.note())]))
                    yield LoopNotice("repeating", f"The same tool call{'s' if len(calls) > 1 else ''} "
                                     f"and result {repeats.count} times in a row. The model has been told to "
                                     "try something else.")
                case "stop":
                    yield LoopNotice("repeating", f"The same tool call{'s' if len(calls) > 1 else ''} and "
                                     f"result {repeats.count} times in a row, after being told. Stopped.")
                    yield done(turn, "repeating")
                    return

        yield done(self.max_turns, "max_turns")

    def _set_effort(self, conversation: Conversation) -> None:
        """Mark a change of effort at the start of the prompt about to be sent.

        Recorded in the history, not on the request, so the prompt cache survives
        it where the provider allows (see golem.messages.Effort), and a resumed
        session carries on at the level it was left at.
        """
        last = conversation.messages[-1] if conversation.messages else None
        if not self.effort or last is None or last.role != "user":
            return
        if current_effort(conversation.messages) != self.effort:
            conversation.replace_last(Message("user", [Effort(self.effort), *last.content]))

    @staticmethod
    def _tell_the_model(conversation: Conversation, warnings: list[BudgetEvent]) -> None:
        """Add a note to the message about to be sent: appended, so nothing already sent changes."""
        last = conversation.messages[-1] if conversation.messages else None
        if warnings and last is not None and last.role == "user":
            notes = [Text(note_for_model(w)) for w in warnings]
            conversation.replace_last(Message("user", [*last.content, *notes]))

    async def _authorise(self, call: ToolCall) -> str | None:
        """None if the call may run, otherwise the message to give the model."""
        tool = self.tools.get(call.name)
        if tool is None or tool.validate(call.input):
            return None  # let execute() report the problem; don't ask about a malformed call
        verdict = self.permissions.check(tool, call.input)
        if verdict.decision is Decision.ALLOW:
            return None
        if verdict.decision is Decision.DENY:
            return f"Permission denied: {verdict.reason}."
        if tool.preview:
            try:
                verdict = replace(verdict, preview=tool.preview(call.input))
            except Exception as e:  # noqa: BLE001
                # It would fail, so don't trouble the user: refuse with the error the
                # model would have got. Never run it instead: if the preview itself
                # is what's broken, that would skip asking for a call that changes things.
                return f"{type(e).__name__}: {e}"
        if self.approver is None:
            return NO_ONE_TO_ASK
        answer = await self.approver(call, tool, verdict)
        if answer.approval is Approval.DENY:
            return declined_message(answer.reason)
        self.permissions.remember(tool, verdict, answer.approval)
        return None

    async def _run_tools(self, calls: list[ToolCall]) -> AsyncIterator[ToolStarted | ToolProgress | ToolFinished]:
        """Run calls in parallel, reporting each as it finishes rather than all at the end."""
        progress: asyncio.Queue[ToolProgress] = asyncio.Queue()
        pending: dict[asyncio.Task, ToolCall] = {}
        for call in calls:
            # Each call gets its own progress sink, so report_progress() knows which call it is.
            context = contextvars.copy_context()
            context.run(PROGRESS.set, lambda text, call=call: progress.put_nowait(ToolProgress(call, text)))
            pending[asyncio.create_task(self.tools.execute(call), context=context)] = call
        news: asyncio.Task | None = None
        try:
            for call in calls:
                yield ToolStarted(call)
            while pending:
                news = news or asyncio.ensure_future(progress.get())
                done, _ = await asyncio.wait([*pending, news], return_when=asyncio.FIRST_COMPLETED)
                if news in done:
                    yield news.result()
                    news = None
                while not progress.empty():  # anything said before finishing comes before ToolFinished
                    yield progress.get_nowait()
                for task in done:
                    if task in pending:
                        yield ToolFinished(pending.pop(task), task.result())
        finally:
            if news is not None:
                news.cancel()
            # If our consumer walks away (Ctrl-C, an exception), don't leave tools
            # running, and wait while they clean up (e.g. killing a process tree)
            # so the turn isn't over until they really have stopped.
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)

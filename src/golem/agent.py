"""The agent loop: ask the model, run its tools, repeat until it stops asking.

`Agent.stream()` yields provider events (text as it arrives, tool calls forming)
interleaved with the agent's own (tools starting and finishing, the run ending).
A UI is just a consumer of that stream; `Agent.run()` is a consumer that ignores
everything but the end.
"""

from __future__ import annotations

import asyncio
from contextlib import aclosing
from dataclasses import dataclass, field, replace
from typing import AsyncIterator

from golem.budget import BudgetEvent, BudgetGuard, note_for_model
from golem.conversation import CANCELLED_TOOL, Conversation
from golem.messages import (
    Message,
    MessageStop,
    Text,
    Request,
    StopReason,
    StreamEvent,
    ToolCall,
    ToolResult,
    Usage,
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
from golem.tools import ToolRegistry
from golem.window import ContextEvent, ContextManager


@dataclass
class RunResult:
    messages: list[Message]
    usage: Usage
    turns: int
    stop_reason: StopReason | str  # "max_turns" or "budget" when we cut it off ourselves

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
class ToolDenied:
    """A tool call was refused (by a rule, or by the user) and will not run."""

    call: ToolCall
    reason: str


@dataclass(frozen=True)
class RunDone:
    result: RunResult


AgentEvent = StreamEvent | ToolStarted | ToolFinished | ToolDenied | RunDone | ContextEvent | BudgetEvent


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

    async def run(self, prompt: str | list[Message] | Conversation) -> RunResult:
        async for event in self.stream(prompt):
            if isinstance(event, RunDone):
                return event.result
        raise AssertionError("Agent.stream ended without RunDone")

    async def stream(self, prompt: str | list[Message] | Conversation) -> AsyncIterator[AgentEvent]:
        """Run until the model stops asking for tools.

        Given a Conversation, it is updated in place as the run goes, so if the
        run is cancelled the caller still has everything that completed.
        """
        if isinstance(prompt, Conversation):
            conversation = prompt
        elif isinstance(prompt, str):
            conversation = Conversation([Message.user(prompt)])
        else:
            conversation = Conversation(list(prompt))
        messages = conversation.messages
        usage = Usage()
        if self.budget:
            self.budget.start_run()

        for turn in range(1, self.max_turns + 1):
            if self.budget:
                events = self.budget.check()
                for event in events:
                    yield event
                if any(e.level == "stop" for e in events):
                    # Between calls, so every tool call already has its result: the
                    # history is valid, and the next prompt carries on from it.
                    yield RunDone(RunResult(messages, usage, turn - 1, "budget"))
                    return
                self._tell_the_model(conversation, [e for e in events if e.level == "warn"])
            if self.context and turn == 1:
                # A summary costs money too, so only once the budget says we may.
                for event in await self.context.at_turn_start(
                    conversation, self.provider, self.model, self.system, self.tools.specs
                ):
                    yield event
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
            conversation.append(response.message)
            if self.context:
                for event in self.context.observe(messages, response):
                    yield event

            calls = response.message.tool_calls
            # Check the stop reason before running anything: a call cut off by
            # max_tokens may have truncated arguments.
            if response.stop_reason is not StopReason.TOOL_USE or not calls:
                yield RunDone(RunResult(messages, usage, turn, response.stop_reason))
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

        yield RunDone(RunResult(messages, usage, self.max_turns, "max_turns"))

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

    async def _run_tools(self, calls: list[ToolCall]) -> AsyncIterator[ToolStarted | ToolFinished]:
        """Run calls in parallel, reporting each as it finishes rather than all at the end."""
        pending = {asyncio.create_task(self.tools.execute(c)): c for c in calls}
        try:
            for call in calls:
                yield ToolStarted(call)
            while pending:
                done, _ = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    yield ToolFinished(pending.pop(task), task.result())
        finally:
            # If our consumer walks away (Ctrl-C, an exception), don't leave tools
            # running, and wait while they clean up (e.g. killing a process tree)
            # so the turn isn't over until they really have stopped.
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)

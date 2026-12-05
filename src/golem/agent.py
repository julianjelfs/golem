"""The agent loop: ask the model, run its tools, repeat until it stops asking."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from golem.messages import Message, Request, Response, StopReason, Usage
from golem.providers.base import Provider
from golem.tools import ToolRegistry


@dataclass
class RunResult:
    messages: list[Message]
    usage: Usage
    turns: int
    stop_reason: StopReason | str  # "max_turns" when we cut it off ourselves

    @property
    def text(self) -> str:
        return self.messages[-1].text if self.messages else ""


@dataclass
class Agent:
    provider: Provider
    model: str
    tools: ToolRegistry = field(default_factory=ToolRegistry)
    system: str | None = None
    max_turns: int = 25
    max_tokens: int = 16000
    on_response: Callable[[Response], None] | None = None

    async def run(self, prompt: str | list[Message]) -> RunResult:
        messages = [Message.user(prompt)] if isinstance(prompt, str) else list(prompt)
        usage = Usage()

        for turn in range(1, self.max_turns + 1):
            response = await self.provider.complete(
                Request(
                    model=self.model,
                    messages=list(messages),  # snapshot: we keep appending to ours
                    system=self.system,
                    tools=self.tools.specs,
                    max_tokens=self.max_tokens,
                )
            )
            usage += response.usage
            messages.append(response.message)
            if self.on_response:
                self.on_response(response)

            calls = response.message.tool_calls
            # Check the stop reason before running anything: a call cut off by
            # max_tokens may have truncated arguments.
            if response.stop_reason is not StopReason.TOOL_USE or not calls:
                return RunResult(messages, usage, turn, response.stop_reason)

            # Every result goes back in a single user message.
            results = await self.tools.execute_all(calls)
            messages.append(Message("user", list(results)))

        return RunResult(messages, usage, self.max_turns, "max_turns")

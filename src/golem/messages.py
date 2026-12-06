"""Provider-neutral message model.

Everything else in golem speaks these types. Each provider adapter translates
to and from its own wire format at the edge, and nowhere else.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal

Role = Literal["user", "assistant"]


@dataclass(frozen=True)
class Text:
    text: str


@dataclass(frozen=True)
class ToolCall:
    """The model asking us to run a tool."""

    id: str
    name: str
    input: dict[str, Any]


@dataclass(frozen=True)
class ToolResult:
    """Our answer to a ToolCall. Errors go back to the model, not up the stack."""

    tool_call_id: str
    content: str
    is_error: bool = False
    # For the user, not the model (e.g. a diff). Never sent to a provider.
    display: str | None = field(default=None, compare=False)


@dataclass(frozen=True)
class Opaque:
    """A provider-specific block we don't interpret but must preserve.

    Anthropic's thinking blocks are the main example: they have to be sent back
    unchanged on the next request, but they mean nothing to any other provider.
    The adapter that produced it passes it back verbatim; other adapters drop it.
    """

    provider: str
    data: dict[str, Any]


EFFORT_LEVELS = ("low", "medium", "high", "xhigh", "max")


@dataclass(frozen=True)
class Effort:
    """From here on, think and work at this level (one of EFFORT_LEVELS).

    Kept in the history rather than on the request, at the start of the user
    message it applies from, because changing a request-level setting part-way
    through a conversation restarts the prompt cache. Anthropic models that
    support it receive it as a per-message effort change; for other models and
    providers the adapter sends the latest one as the request's setting.
    """

    level: str


Block = Text | ToolCall | ToolResult | Opaque | Effort


@dataclass
class Message:
    role: Role
    content: list[Block]

    @classmethod
    def user(cls, text: str) -> Message:
        return cls("user", [Text(text)])

    @classmethod
    def assistant(cls, text: str) -> Message:
        return cls("assistant", [Text(text)])

    @property
    def text(self) -> str:
        return "".join(b.text for b in self.content if isinstance(b, Text))

    @property
    def tool_calls(self) -> list[ToolCall]:
        return [b for b in self.content if isinstance(b, ToolCall)]


class StopReason(str, Enum):
    END_TURN = "end_turn"
    TOOL_USE = "tool_use"
    MAX_TOKENS = "max_tokens"
    REFUSAL = "refusal"  # declined: by the model itself or a safety classifier
    PAUSE_TURN = "pause_turn"  # a server-side tool loop paused; send the reply back to resume it
    CONTEXT_WINDOW = "model_context_window_exceeded"  # out of room in the window, not max_tokens
    COMPACTION = "compaction"  # a compaction request returned its summary instead of a reply
    OTHER = "other"  # a value golem doesn't know; Response.raw_stop_reason has it


@dataclass
class Usage:
    """Token counts, normalised to one meaning across providers.

    input_tokens excludes cached tokens. Anthropic reports it that way already;
    OpenAI includes cached tokens in prompt_tokens, so its adapter subtracts them.
    Get this wrong and the cost tracker will be wrong too.
    """

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
            self.cache_read_tokens + other.cache_read_tokens,
            self.cache_write_tokens + other.cache_write_tokens,
        )


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_schema: dict[str, Any]


@dataclass(frozen=True)
class ServerClearing:
    """Ask the provider to clear old tool results itself, before the model reads the prompt.

    The history we send is unchanged, which matters on models that tie thinking
    to the exact history it was produced from. Anthropic only, for now.
    """

    trigger: int  # prompt size, in tokens, at which clearing starts
    keep: int  # most recent tool calls whose results are kept
    clear_at_least: int  # tokens; less than this isn't worth a cache reset, so nothing is cleared


@dataclass
class Request:
    model: str
    messages: list[Message]
    system: str | None = None
    tools: list[ToolSpec] = field(default_factory=list)
    max_tokens: int = 16000
    server_clearing: ServerClearing | None = None
    # Ask for a summary of `messages` in place of a reply (Anthropic's on-demand
    # compaction), using these instructions. The reply is one Opaque block that
    # must go first in every later request, in place of what it summarises.
    compact: str | None = None
    # Tell the model it has this many tokens for the run, so it paces itself
    # (Anthropic's task budgets). Advisory: golem's own budget still enforces.
    task_budget: int | None = None
    # Ask for readable reasoning (Anthropic: thinking display "summarized"). Off,
    # the model still thinks, and is billed the same; you just don't see it.
    show_thinking: bool = False


def current_effort(messages: list[Message]) -> str | None:
    """The effort in force at the end of `messages`: the latest Effort block, or None for the default."""
    for m in reversed(messages):
        for b in reversed(m.content):
            if isinstance(b, Effort):
                return b.level
    return None


@dataclass(frozen=True)
class Refusal:
    """Why a reply was declined, as far as the provider says. Any field may be missing."""

    category: str | None = None  # Anthropic's classifier category: cyber, bio, ...; None if not given
    explanation: str | None = None
    recommended_model: str | None = None  # a model that might answer instead


@dataclass(frozen=True)
class Fallback:
    """A model declined and the provider ran another in its place, inside the same call."""

    from_model: str
    to_model: str


@dataclass
class Response:
    message: Message
    stop_reason: StopReason
    usage: Usage
    model: str
    raw: dict[str, Any] = field(default_factory=dict, repr=False)
    raw_stop_reason: str = ""  # the provider's own value, for the ones we don't map
    refusal: Refusal | None = None  # with stop_reason REFUSAL
    fallbacks: list[Fallback] = field(default_factory=list)


# --- Streaming events -------------------------------------------------------
#
# Providers stream these. `index` identifies a block within the message being
# built; it is stable for the life of the block but not necessarily contiguous.


@dataclass(frozen=True)
class ThinkingDelta:
    """Readable reasoning, when the provider gives any (Anthropic's summarised thinking)."""

    index: int
    text: str


@dataclass(frozen=True)
class TextDelta:
    index: int
    text: str


@dataclass(frozen=True)
class ToolCallStart:
    index: int
    id: str
    name: str


@dataclass(frozen=True)
class ToolCallDelta:
    """A fragment of the tool's JSON arguments. Not parseable until BlockStop."""

    index: int
    partial_json: str


@dataclass(frozen=True)
class BlockStop:
    """A block is complete. `block` is its final, parsed form."""

    index: int
    block: Block


@dataclass(frozen=True)
class MessageStop:
    """The stream is complete. Always the last event of a successful stream."""

    response: Response


@dataclass(frozen=True)
class Retrying:
    """A request failed and will be retried after `delay` seconds."""

    attempt: int  # the attempt that failed, from 1
    delay: float
    error: Exception


@dataclass(frozen=True)
class StreamReset:
    """The stream failed after emitting events and is being retried from scratch.

    Discard anything shown since the last MessageStop: it will be sent again.
    """

    error: Exception
    quiet: bool = False  # something else explains it (a ModelSwitch follows)


@dataclass(frozen=True)
class Capacity:
    limit: int
    remaining: int


@dataclass(frozen=True)
class RateLimitInfo:
    """What the provider's response headers said about its rate limits.

    Keys: requests, input_tokens, output_tokens, tokens (input and output
    together). Each is per minute, and covers everyone using the same key, not
    just this process. The rate limiting layer consumes these.
    """

    limits: dict[str, Capacity]


@dataclass(frozen=True)
class ModelSwitch:
    """Calls for a role go to another model now: a fallback, or back to the primary."""

    role: str
    from_model: str  # provider:model
    to_model: str
    reason: str


@dataclass(frozen=True)
class Waiting:
    """Holding a request back to stay inside a rate limit."""

    seconds: float
    reason: str


@dataclass(frozen=True)
class UsageUpdate:
    """Usage so far in a stream that hasn't finished: what's been billed if it never does.

    Anthropic reports input usage at the start of a stream and output as it
    goes, so a stream that fails or is cancelled part-way still cost something.
    The metering layer consumes these; they don't reach the agent.
    """

    usage: Usage
    model: str


StreamEvent = (
    TextDelta | ThinkingDelta | ToolCallStart | ToolCallDelta | BlockStop | MessageStop | Retrying | StreamReset
    | UsageUpdate | RateLimitInfo | Waiting | ModelSwitch
)

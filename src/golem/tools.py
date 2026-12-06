"""Tool registry: plain Python functions in, JSON Schema out, errors back to the model."""

from __future__ import annotations

import asyncio
import contextvars
import inspect
import types
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Union, get_args, get_origin, get_type_hints

from golem.messages import ToolCall, ToolResult, ToolSpec

_JSON_TYPES: dict[type, str] = {str: "string", int: "integer", float: "number", bool: "boolean"}


# Set by the agent for each tool call it runs: where report_progress() sends its text.
PROGRESS: contextvars.ContextVar[Callable[[str], None] | None] = contextvars.ContextVar("golem_progress", default=None)


def report_progress(text: str) -> None:
    """From inside a tool: say how it's getting on (shown while it runs). Does nothing outside a run."""
    if (sink := PROGRESS.get()) is not None:
        sink(text)


def _schema_for(annotation: Any) -> dict[str, Any]:
    origin = get_origin(annotation)
    if origin in (Union, types.UnionType):
        # Optional[X] -> X; the parameter's default already makes it optional.
        args = [a for a in get_args(annotation) if a is not type(None)]
        if len(args) == 1:
            return _schema_for(args[0])
    if origin is list:
        (item,) = get_args(annotation) or (str,)
        return {"type": "array", "items": _schema_for(item)}
    if annotation in _JSON_TYPES:
        return {"type": _JSON_TYPES[annotation]}
    raise TypeError(f"Unsupported tool parameter type: {annotation!r}")


def _check_type(value: Any, schema: dict[str, Any]) -> bool:
    match schema["type"]:
        case "string":
            return isinstance(value, str)
        case "integer":
            return isinstance(value, int) and not isinstance(value, bool)
        case "number":
            return isinstance(value, (int, float)) and not isinstance(value, bool)
        case "boolean":
            return isinstance(value, bool)
        case "array":
            return isinstance(value, list) and all(_check_type(v, schema["items"]) for v in value)
    return True


@dataclass
class Tool:
    spec: ToolSpec
    fn: Callable[..., Any]
    # Changes something (files, processes, the outside world)? Mutating tools ask
    # for permission by default; read-only ones don't.
    mutating: bool = False
    # What permission rule patterns match against, e.g. the path or the command.
    # Tools without one can only be matched by bare tool-name rules.
    subject: Callable[[dict[str, Any]], str] | None = None
    # What the call would do, for the permission prompt (e.g. a diff). Raising
    # means the call would fail, so the user isn't asked about it.
    preview: Callable[[dict[str, Any]], str | None] | None = None
    # How to highlight the preview: a Pygments lexer name.
    preview_lexer: str = "diff"
    # Splits a subject into the parts that must each be allowed, e.g. the simple
    # commands in a shell pipeline. Returning None means "can't tell", so wildcard
    # allow rules don't apply and the user is asked.
    parts: Callable[[str], list[str] | None] | None = None
    # Overrides the registry's timeout, for tools that enforce their own.
    timeout: float | None = None

    @classmethod
    def from_function(
        cls,
        fn: Callable[..., Any],
        name: str | None = None,
        *,
        mutating: bool = False,
        subject: Callable[[dict[str, Any]], str] | None = None,
        preview: Callable[[dict[str, Any]], str | None] | None = None,
        **extra: Any,
    ) -> Tool:
        hints = get_type_hints(fn)
        properties: dict[str, Any] = {}
        required: list[str] = []
        for pname, param in inspect.signature(fn).parameters.items():
            if pname not in hints:
                raise TypeError(f"{fn.__name__}: parameter {pname!r} needs a type hint")
            properties[pname] = _schema_for(hints[pname])
            if param.default is inspect.Parameter.empty:
                required.append(pname)
        schema = {
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": False,
        }
        description = inspect.getdoc(fn) or ""
        return cls(ToolSpec(name or fn.__name__, description, schema), fn, mutating, subject, preview, **extra)

    def validate(self, args: dict[str, Any]) -> str | None:
        """Return an error message for the model, or None if the arguments are fine."""
        if "__invalid_json__" in args:
            return f"Arguments were not valid JSON: {args['__invalid_json__'][:200]}"
        props = self.spec.input_schema["properties"]
        missing = [p for p in self.spec.input_schema["required"] if p not in args]
        if missing:
            return f"Missing required arguments: {', '.join(missing)}"
        unknown = [k for k in args if k not in props]
        if unknown:
            return f"Unknown arguments: {', '.join(unknown)}"
        for k, v in args.items():
            if not _check_type(v, props[k]):
                return f"Argument {k!r} should be of type {props[k]['type']}"
        return None


@dataclass(frozen=True)
class ToolOutput:
    """Return this from a tool to show the user something other than what the model sees."""

    content: str
    display: str | None = None
    is_error: bool = False  # it ran, and failed: tell the model so


class ToolRegistry:
    def __init__(self, timeout: float = 60.0, max_output_chars: int = 20_000):
        self._tools: dict[str, Tool] = {}
        self._reset_hooks: list[Callable[[], None]] = []
        self._prepare_hooks: list[Callable[[], Awaitable[list[str]]]] = []
        self._close_hooks: list[Callable[[], Awaitable[None]]] = []
        self.timeout = timeout
        self.max_output_chars = max_output_chars

    def tool(
        self,
        fn: Callable[..., Any] | None = None,
        *,
        name: str | None = None,
        mutating: bool = False,
        subject: Callable[[dict[str, Any]], str] | None = None,
    ):
        """Decorator: @registry.tool, or @registry.tool(mutating=True, ...)."""

        def register(f: Callable[..., Any]) -> Callable[..., Any]:
            self.add(Tool.from_function(f, name, mutating=mutating, subject=subject))
            return f

        return register(fn) if fn else register

    def add(self, tool: Tool) -> None:
        if tool.spec.name in self._tools:
            raise ValueError(f"Duplicate tool name: {tool.spec.name}")
        self._tools[tool.spec.name] = tool

    def remove(self, name: str) -> None:
        self._tools.pop(name, None)

    @property
    def names(self) -> list[str]:
        return sorted(self._tools)

    def on_prepare(self, hook: Callable[[], Awaitable[list[str]]]) -> None:
        """Register something to do before a run uses the tools (start MCP servers). It returns problems to report."""
        self._prepare_hooks.append(hook)

    def on_close(self, hook: Callable[[], Awaitable[None]]) -> None:
        """Register clean-up for when golem is done with these tools (stop MCP servers)."""
        self._close_hooks.append(hook)

    async def prepare(self) -> list[str]:
        problems: list[str] = []
        for hook in self._prepare_hooks:
            problems += await hook()
        return problems

    async def aclose(self) -> None:
        for hook in self._close_hooks:
            await hook()

    def on_reset(self, hook: Callable[[], None]) -> None:
        """Register state to clear when a new conversation starts (e.g. which files were read)."""
        self._reset_hooks.append(hook)

    def reset(self) -> None:
        for hook in self._reset_hooks:
            hook()

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    @property
    def specs(self) -> list[ToolSpec]:
        # Sorted, so the tool list (and therefore the prompt cache prefix) is stable.
        return [self._tools[n].spec for n in sorted(self._tools)]

    async def execute(self, call: ToolCall) -> ToolResult:
        def err(msg: str) -> ToolResult:
            return ToolResult(call.id, msg, is_error=True)

        tool = self._tools.get(call.name)
        if tool is None:
            return err(f"No such tool: {call.name}")
        if problem := tool.validate(call.input):
            return err(problem)
        try:
            if inspect.iscoroutinefunction(tool.fn):
                coro = tool.fn(**call.input)
            else:
                coro = asyncio.to_thread(tool.fn, **call.input)
            timeout = tool.timeout or self.timeout
            output = await asyncio.wait_for(coro, timeout)
        except asyncio.TimeoutError:
            return err(f"Tool timed out after {timeout}s")
        except Exception as e:  # noqa: BLE001 - the model should see every failure
            return err(f"{type(e).__name__}: {e}")

        display = None
        is_error = False
        if isinstance(output, ToolOutput):
            output, display, is_error = output.content, output.display, output.is_error
        text = output if isinstance(output, str) else repr(output)
        if len(text) > self.max_output_chars:
            dropped = len(text) - self.max_output_chars
            text = text[: self.max_output_chars] + f"\n[truncated {dropped} characters]"
        return ToolResult(call.id, text, is_error=is_error, display=display)

    async def execute_all(self, calls: list[ToolCall]) -> list[ToolResult]:
        return list(await asyncio.gather(*(self.execute(c) for c in calls)))

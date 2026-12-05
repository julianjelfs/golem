"""golem "prompt" [--provider anthropic|openai] [--model ...]"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from golem.agent import Agent, RunDone, ToolFinished, ToolStarted
from golem.builtin_tools import register_builtins
from golem.messages import Retrying, StreamReset, TextDelta, ToolCallStart
from golem.providers import AnthropicProvider, OpenAIProvider, RetryingProvider
from golem.tools import ToolRegistry

# No OpenAI default: pick a current model yourself with --model.
DEFAULT_MODELS = {"anthropic": "claude-opus-5-5"}

DIM, RED, RESET = "\033[2m", "\033[31m", "\033[0m"


def _err(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


async def _run(args: argparse.Namespace) -> None:
    model = args.model or DEFAULT_MODELS.get(args.provider)
    if not model:
        sys.exit(f"--model is required for {args.provider}")
    inner = AnthropicProvider() if args.provider == "anthropic" else OpenAIProvider()
    provider = RetryingProvider(inner)
    tools = ToolRegistry()
    register_builtins(tools, Path.cwd())
    agent = Agent(
        provider=provider,
        model=model,
        tools=tools,
        system="You are a helpful assistant with read-only access to the user's files.",
    )

    at_line_start = True
    async for event in agent.stream(args.prompt):
        match event:
            case TextDelta(text=text):
                sys.stdout.write(text)
                sys.stdout.flush()
                at_line_start = text.endswith("\n")
            case StreamReset():
                # A terminal can't un-print, so mark the break; the retry resends it all.
                if not at_line_start:
                    print()
                _err(f"{RED}[connection lost; restarting this response]{RESET}")
                at_line_start = True
            case Retrying(attempt=attempt, delay=delay, error=error):
                _err(f"{DIM}[attempt {attempt} failed: {type(error).__name__}; retrying in {delay:.1f}s]{RESET}")
            case ToolCallStart():
                if not at_line_start:
                    print()
                    at_line_start = True
            case ToolStarted(call=call):
                _err(f"{DIM}-> {call.name}({json.dumps(call.input)[:200]}){RESET}")
            case ToolFinished(result=result) if result.is_error:
                _err(f"{RED}   error: {result.content[:200]}{RESET}")
            case RunDone(result=result):
                if not at_line_start:
                    print()
                u = result.usage
                _err(
                    f"\n{DIM}[{result.turns} turns, stop={result.stop_reason}, in={u.input_tokens} "
                    f"out={u.output_tokens} cache_read={u.cache_read_tokens} "
                    f"cache_write={u.cache_write_tokens}]{RESET}"
                )


def main() -> None:
    parser = argparse.ArgumentParser(prog="golem")
    parser.add_argument("prompt")
    parser.add_argument("--provider", choices=["anthropic", "openai"], default="anthropic")
    parser.add_argument("--model")
    try:
        asyncio.run(_run(parser.parse_args()))
    except KeyboardInterrupt:
        _err("\ninterrupted")
        sys.exit(130)


if __name__ == "__main__":
    main()

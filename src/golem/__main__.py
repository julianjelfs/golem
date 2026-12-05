"""golem "prompt" [--provider anthropic|openai] [--model ...]"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from golem.agent import Agent
from golem.builtin_tools import register_builtins
from golem.messages import Response
from golem.providers import AnthropicProvider, OpenAIProvider
from golem.tools import ToolRegistry

# No OpenAI default: pick a current model yourself with --model.
DEFAULT_MODELS = {"anthropic": "claude-opus-5-5"}


def _print_response(r: Response) -> None:
    for call in r.message.tool_calls:
        print(f"  -> {call.name}({call.input})", file=sys.stderr)
    if r.message.text:
        print(r.message.text)


async def _run(args: argparse.Namespace) -> None:
    model = args.model or DEFAULT_MODELS.get(args.provider)
    if not model:
        sys.exit(f"--model is required for {args.provider}")
    provider = AnthropicProvider() if args.provider == "anthropic" else OpenAIProvider()
    tools = ToolRegistry()
    register_builtins(tools, Path.cwd())
    agent = Agent(
        provider=provider,
        model=model,
        tools=tools,
        system="You are a helpful assistant with read-only access to the user's files.",
        on_response=_print_response,
    )
    result = await agent.run(args.prompt)
    u = result.usage
    print(
        f"\n[{result.turns} turns, stop={result.stop_reason}, in={u.input_tokens} "
        f"out={u.output_tokens} cache_read={u.cache_read_tokens} cache_write={u.cache_write_tokens}]",
        file=sys.stderr,
    )


def main() -> None:
    parser = argparse.ArgumentParser(prog="golem")
    parser.add_argument("prompt")
    parser.add_argument("--provider", choices=["anthropic", "openai"], default="anthropic")
    parser.add_argument("--model")
    asyncio.run(_run(parser.parse_args()))


if __name__ == "__main__":
    main()

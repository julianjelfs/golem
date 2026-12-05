"""Command line.

    golem                             interactive session
    golem "prompt"                    one-shot (or pipe the prompt in on stdin)
    golem config                      show effective config and where each value came from
    golem context                     show the system prompt this directory would get
    golem auth set|clear <provider>   store or remove an API key in the OS keyring

Shared flags for the first two: --provider, --model, --max-tokens, --yolo.
"""

from __future__ import annotations

import argparse
import asyncio
import getpass
import sys
from pathlib import Path

from rich.console import Console

from golem.app import build_agent, build_meter
from golem.config import ConfigError, load_config
from golem.context import build_system_prompt, describe_context
from golem.credentials import ENV_VARS, CredentialError, delete_api_key, find_api_key, store_api_key
from golem.pricing import PricingError
from golem.providers import ProviderError
from golem.redact import configure_logging, redact
from golem.ui.approve import TerminalApprover
from golem.ui.render import TurnRenderer
from golem.ui.repl import Repl

SUBCOMMANDS = ("config", "auth", "context")


def _err(text: str) -> None:
    print(redact(text), file=sys.stderr, flush=True)


async def _one_shot(agent, prompt: str, can_ask: bool, meter=None) -> None:
    out = Console()
    # In a terminal everything goes to one console. Piped, only the model's text
    # goes to stdout, so `golem "..." > answer.md` captures just the answer.
    chrome = out if out.is_terminal else Console(stderr=True)
    renderer = TurnRenderer(out, chrome, meter=meter)
    if can_ask:
        from prompt_toolkit import PromptSession

        agent.approver = TerminalApprover(chrome, PromptSession(), lambda: renderer)
    with renderer:
        async for event in agent.stream(prompt):
            renderer.handle(event)


def _run(args: argparse.Namespace) -> None:
    config = load_config(
        Path.cwd(),
        flags={"provider": args.provider, "model": args.model, "max_tokens": args.max_tokens},
    )
    prompt = build_system_prompt(Path.cwd())
    meter = build_meter()
    agent = build_agent(config, Path.cwd(), yolo=args.yolo, prompt=prompt, meter=meter)
    if args.yolo:
        _err("golem: --yolo: tool calls run without asking (deny rules still apply)")
    if args.prompt is not None:
        asyncio.run(_one_shot(agent, args.prompt, can_ask=sys.stdin.isatty(), meter=meter))
    elif not sys.stdin.isatty():
        # stdin is the prompt, so there's no one to ask: calls needing approval are refused.
        asyncio.run(_one_shot(agent, sys.stdin.read(), can_ask=False, meter=meter))
    else:
        asyncio.run(Repl(agent, Console(), prompt=prompt, meter=meter).run())


def _config_command(argv: list[str]) -> None:
    argparse.ArgumentParser(prog="golem config", description="Show effective configuration").parse_args(argv)
    config = load_config(Path.cwd())
    print(config.describe())
    print()
    for provider in ENV_VARS:
        found = find_api_key(provider)
        print(f"{provider} API key: {'set, from ' + found.source if found else 'not found'}")


def _context_command(argv: list[str]) -> None:
    argparse.ArgumentParser(prog="golem context", description="Show the assembled system prompt").parse_args(argv)
    prompt = build_system_prompt(Path.cwd())
    print(describe_context(prompt.render(), prompt))


def _auth_command(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="golem auth", description="Manage API keys in the OS keyring")
    parser.add_argument("action", choices=["set", "clear"])
    parser.add_argument("provider", choices=sorted(ENV_VARS))
    args = parser.parse_args(argv)
    if args.action == "set":
        value = getpass.getpass(f"{args.provider} API key (input hidden): ").strip()
        if not value:
            sys.exit("No key entered; nothing stored.")
        store_api_key(args.provider, value)
        print(f"Stored. Note {ENV_VARS[args.provider]}, if set, takes precedence.")
    else:
        delete_api_key(args.provider)
        print("Removed.")


def _prompt_command(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="golem", epilog="Also: golem config, golem context, golem auth")
    parser.add_argument("prompt", nargs="?", help="omit for an interactive session")
    parser.add_argument("--provider", choices=["anthropic", "openai"])
    parser.add_argument("--model")
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument(
        "--yolo",
        action="store_true",
        help="run tool calls without asking for permission (deny rules still apply)",
    )
    _run(parser.parse_args(argv))


def main() -> None:
    configure_logging()
    argv = sys.argv[1:]
    try:
        # A bare word that names a subcommand is the subcommand. To send the
        # prompt "config" to the model, quote something around it.
        if argv and argv[0] in SUBCOMMANDS:
            {"config": _config_command, "auth": _auth_command, "context": _context_command}[argv[0]](argv[1:])
        else:
            _prompt_command(argv)
    except (ConfigError, CredentialError, PricingError) as e:
        _err(f"golem: {e}")
        sys.exit(2)
    except ProviderError as e:
        _err(f"golem: {e}")
        sys.exit(1)
    except KeyboardInterrupt:
        _err("\ninterrupted")
        sys.exit(130)


if __name__ == "__main__":
    main()

"""Command line.

    golem "prompt" [--provider ...] [--model ...] [--max-tokens N]
    golem config                      show effective config and where each value came from
    golem auth set|clear <provider>   store or remove an API key in the OS keyring
"""

from __future__ import annotations

import argparse
import asyncio
import getpass
import json
import sys
from pathlib import Path

from golem.agent import RunDone, ToolFinished, ToolStarted
from golem.app import build_agent
from golem.config import ConfigError, load_config
from golem.credentials import ENV_VARS, CredentialError, delete_api_key, find_api_key, store_api_key
from golem.messages import Retrying, StreamReset, TextDelta, ToolCallStart
from golem.providers import ProviderError
from golem.redact import configure_logging, redact

DIM, RED, RESET = "\033[2m", "\033[31m", "\033[0m"
SUBCOMMANDS = ("config", "auth")


def _err(text: str) -> None:
    print(redact(text), file=sys.stderr, flush=True)


async def _run(args: argparse.Namespace) -> None:
    config = load_config(
        Path.cwd(),
        flags={"provider": args.provider, "model": args.model, "max_tokens": args.max_tokens},
    )
    agent = build_agent(config, Path.cwd())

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


def _config_command(argv: list[str]) -> None:
    argparse.ArgumentParser(prog="golem config", description="Show effective configuration").parse_args(argv)
    config = load_config(Path.cwd())
    print(config.describe())
    print()
    for provider in ENV_VARS:
        found = find_api_key(provider)
        print(f"{provider} API key: {'set, from ' + found.source if found else 'not found'}")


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
    parser = argparse.ArgumentParser(prog="golem", epilog="Also: golem config, golem auth")
    parser.add_argument("prompt")
    parser.add_argument("--provider", choices=["anthropic", "openai"])
    parser.add_argument("--model")
    parser.add_argument("--max-tokens", type=int)
    asyncio.run(_run(parser.parse_args(argv)))


def main() -> None:
    configure_logging()
    argv = sys.argv[1:]
    try:
        # A bare word that names a subcommand is the subcommand. To send the
        # prompt "config" to the model, quote something around it.
        if argv and argv[0] in SUBCOMMANDS:
            {"config": _config_command, "auth": _auth_command}[argv[0]](argv[1:])
        else:
            _prompt_command(argv)
    except (ConfigError, CredentialError) as e:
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

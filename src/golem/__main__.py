"""Command line.

    golem                             interactive session
    golem "prompt"                    one-shot (or pipe the prompt in on stdin)
    golem config                      show effective config and where each value came from
    golem context                     show the system prompt this directory would get
    golem sessions [--all]            list saved sessions (this directory's, or all)
    golem trace [show] [FILE|ID]      read a trace recorded with --trace
    golem --resume [ID] ["prompt"]    carry on with the latest session here, or the one given
    golem auth set|clear <provider>   store or remove an API key in the OS keyring

Shared flags for the first two: --provider, --model, --max-tokens, --yolo.
"""

from __future__ import annotations

import argparse
import asyncio
import getpass
import json
import signal
import sys
from datetime import datetime
from pathlib import Path

from rich.console import Console

from golem.agent import RunDone
from golem.app import (
    build_agent, build_budget, build_meter, build_tracer, new_conversation, resume_conversation, session_store,
)
from golem.budget import BudgetError
from golem.sessions import Journal, SessionError
from golem.trace import read_trace, show, traces_dir
from golem.config import ConfigError, load_config
from golem.context import build_system_prompt, describe_context
from golem.credentials import ENV_VARS, CredentialError, delete_api_key, find_api_key, store_api_key
from golem.pricing import PricingError
from golem.providers import ProviderError
from golem.redact import configure_logging, redact
from golem.ui.approve import TerminalApprover
from golem.ui.render import TurnRenderer
from golem.ui.repl import Repl

SUBCOMMANDS = ("config", "auth", "context", "sessions", "trace")


def _err(text: str) -> None:
    print(redact(text), file=sys.stderr, flush=True)


async def _one_shot(agent, conversation, prompt: str, can_ask: bool, meter=None) -> None:
    out = Console()
    # In a terminal everything goes to one console. Piped, only the model's text
    # goes to stdout, so `golem "..." > answer.md` captures just the answer.
    chrome = out if out.is_terminal else Console(stderr=True)
    renderer = TurnRenderer(out, chrome, meter=meter)
    if can_ask:
        from prompt_toolkit import PromptSession

        agent.approver = TerminalApprover(chrome, PromptSession(), lambda: renderer)
    conversation.add_user_text(prompt)
    stopped = False
    with renderer:
        async for event in agent.stream(conversation):
            renderer.handle(event)
            stopped = stopped or (isinstance(event, RunDone) and event.result.stop_reason == "budget")
    if isinstance(conversation.journal, Journal) and conversation.journal.path.exists():
        _err(f"golem: session saved; continue with: golem --resume {conversation.journal.id}")
    if stopped:
        sys.exit(3)  # distinguishable from errors (1) and bad config (2) in scripts


def _run(args: argparse.Namespace) -> None:
    config = load_config(
        Path.cwd(),
        flags={"provider": args.provider, "model": args.model, "max_tokens": args.max_tokens, "effort": args.effort},
    )
    store = session_store()
    resumed = None
    if args.resume:
        conversation, resumed = resume_conversation(config, Path.cwd(), args.resume, store)
    else:
        conversation = new_conversation(config, Path.cwd(), store)
    tracer = build_tracer(conversation) if args.trace or config["trace"] else None
    if tracer:
        _err(f"golem: tracing API traffic to {tracer.path}")
    prompt = build_system_prompt(Path.cwd())
    meter = build_meter()
    budget = build_budget(config, meter, args.budget, args.session_budget)
    agent = build_agent(config, Path.cwd(), yolo=args.yolo, prompt=prompt, meter=meter, tracer=tracer, budget=budget)
    if args.yolo:
        _err("golem: --yolo: tool calls run without asking (deny rules still apply)")
    if args.prompt is not None:
        _run_until_hung_up(_one_shot(agent, conversation, args.prompt, can_ask=sys.stdin.isatty(), meter=meter))
    elif not sys.stdin.isatty():
        # stdin is the prompt, so there's no one to ask: calls needing approval are refused.
        _run_until_hung_up(_one_shot(agent, conversation, sys.stdin.read(), can_ask=False, meter=meter))
    else:
        repl = Repl(
            agent, Console(), prompt=prompt, meter=meter, conversation=conversation,
            new_conversation=lambda: new_conversation(config, Path.cwd(), store), resumed=resumed,
        )
        _run_until_hung_up(repl.run())


def _run_until_hung_up(main) -> None:
    """Run `main`, cancelling it cleanly if the terminal closes (SIGHUP) or we're asked to stop (SIGTERM).

    Their default action kills Python on the spot, which would orphan any shell
    command still running (it has its own process group, so the signal doesn't
    reach it). Cancelling instead runs the same clean-up as Ctrl-C: tools are
    killed, the conversation is repaired and saved, and it can be resumed.
    """

    async def runner():
        loop = asyncio.get_running_loop()
        task = asyncio.current_task()
        for sig in (signal.SIGHUP, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, task.cancel)
            except (NotImplementedError, RuntimeError, AttributeError):
                pass  # Windows
        try:
            await main
        except asyncio.CancelledError:
            pass  # hung up: we've cleaned up; exit quietly

    asyncio.run(runner())


def _config_command(argv: list[str]) -> None:
    argparse.ArgumentParser(prog="golem config", description="Show effective configuration").parse_args(argv)
    config = load_config(Path.cwd())
    print(config.describe())
    print()
    for provider in ENV_VARS:
        found = find_api_key(provider)
        print(f"{provider} API key: {'set, from ' + found.source if found else 'not found'}")


def _sessions_command(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="golem sessions", description="List saved sessions, most recent first")
    parser.add_argument("--all", action="store_true", help="every directory's, not just this one's")
    args = parser.parse_args(argv)
    sessions = session_store().list(None if args.all else Path.cwd())
    if not sessions:
        print("No saved sessions" + ("." if args.all else " for this directory; try --all."))
        return
    for s in sessions:
        when = datetime.fromtimestamp(s.updated).strftime("%Y-%m-%d %H:%M")
        where = f"  {s.cwd}" if args.all else ""
        print(f"{s.id}  {when}  {s.messages:>4} msgs  {redact(s.first_prompt)}{where}")


def _trace_command(argv: list[str]) -> None:
    if argv[:1] == ["show"]:
        argv = argv[1:]
    parser = argparse.ArgumentParser(prog="golem trace [show]", description="Read a trace recorded with --trace")
    parser.add_argument("trace", nargs="?", default="latest", help="a trace file, a session id (or its start), or latest")
    which = parser.add_mutually_exclusive_group()
    which.add_argument("--full", type=int, metavar="N", help="call N's request and response in full, as JSON")
    which.add_argument("--raw", type=int, metavar="N", help="call N's response body exactly as received")
    args = parser.parse_args(argv)
    path = _find_trace(args.trace)
    exchanges = read_trace(path)
    if args.full is None and args.raw is None:
        print(f"{path}\n")
        for line in show(exchanges):
            print(line)
        return
    n = args.full if args.full is not None else args.raw
    exchange = next((e for e in exchanges if e.n == n), None)
    if exchange is None:
        sys.exit(f"golem: no call {n} in {path} (it has {len(exchanges)})")
    if args.raw is not None:
        print(exchange.raw)
    else:
        print(json.dumps({"request": exchange.request, "response": exchange.response}, indent=2, ensure_ascii=False))


def _find_trace(ref: str) -> Path:
    if Path(ref).is_file():
        return Path(ref)
    traces = sorted(traces_dir().glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
    if ref == "latest":
        if not traces:
            sys.exit(f"golem: no traces in {traces_dir()}. Record one with golem --trace.")
        return traces[0]
    matches = [p for p in traces if p.stem.startswith(ref)]
    if len(matches) != 1:
        sys.exit(f"golem: {'no trace' if not matches else 'more than one trace'} matching {ref!r} in {traces_dir()}")
    return matches[0]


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
    parser = argparse.ArgumentParser(prog="golem", epilog="Also: golem sessions, golem config, golem context, golem auth")
    parser.add_argument("prompt", nargs="?", help="omit for an interactive session")
    parser.add_argument("--provider", choices=["anthropic", "openai"])
    parser.add_argument("--model")
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--effort", choices=("low", "medium", "high", "xhigh", "max"),
                        help="how hard the model thinks and works (default: the model's own)")
    parser.add_argument(
        "--resume", nargs="?", const="latest", metavar="ID",
        help="continue a saved session: the latest in this directory, or the id given "
        "(to resume the latest and send a prompt: --resume latest \"prompt\")",
    )
    parser.add_argument("--trace", action="store_true", help="record every API request and response (see golem trace)")
    parser.add_argument("--budget", metavar="AMOUNT", help="most one prompt may spend: dollars ($2) or tokens (200k)")
    parser.add_argument("--session-budget", metavar="AMOUNT", help="most the whole session may spend: dollars or tokens")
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
            {"config": _config_command, "auth": _auth_command, "context": _context_command,
             "sessions": _sessions_command, "trace": _trace_command}[argv[0]](argv[1:])
        else:
            _prompt_command(argv)
    except (BudgetError, ConfigError, CredentialError, PricingError, SessionError) as e:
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

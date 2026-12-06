"""Command line.

    golem                             interactive session
    golem "prompt"                    one-shot (or pipe the prompt in on stdin)
    golem config                      show effective config and where each value came from
    golem context                     show the system prompt this directory would get
    golem sessions [--all]            list saved sessions (this directory's, or all)
    golem trace [show] [FILE|ID]      read a trace recorded with --trace
    golem --resume [ID] ["prompt"]    carry on with the latest session here, or the one given
    golem auth set|clear <provider>   store or remove an API key in the OS keyring
    golem mcp [list]                  start the configured MCP servers, list what they offer, stop them
    golem mcp login|logout NAME       log in to (or out of) a remote MCP server
    golem eval [--task GLOB] [--repeat N] [--compare OLD [NEW]]   run the eval set (see evaluate.py)

Shared flags for the first two: --provider, --model, --max-tokens, --yolo.
"""

from __future__ import annotations

import argparse
import asyncio
import getpass
import json
import os
import signal
import sys
from datetime import datetime
from pathlib import Path

from rich.console import Console

from golem.agent import RunDone
from golem.app import (
    build_agent, build_budget, build_memory, build_meter, build_tracer, new_conversation, resume_conversation,
    session_store,
)
from golem.budget import BudgetError, BudgetGuard, limits_from
from golem.sessions import Journal, SessionError
from golem.trace import read_trace, show, traces_dir
from golem.config import ConfigError, load_config
from golem.context import build_system_prompt, describe_context
from golem.credentials import ENV_VARS, CredentialError, delete_api_key, find_api_key, store_api_key
from golem.evaluate import EvalError
from golem.mcp import McpError
from golem.pricing import Meter, PriceTable, PricingError, format_dollars, user_pricing_path
from golem.providers import ProviderError
from golem.redact import configure_logging, redact
from golem.ui.approve import TerminalApprover
from golem.ui.render import TurnRenderer
from golem.ui.repl import Repl

SUBCOMMANDS = ("config", "auth", "context", "sessions", "trace", "eval", "mcp", "memory")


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
    extra = []
    if manager := getattr(agent.tools, "mcp", None):  # @server:uri: resources to send with it
        extra, problems = await manager.expand_mentions(prompt)
        for problem in problems:
            _err(f"golem: {problem}")
    conversation.add_user_text(prompt, extra)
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
    memory = build_memory(config, Path.cwd())
    prompt = build_system_prompt(Path.cwd(), memory=memory)
    meter = build_meter()
    budget = build_budget(config, meter, args.budget, args.session_budget)
    agent = build_agent(config, Path.cwd(), yolo=args.yolo, prompt=prompt, meter=meter, tracer=tracer, budget=budget,
                        memory=memory)
    if args.yolo:
        _err("golem: --yolo: tool calls run without asking (deny rules still apply)")
    if getattr(args, "web", False):
        from golem.ui.web import WebSession, serve

        journal = conversation.journal
        session = WebSession(agent, conversation, meter, title=f"golem · {Path.cwd().name}",
                             session_id=getattr(journal, "id", None))
        main = serve(session, port=args.port, open_browser=not args.no_browser)
    elif args.prompt is not None:
        main = _one_shot(agent, conversation, args.prompt, can_ask=sys.stdin.isatty(), meter=meter)
    elif not sys.stdin.isatty():
        # stdin is the prompt, so there's no one to ask: calls needing approval are refused.
        main = _one_shot(agent, conversation, sys.stdin.read(), can_ask=False, meter=meter)
    else:
        repl = Repl(
            agent, Console(), prompt=prompt, meter=meter, conversation=conversation,
            new_conversation=lambda: new_conversation(config, Path.cwd(), store), resumed=resumed, memory=memory,
        )
        main = repl.run()
    _run_until_hung_up(_then_close(main, agent))


async def _then_close(main, agent) -> None:
    """Run, then shut down whatever the tools started (MCP servers), however it ended."""
    try:
        await main
    finally:
        await agent.tools.aclose()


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
    prompt = build_system_prompt(Path.cwd(), memory=build_memory(load_config(Path.cwd()), Path.cwd()))
    print(describe_context(prompt.render(), prompt))


def _memory_command(argv: list[str]) -> None:
    from golem.memory import edit

    parser = argparse.ArgumentParser(prog="golem memory", description="Notes golem keeps across sessions")
    parser.add_argument("action", nargs="?", choices=["show", "edit", "path"], default="show")
    parser.add_argument("scope", nargs="?", choices=["project", "user"], default="project")
    args = parser.parse_args(argv)
    memory = build_memory(load_config(Path.cwd()), Path.cwd())
    if memory is None:
        sys.exit("golem memory: memory is off (memory.enabled = false)")
    if args.action == "show":
        print(memory.describe())
    elif args.action == "path":
        print(memory.path(args.scope))
    elif problem := edit(memory.ensure(args.scope)):
        sys.exit(problem)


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


def _eval_command(argv: list[str]) -> None:
    from golem import evaluate as ev

    parser = argparse.ArgumentParser(prog="golem eval", description="Run the eval set and report what it cost")
    parser.add_argument("--tasks", type=Path, default=Path("evals/tasks"), help="the tasks directory")
    parser.add_argument("--task", action="append", metavar="GLOB", help="only tasks matching (repeatable)")
    parser.add_argument("--provider", choices=["anthropic", "openai"])
    parser.add_argument("--model")
    parser.add_argument("--effort", choices=("low", "medium", "high", "xhigh", "max"))
    parser.add_argument("--repeat", type=int, default=1, help="runs of each task; more runs, less noise")
    parser.add_argument("--parallel", type=int, default=4, help="runs at once (default 4)")
    parser.add_argument("--budget", default="$1", metavar="AMOUNT", help="most one run may spend (default $1)")
    parser.add_argument("--output", type=Path, default=Path("evals/results"), help="where results are saved")
    parser.add_argument("--yes", "-y", action="store_true", help="don't ask before spending")
    parser.add_argument("--dry-run", action="store_true", help="show the tasks and the estimate, run nothing")
    parser.add_argument("--compare", nargs="+", metavar="RESULTS", type=Path,
                        help="compare two saved runs (or one with the latest for its model), run nothing")
    parser.add_argument("--check-solutions", action="store_true",
                        help="no model: check each task's checks fail as given and pass with its solution")
    args = parser.parse_args(argv)

    if args.compare:
        if len(args.compare) > 2:
            sys.exit("golem eval: --compare takes one or two results files")
        old = ev.load_run(args.compare[0])
        new_path = args.compare[1] if len(args.compare) == 2 else ev.latest(args.output, old.meta.get("model", ""))
        if new_path is None or new_path.resolve() == args.compare[0].resolve():
            sys.exit(f"golem eval: nothing newer for {old.meta.get('model')} in {args.output} to compare with")
        print(ev.compare(old, ev.load_run(new_path)))
        return

    tasks = ev.load_tasks(args.tasks, args.task)
    if args.check_solutions:
        bad = 0
        for task, before, after in ev.check_solutions(tasks):
            tests_nothing = all(c.passed for c in before)
            broken = [c for c in after if not c.passed]
            bad += tests_nothing or bool(broken)
            print(f"{'BAD' if tests_nothing or broken else 'ok '} {task.name}")
            if tests_nothing:
                print("    every check passes before any change: the task tests nothing")
            for c in broken:
                print(f"    fails with the solution: {c.check} {c.detail}")
        sys.exit(1 if bad else 0)

    config = load_config(Path.cwd(), flags={"provider": args.provider, "model": args.model, "effort": args.effort})
    prices = PriceTable.load(user_pricing_path())
    previous_path = ev.latest(args.output, config.model)
    previous = ev.load_run(previous_path) if previous_path else None
    dollars, basis = ev.estimate(tasks, args.repeat, previous, prices.find(config["provider"], config.model))
    runs = len(tasks) * args.repeat
    print(f"{len(tasks)} task(s) x {args.repeat} = {runs} run(s) on {config.model}"
          f" ({config['provider']}, effort {config['effort'] or 'default'}), {args.parallel} at a time.")
    cap = f"; at most {args.budget} a run"
    print(f"Estimated cost: {'unknown' if dollars is None else format_dollars(dollars)} ({basis}){cap}.")
    if args.dry_run:
        for t in tasks:
            print(f"  {t.name}  [{t.kind}]")
        return
    if not args.yes:
        if not sys.stdin.isatty():
            sys.exit("golem eval: not a terminal, so nothing to ask: pass --yes to spend the money")
        if input("Run? [y/N] ").strip().lower() not in ("y", "yes"):
            return

    # Checks and the agent's shell both run pytest and friends: find this venv's first.
    os.environ["PATH"] = os.pathsep.join([str(Path(sys.executable).parent), os.environ.get("PATH", "")])
    # Your own GOLEM.md would make results depend on whose machine ran them.
    prompt_env = {**os.environ, "XDG_CONFIG_HOME": str(Path(args.tasks).resolve() / ".no-user-config")}

    def make_agent(work: Path, task):
        meter = Meter(prices)
        budget = BudgetGuard(meter, run=limits_from(None, None, args.budget))
        agent = build_agent(config, work, yolo=True, prompt=build_system_prompt(work, prompt_env),
                            meter=meter, budget=budget)
        if task.max_turns:
            agent.max_turns = task.max_turns

        def spent():
            u = meter.usage
            return meter.cost.total, u.input_tokens + u.cache_write_tokens, u.cache_read_tokens, u.output_tokens

        return agent, spent

    meta = {"date": datetime.now().isoformat(timespec="seconds"), "provider": config["provider"],
            "model": config.model, "effort": config["effort"], "repeat": args.repeat, "budget": args.budget,
            "commit": ev.git_commit(Path.cwd()), "tasks": [t.name for t in tasks]}
    results = ev.run_sync(ev.run_all(tasks, make_agent, args.repeat, args.parallel,
                                     on_done=lambda r: print(ev.progress_line(r), flush=True)))
    run = ev.Run(meta, results)  # type: ignore[arg-type]
    print()
    print(ev.report(run))
    path = ev.save(run, args.output)
    print(f"\nSaved {path}")
    if previous_path:
        print(f"Compare with the previous run: golem eval --compare {previous_path} {path}")


def _mcp_command(argv: list[str]) -> None:
    from golem.mcp import McpManager, list_servers, parse_servers

    parser = argparse.ArgumentParser(prog="golem mcp", description="MCP servers: list what they offer, or log in to one")
    parser.add_argument("action", nargs="?", choices=["list", "login", "logout"], default="list")
    parser.add_argument("server", nargs="?", help="for login and logout")
    args = parser.parse_args(argv)
    config = load_config(Path.cwd())
    servers = parse_servers(config["mcp.servers"])
    if not servers:
        print("No MCP servers configured. In your user config:\n\n"
              "    [mcp.servers.filesystem]\n    command = \"npx\"\n"
              "    args = [\"-y\", \"@modelcontextprotocol/server-filesystem\", \"/some/dir\"]\n\n"
              "    [mcp.servers.linear]\n    url = \"https://mcp.linear.app/mcp\"")
        return
    if args.action == "list":
        for line in asyncio.run(list_servers(servers, Path.cwd())):
            print(redact(line))
        return
    if not args.server:
        sys.exit(f"golem mcp {args.action}: which server? ({', '.join(s.name for s in servers)})")
    manager = McpManager(servers, Path.cwd())
    if args.action == "logout":
        print(f"Logged out of {args.server}." if manager.logout(args.server) else f"Not logged in to {args.server}.")
        return

    async def login() -> str:
        import webbrowser

        try:
            return await manager.login(args.server, webbrowser.open, lambda line: print(line, flush=True))
        finally:
            await manager.aclose()

    print(redact(asyncio.run(login())))


def _prompt_command(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="golem", epilog="Also: golem sessions, golem config, golem context, golem memory, golem auth")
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
    parser.add_argument("--web", action="store_true",
                        help="drive the session from a browser: a local web UI on 127.0.0.1 (needs golem[web])")
    parser.add_argument("--port", type=int, default=0, help="with --web: the port (default: any free one)")
    parser.add_argument("--no-browser", action="store_true", help="with --web: print the URL, don't open it")
    args = parser.parse_args(argv)
    if args.web and args.prompt is not None:
        parser.error("--web takes no prompt: type it in the browser")
    _run(args)


def main() -> None:
    configure_logging()
    argv = sys.argv[1:]
    try:
        # A bare word that names a subcommand is the subcommand. To send the
        # prompt "config" to the model, quote something around it.
        if argv and argv[0] in SUBCOMMANDS:
            {"config": _config_command, "auth": _auth_command, "context": _context_command,
             "sessions": _sessions_command, "trace": _trace_command, "eval": _eval_command,
             "mcp": _mcp_command, "memory": _memory_command}[argv[0]](argv[1:])
        else:
            _prompt_command(argv)
    except (BudgetError, ConfigError, CredentialError, EvalError, McpError, PricingError, SessionError) as e:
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

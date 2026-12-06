"""Assemble a working agent from configuration. Kept out of the CLI so other UIs can reuse it."""

from __future__ import annotations

import os
from pathlib import Path

import httpx

from golem.agent import Agent
from golem.budget import BudgetGuard, limits_from
from golem.builtin_tools import register_builtins
from golem.config import Config
from golem.context import SystemPrompt, build_system_prompt
from golem.conversation import Conversation
from golem.credentials import require_api_key
from golem.permissions import PermissionPolicy
from golem.pricing import Meter, MeteredProvider, PriceTable, user_pricing_path
from golem.providers import (
    AnthropicProvider,
    OpenAIProvider,
    RetryingProvider,
    RetryPolicy,
)
from golem.providers.base import Provider
from golem.ratelimit import RateLimitedProvider, RateLimiter
from golem.sessions import (
    SessionInfo,
    SessionStore,
    new_id,
    repair_loaded,
    sessions_dir,
)
from golem.mcp import McpManager, parse_servers
from golem.tools import ToolRegistry
from golem.trace import Tracer, TracingTransport, traces_dir
from golem.window import ContextManager, ContextWindows, user_models_path


def build_provider(config: Config, meter: Meter | None = None, tracer: Tracer | None = None) -> Provider:
    name = config["provider"]
    key = require_api_key(name)
    base_url = config[f"providers.{name}.base_url"]
    client = None
    if tracer is not None:
        client = httpx.AsyncClient(timeout=600.0, transport=TracingTransport(httpx.AsyncHTTPTransport(), tracer))
    inner: Provider
    if name == "anthropic":
        inner = AnthropicProvider(
            api_key=key, base_url=base_url, client=client,
            prompt_caching=config["providers.anthropic.prompt_caching"],
            fallbacks=None if config["providers.anthropic.fallbacks"] == "off" else config["providers.anthropic.fallbacks"],
        )
    else:
        inner = OpenAIProvider(api_key=key, base_url=base_url, client=client)
    if config["ratelimit.enabled"]:
        inner = RateLimitedProvider(inner, build_limiter(config))
    if meter is not None:
        inner = MeteredProvider(inner, meter)  # inside the retries, so every attempt counts
    policy = RetryPolicy(
        max_attempts=config["retry.max_attempts"],
        max_total_wait=config["retry.max_total_wait"],
    )
    return RetryingProvider(inner, policy)


_LIMITERS: dict[str, RateLimiter] = {}


def build_limiter(config: Config) -> RateLimiter:
    """One per provider per process, so every call to it (subagents, summaries) shares one account."""
    name = config["provider"]
    if name not in _LIMITERS:
        configured = {
            kind: config[f"ratelimit.{kind}_per_minute"]
            for kind in ("requests", "input_tokens", "output_tokens")
            if config[f"ratelimit.{kind}_per_minute"]
        }
        _LIMITERS[name] = RateLimiter(
            configured=configured,
            max_concurrent=config["ratelimit.max_concurrent"] or None,
            counts_cache_reads=name == "openai",
        )
    return _LIMITERS[name]


def build_policy(config: Config, yolo: bool = False) -> PermissionPolicy:
    return PermissionPolicy.from_strings(
        allow=config["permissions.allow"],
        ask=config["permissions.ask"],
        deny=config["permissions.deny"],
        yolo=yolo,
    )


def build_meter() -> Meter:
    return Meter(PriceTable.load(user_pricing_path()))


SUMMARY_MODELS = {"anthropic": "claude-haiku-5-5"}  # cheap, and the same 1M window


def build_context_manager(config: Config) -> ContextManager:
    provider = config["provider"]
    return ContextManager(
        provider=provider,
        windows=ContextWindows.load(user_models_path(os.environ)),
        strategy=config["context.strategy"],
        trigger=config["context.trigger"],
        keep=config["context.keep_tool_results"],
        window_override=config["context.window"],
        summary_model=config["context.summary_model"] or SUMMARY_MODELS.get(provider),
    )


def build_budget(config: Config, meter: Meter, run: str | None = None, session: str | None = None) -> BudgetGuard:
    """Limits from config, with --budget / --session-budget amounts (dollars or tokens) on top."""
    return BudgetGuard(
        meter,
        run=limits_from(config["budget.run_dollars"], config["budget.run_tokens"], run),
        session=limits_from(config["budget.session_dollars"], config["budget.session_tokens"], session),
        task_budget=config["provider"] == "anthropic" and config["providers.anthropic.task_budget"],
    )


def build_agent(
    config: Config,
    root: Path,
    yolo: bool = False,
    prompt: SystemPrompt | None = None,
    meter: Meter | None = None,
    tracer: Tracer | None = None,
    budget: BudgetGuard | None = None,
) -> Agent:
    tools = ToolRegistry(
        timeout=config["tools.timeout"],
        max_output_chars=config["tools.max_output_chars"],
    )
    register_builtins(tools, root)
    if config["mcp.servers"]:
        McpManager(parse_servers(config["mcp.servers"]), root).attach(tools)
    return Agent(
        provider=build_provider(config, meter, tracer),
        model=config.model,
        tools=tools,
        system=(prompt or build_system_prompt(root)).render(),
        max_turns=config["max_turns"],
        max_repeats=config["max_repeats"],
        effort=config["effort"],
        show_thinking=config["show_thinking"],
        max_tokens=config["max_tokens"],
        permissions=build_policy(config, yolo),
        context=build_context_manager(config),
        budget=budget,
    )


def session_store() -> SessionStore:
    return SessionStore(sessions_dir())


def new_conversation(config: Config, root: Path, store: SessionStore | None = None) -> Conversation:
    """An empty conversation, saved as it goes unless sessions.save is off."""
    if not config["sessions.save"]:
        return Conversation()
    return Conversation(journal=(store or session_store()).create(root, config["provider"], config.model))


def resume_conversation(
    config: Config, root: Path, ref: str, store: SessionStore | None = None
) -> tuple[Conversation, SessionInfo]:
    """A saved conversation, repaired if it was cut off mid-turn, carrying on in the same file."""
    store = store or session_store()
    info = store.find(ref, root)
    journal, messages = store.resume(info)
    conversation = Conversation(messages, journal if config["sessions.save"] else None)
    for message in repair_loaded(messages):
        conversation.append(message)
    return conversation, info


def build_tracer(conversation: Conversation) -> Tracer:
    """A trace file named after the session, so the two can be read side by side."""
    journal = getattr(conversation, "journal", None)
    name = getattr(journal, "id", None) or new_id()
    return Tracer(traces_dir() / f"{name}.jsonl")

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
from golem.credentials import find_api_key, require_api_key
from golem.mcp import McpManager, parse_servers
from golem.memory import Memory
from golem.permissions import PermissionPolicy
from golem.pricing import Meter, MeteredProvider, PriceTable, user_pricing_path
from golem.providers import (
    AnthropicProvider,
    OpenAIProvider,
    OpenAIResponsesProvider,
    RetryingProvider,
    RetryPolicy,
)
from golem.providers.base import Provider
from golem.ratelimit import RateLimitedProvider, RateLimiter
from golem.router import RoutedProvider, Target, is_overloaded, parse_target
from golem.sessions import (
    SessionInfo,
    SessionStore,
    new_id,
    repair_loaded,
    sessions_dir,
)
from golem.subagents import SharedBudget, Subagents, read_only_tools, subagent_prompt
from golem.tools import ToolRegistry
from golem.trace import Tracer, TracingTransport, traces_dir
from golem.window import ContextManager, ContextWindows, user_models_path

FAST_MODELS = {"anthropic": "claude-haiku-5-5"}  # cheap, and the same 1M window


def role_chain(config: Config, role: str) -> list[Target]:
    """A role's models: the one to use, then its fallbacks (golem.router)."""
    default = config["provider"]
    listed = [parse_target(e, default) for e in config[f"roles.{role}"]]
    if role == "main":
        head = Target(default, config.model)
        return [head, *[t for t in listed if t != head]]
    if listed:
        return listed
    if role == "fast":
        return [Target(default, FAST_MODELS[default])] if default in FAST_MODELS else role_chain(config, "main")
    if role == "subagent":
        return role_chain(config, "fast")
    if role == "summarise":
        if config["context.summary_model"]:
            return [parse_target(config["context.summary_model"], default)]
        return role_chain(config, "fast")
    raise ValueError(f"no such role: {role}")


class ProviderPool:
    """The providers behind a set of roles: one per API, each Metered(RateLimited(raw)), made when first needed."""

    def __init__(self, config: Config, meter: Meter | None = None, tracer: Tracer | None = None):
        self.config = config
        self.meter = meter
        self.tracer = tracer
        self._inner: dict[str, Provider] = {}

    def inner(self, name: str) -> Provider:
        if name in self._inner:
            return self._inner[name]
        config = self.config
        key = require_api_key(name)  # CredentialError: the router falls back past it
        base_url = config[f"providers.{name}.base_url"]
        client = None
        if self.tracer is not None:
            client = httpx.AsyncClient(timeout=600.0, transport=TracingTransport(httpx.AsyncHTTPTransport(), self.tracer))
        inner: Provider
        if name == "anthropic":
            inner = AnthropicProvider(
                api_key=key, base_url=base_url, client=client,
                prompt_caching=config["providers.anthropic.prompt_caching"],
                fallbacks=None if config["providers.anthropic.fallbacks"] == "off" else config["providers.anthropic.fallbacks"],
            )
        else:
            api = OpenAIResponsesProvider if config["providers.openai.api"] == "responses" else OpenAIProvider
            inner = api(api_key=key, base_url=base_url, client=client)
        if config["ratelimit.enabled"]:
            inner = RateLimitedProvider(inner, build_limiter(config, name))
        if self.meter is not None:
            inner = MeteredProvider(inner, self.meter)  # inside the retries, so every attempt counts
        self._inner[name] = inner
        return inner

    def connect(self, target: Target, has_fallback: bool) -> Provider:
        policy = RetryPolicy(
            max_attempts=self.config["retry.max_attempts"],
            max_total_wait=self.config["retry.max_total_wait"],
            # Overloaded, with somewhere else to go: go now, rather than after minutes of retries.
            give_up=is_overloaded if has_fallback else None,
        )
        return RetryingProvider(self.inner(target.provider), policy)

    def router(self, role: str) -> RoutedProvider:
        chain = role_chain(self.config, role)
        if not any(find_api_key(t.provider) for t in chain):
            require_api_key(chain[0].provider)  # say so now, not at the first prompt
        return RoutedProvider(role, chain, self.connect, cooldown=self.config["router.cooldown"])


def build_provider(config: Config, meter: Meter | None = None, tracer: Tracer | None = None,
                   role: str = "main") -> RoutedProvider:
    return ProviderPool(config, meter, tracer).router(role)


_LIMITERS: dict[str, RateLimiter] = {}


def build_limiter(config: Config, name: str | None = None) -> RateLimiter:
    """One per provider per process, so every call to it (subagents, summaries) shares one account."""
    name = name or config["provider"]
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


def build_context_manager(config: Config) -> ContextManager:
    provider = config["provider"]
    return ContextManager(
        provider=provider,
        windows=ContextWindows.load(user_models_path(os.environ)),
        strategy=config["context.strategy"],
        trigger=config["context.trigger"],
        keep=config["context.keep_tool_results"],
        window_override=config["context.window"],
        summary_model=role_chain(config, "summarise")[0].model,
    )


def build_budget(config: Config, meter: Meter, run: str | None = None, session: str | None = None) -> BudgetGuard:
    """Limits from config, with --budget / --session-budget amounts (dollars or tokens) on top."""
    return BudgetGuard(
        meter,
        run=limits_from(config["budget.run_dollars"], config["budget.run_tokens"], run),
        session=limits_from(config["budget.session_dollars"], config["budget.session_tokens"], session),
        task_budget=config["provider"] == "anthropic" and config["providers.anthropic.task_budget"],
    )


def build_memory(config: Config, root: Path) -> Memory | None:
    return Memory.for_root(root) if config["memory.enabled"] else None


def build_agent(
    config: Config,
    root: Path,
    yolo: bool = False,
    prompt: SystemPrompt | None = None,
    meter: Meter | None = None,
    tracer: Tracer | None = None,
    budget: BudgetGuard | None = None,
    memory: Memory | None = None,
) -> Agent:
    tools = ToolRegistry(
        timeout=config["tools.timeout"],
        max_output_chars=config["tools.max_output_chars"],
    )
    register_builtins(tools, root)
    if memory is not None:
        memory.register(tools)
    if config["mcp.servers"]:
        McpManager(parse_servers(config["mcp.servers"]), root).attach(tools)
    pool = ProviderPool(config, meter, tracer)
    context = build_context_manager(config)
    if context is not None:  # summaries go to the summarise role's models
        context.summary_provider = pool.router("summarise")
    agent = Agent(
        provider=pool.router("main"),
        model=config.model,
        tools=tools,
        system=(prompt or build_system_prompt(root)).render(),
        max_turns=config["max_turns"],
        max_repeats=config["max_repeats"],
        effort=config["effort"],
        show_thinking=config["show_thinking"],
        max_tokens=config["max_tokens"],
        permissions=build_policy(config, yolo),
        context=context,
        budget=budget,
    )
    if config["subagents.enabled"]:
        add_subagents(agent, config, root, pool)
    return agent


def add_subagents(agent: Agent, config: Config, root: Path, pool: ProviderPool) -> None:
    """The task tool, building subagents that share the agent's providers, permission rules and budget."""
    provider = pool.router("subagent")
    model = role_chain(config, "subagent")[0].model

    def make_tools() -> ToolRegistry:
        own = ToolRegistry()
        register_builtins(own, root)
        return read_only_tools(agent.tools, own)

    def make_agent(tools: ToolRegistry) -> Agent:
        context = build_context_manager(config)
        context.summary_provider = pool.router("summarise")
        return Agent(
            provider=provider, model=model, tools=tools, system=subagent_prompt(root),
            max_turns=config["subagents.max_turns"], max_repeats=config["max_repeats"],
            max_tokens=config["max_tokens"], permissions=agent.permissions, context=context,
            budget=SharedBudget(agent.budget) if agent.budget else None,  # type: ignore[arg-type]
        )

    Subagents(make_agent, make_tools, max_parallel=config["subagents.max_parallel"],
              timeout=config["subagents.timeout"]).register(agent.tools)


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

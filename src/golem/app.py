"""Assemble a working agent from configuration. Kept out of the CLI so other UIs can reuse it."""

from __future__ import annotations

from pathlib import Path

from golem.agent import Agent
from golem.builtin_tools import register_builtins
from golem.config import Config
from golem.context import SystemPrompt, build_system_prompt
from golem.credentials import require_api_key
from golem.permissions import PermissionPolicy
from golem.pricing import Meter, MeteredProvider, PriceTable, user_pricing_path
from golem.providers import AnthropicProvider, OpenAIProvider, RetryingProvider, RetryPolicy
from golem.providers.base import Provider
from golem.tools import ToolRegistry



def build_provider(config: Config, meter: Meter | None = None) -> Provider:
    name = config["provider"]
    key = require_api_key(name)
    base_url = config[f"providers.{name}.base_url"]
    inner: Provider
    if name == "anthropic":
        inner = AnthropicProvider(
            api_key=key, base_url=base_url, prompt_caching=config["providers.anthropic.prompt_caching"]
        )
    else:
        inner = OpenAIProvider(api_key=key, base_url=base_url)
    if meter is not None:
        inner = MeteredProvider(inner, meter)  # inside the retries, so every attempt counts
    policy = RetryPolicy(
        max_attempts=config["retry.max_attempts"],
        max_total_wait=config["retry.max_total_wait"],
    )
    return RetryingProvider(inner, policy)


def build_policy(config: Config, yolo: bool = False) -> PermissionPolicy:
    return PermissionPolicy.from_strings(
        allow=config["permissions.allow"],
        ask=config["permissions.ask"],
        deny=config["permissions.deny"],
        yolo=yolo,
    )


def build_meter() -> Meter:
    return Meter(PriceTable.load(user_pricing_path()))


def build_agent(
    config: Config,
    root: Path,
    yolo: bool = False,
    prompt: SystemPrompt | None = None,
    meter: Meter | None = None,
) -> Agent:
    tools = ToolRegistry(
        timeout=config["tools.timeout"],
        max_output_chars=config["tools.max_output_chars"],
    )
    register_builtins(tools, root)
    return Agent(
        provider=build_provider(config, meter),
        model=config.model,
        tools=tools,
        system=(prompt or build_system_prompt(root)).render(),
        max_turns=config["max_turns"],
        max_tokens=config["max_tokens"],
        permissions=build_policy(config, yolo),
    )

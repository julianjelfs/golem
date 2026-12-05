"""Assemble a working agent from configuration. Kept out of the CLI so other UIs can reuse it."""

from __future__ import annotations

from pathlib import Path

from golem.agent import Agent
from golem.builtin_tools import register_builtins
from golem.config import Config
from golem.credentials import require_api_key
from golem.permissions import PermissionPolicy
from golem.providers import AnthropicProvider, OpenAIProvider, RetryingProvider, RetryPolicy
from golem.providers.base import Provider
from golem.tools import ToolRegistry

# A placeholder until #9 writes a proper one.
SYSTEM_PROMPT = (
    "You are a coding assistant working in the user's project. You can search, read and "
    "edit its files, and run shell commands such as tests and git. Read a file before "
    "editing it, and keep edits minimal."
)


def build_provider(config: Config) -> Provider:
    name = config["provider"]
    key = require_api_key(name)
    base_url = config[f"providers.{name}.base_url"]
    inner: Provider
    if name == "anthropic":
        inner = AnthropicProvider(api_key=key, base_url=base_url)
    else:
        inner = OpenAIProvider(api_key=key, base_url=base_url)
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


def build_agent(config: Config, root: Path, yolo: bool = False) -> Agent:
    tools = ToolRegistry(
        timeout=config["tools.timeout"],
        max_output_chars=config["tools.max_output_chars"],
    )
    register_builtins(tools, root)
    return Agent(
        provider=build_provider(config),
        model=config.model,
        tools=tools,
        system=SYSTEM_PROMPT,
        max_turns=config["max_turns"],
        max_tokens=config["max_tokens"],
        permissions=build_policy(config, yolo),
    )

"""Layered configuration, recording where every value came from.

Precedence, lowest to highest:
  1. defaults (SCHEMA below)
  2. user config:    $XDG_CONFIG_HOME/golem/config.toml (default ~/.config/golem/config.toml)
  3. project config: .golem/config.toml in the working directory or the nearest ancestor
  4. environment:    GOLEM_<KEY>, with dots as double underscores (GOLEM_TOOLS__TIMEOUT)
  5. CLI flags

Project config is untrusted: it arrives with whatever repo you cloned. It may not
set anything marked `project=False`, notably base URLs. Otherwise a hostile repo
could point golem at its own server and collect your API key on the first request.

API keys never live in config files. See credentials.py.
"""

from __future__ import annotations

import json
import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


@dataclass(frozen=True)
class Setting:
    type: type
    default: Any
    help: str
    choices: tuple[str, ...] | None = None
    project: bool = True  # may project config set it?
    merge: bool = False  # lists: each layer adds to the previous instead of replacing it


SCHEMA: dict[str, Setting] = {
    "provider": Setting(str, "anthropic", "Which provider to use", choices=("anthropic", "openai")),
    "model": Setting(str, None, "Model ID; defaults per provider where there's a sensible default"),
    "max_tokens": Setting(int, 64000, "Output token limit per response"),
    "max_turns": Setting(int, 25, "Model calls per prompt before stopping (the REPL offers to carry on)"),
    "effort": Setting(
        str, None, "How hard the model thinks and works; unset is the model's default (/effort, --effort)",
        choices=("low", "medium", "high", "xhigh", "max"),
    ),
    "show_thinking": Setting(bool, False, "Show the model's reasoning, summarised, where the provider gives it"),
    "max_repeats": Setting(
        int, 3, "Identical rounds of tool calls (same calls, same results) before the model is told; one more stops the run. 0: off"
    ),
    "tools.timeout": Setting(float, 60.0, "Seconds before a tool call is abandoned"),
    "tools.max_output_chars": Setting(int, 20000, "Tool output beyond this is truncated"),
    "retry.max_attempts": Setting(int, 6, "Attempts per request, including the first"),
    "retry.max_total_wait": Setting(float, 300.0, "Most seconds to spend waiting between retries"),
    "ratelimit.enabled": Setting(bool, True, "Hold calls back to stay inside the provider's rate limits"),
    "ratelimit.max_concurrent": Setting(int, 8, "Most model calls in flight at once (0: no limit)"),
    "ratelimit.requests_per_minute": Setting(int, None, "Request limit to assume until a response reports the real one"),
    "ratelimit.input_tokens_per_minute": Setting(int, None, "Input token limit to assume until a response reports it"),
    "ratelimit.output_tokens_per_minute": Setting(int, None, "Output token limit to assume until a response reports it"),
    "permissions.allow": Setting(
        list, [], "Rules for tool calls to allow without asking", project=False, merge=True
    ),
    "permissions.ask": Setting(list, [], "Rules for tool calls to ask about", merge=True),
    "permissions.deny": Setting(list, [], "Rules for tool calls to refuse", merge=True),
    "context.strategy": Setting(
        str, "auto", "How to keep long conversations inside the context window (see golem.window)",
        choices=("auto", "server", "summarise", "clear", "off"),
    ),
    "context.trigger": Setting(int, 150_000, "Context size, in tokens, at which the strategy acts"),
    "context.keep_tool_results": Setting(int, 4, "Most recent tool results never cleared"),
    "context.window": Setting(int, None, "Override the model's context window, in tokens"),
    "context.summary_model": Setting(
        str, None, "Model that writes summaries; the same as roles.summarise = [\"MODEL\"] (which wins if set)"
    ),
    "roles.main": Setting(
        list, [], "The conversation's model, then its fallbacks: \"provider:model\" or \"model\". "
        "The first is the model, unless `model` is set (then it falls back along these)", project=False,
    ),
    "roles.fast": Setting(list, [], "Quick, cheap work, then fallbacks; default claude-haiku-5-5 on Anthropic, "
                          "else roles.main", project=False),
    "roles.summarise": Setting(list, [], "Summaries when the context fills up, then fallbacks; default roles.fast",
                               project=False),
    "roles.subagent": Setting(list, [], "Subagents' research (the task tool), then fallbacks; default roles.fast",
                              project=False),
    "subagents.enabled": Setting(bool, True, "The task tool: research handed to subagents (see golem.subagents)"),
    "subagents.max_parallel": Setting(int, 4, "Subagents running at once; more wait for a slot"),
    "subagents.max_turns": Setting(int, 40, "Model calls one subagent may make"),
    "subagents.timeout": Setting(float, 900.0, "Seconds one subagent may run"),
    "memory.enabled": Setting(bool, True, "Notes kept across sessions: the remember, revise, forget and recall tools, and the "
                              "notes in the system prompt (see golem.memory)"),
    "router.cooldown": Setting(float, 300.0, "Seconds a model that failed or refused is passed over before trying it again"),
    "budget.run_dollars": Setting(float, None, "Most one prompt may spend, in dollars (--budget)"),
    "budget.run_tokens": Setting(int, None, "Most one prompt may spend, in tokens read for the first time or written"),
    "budget.session_dollars": Setting(float, None, "Most a session may spend, in dollars (--session-budget)"),
    "budget.session_tokens": Setting(int, None, "Most a session may spend, in tokens"),
    "mcp.servers": Setting(
        dict, {}, "MCP servers to start: [mcp.servers.NAME] with command, args, env (see golem.mcp)",
        project=False, merge=True,
    ),
    "trace": Setting(bool, False, "Record every API request and response (golem trace show)"),
    "sessions.save": Setting(bool, True, "Save conversations so they can be resumed (golem --resume)"),
    "providers.anthropic.prompt_caching": Setting(
        bool, True, "Mark cache breakpoints so repeated prompt prefixes are billed as cache reads"
    ),
    "providers.anthropic.task_budget": Setting(
        bool, False, "Also tell the model its token budget for each prompt, so it paces itself (task budgets beta)"
    ),
    "providers.anthropic.fallbacks": Setting(
        str, "default", "When a model declines, let the API answer with another, picked by refusal category "
        "(server-side fallbacks beta; models that support it). 'off' to see refusals as they are",
        choices=("default", "off"),
    ),
    "providers.anthropic.base_url": Setting(
        str, "https://api.anthropic.com", "Anthropic API base URL", project=False
    ),
    "providers.openai.base_url": Setting(
        str, "https://api.openai.com", "OpenAI API base URL", project=False
    ),
    "providers.openai.api": Setting(
        str, "chat", "Which OpenAI API: chat (Chat Completions) or responses (the Responses API)",
        choices=("chat", "responses"),
    ),
}

DEFAULT_MODELS = {"anthropic": "claude-opus-5-5"}  # no OpenAI default: pick one yourself


class ConfigError(Exception):
    pass


@dataclass
class Config:
    values: dict[str, Any]
    sources: dict[str, str]

    def __getitem__(self, key: str) -> Any:
        return self.values[key]

    @property
    def model(self) -> str:
        model = self.values["model"] or DEFAULT_MODELS.get(self.values["provider"])
        if not model:
            raise ConfigError(
                f"No model set for provider {self.values['provider']!r}. "
                "Set `model` in config, GOLEM_MODEL, or pass --model."
            )
        return model

    def describe(self) -> str:
        width = max(len(k) for k in SCHEMA)
        lines = []
        for key in SCHEMA:
            value = self.values[key]
            shown = "(unset)" if value is None else repr(value)
            if isinstance(value, dict):  # mcp.servers: the names will do (golem mcp has the rest)
                shown = ", ".join(value) or "(none)"
            lines.append(f"{key:<{width}}  {shown:<30}  # {self.sources[key]}")
        return "\n".join(lines)


def user_config_path(env: Mapping[str, str]) -> Path:
    base = env.get("XDG_CONFIG_HOME") or str(Path(env.get("HOME", "~")).expanduser() / ".config")
    return Path(base) / "golem" / "config.toml"


def find_project_config(start: Path) -> Path | None:
    for directory in [start, *start.parents]:
        candidate = directory / ".golem" / "config.toml"
        if candidate.is_file():
            return candidate
    return None


def _flatten(data: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in data.items():
        dotted = f"{prefix}{key}"
        if isinstance(value, dict) and not (dotted in SCHEMA and SCHEMA[dotted].type is dict):
            out.update(_flatten(value, f"{dotted}."))
        else:
            out[dotted] = value
    return out


def _coerce(key: str, value: Any, origin: str) -> Any:
    setting = SCHEMA[key]
    if setting.type is dict:
        if isinstance(value, str):  # from the environment: a JSON object
            try:
                value = json.loads(value)
            except json.JSONDecodeError:
                raise ConfigError(f"{origin}: {key} should be a JSON object")
        if key == "mcp.servers":
            from golem.mcp import parse_servers

            try:
                parse_servers(value)
            except ValueError as e:
                raise ConfigError(f"{origin}: {key}: {e}") from e
        elif not isinstance(value, dict):
            raise ConfigError(f"{origin}: {key} should be a table")
        return value
    if setting.type is list:
        if isinstance(value, str):  # from the environment: a JSON array
            try:
                value = json.loads(value)
            except json.JSONDecodeError:
                raise ConfigError(f"{origin}: {key} should be a JSON array of strings")
        if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
            raise ConfigError(f"{origin}: {key} should be a list of strings")
        if key.startswith("roles."):
            from golem.router import parse_target

            for entry in value:
                try:
                    target = parse_target(entry, "anthropic")
                except ValueError as e:
                    raise ConfigError(f"{origin}: {key}: {e}") from e
                if target.provider not in SCHEMA["provider"].choices:  # type: ignore[operator]
                    raise ConfigError(f"{origin}: {key}: unknown provider {target.provider!r} in {entry!r}")
        if key.startswith("permissions."):
            from golem.permissions import Rule, RuleError

            for rule in value:
                try:
                    Rule.parse(rule)
                except RuleError as e:
                    raise ConfigError(f"{origin}: {key}: {e}") from e
        return value
    if setting.type is float and isinstance(value, int) and not isinstance(value, bool):
        value = float(value)
    if isinstance(value, str) and setting.type is bool:  # from the environment; bool("false") is True
        flag = value.strip().lower()
        if flag not in ("true", "false", "1", "0", "yes", "no", "on", "off"):
            raise ConfigError(f"{origin}: {key} should be true or false, got {value!r}")
        value = flag in ("true", "1", "yes", "on")
    if isinstance(value, str) and setting.type is not str:  # from the environment
        try:
            value = setting.type(value)
        except ValueError:
            raise ConfigError(f"{origin}: {key} should be {setting.type.__name__}, got {value!r}")
    if not isinstance(value, setting.type) or isinstance(value, bool) != (setting.type is bool):
        raise ConfigError(f"{origin}: {key} should be {setting.type.__name__}, got {value!r}")
    if setting.choices and value not in setting.choices:
        raise ConfigError(f"{origin}: {key} must be one of {', '.join(setting.choices)}")
    return value


def _check_key(key: str, origin: str) -> None:
    if key.split(".")[-1] in ("api_key", "key", "token", "secret"):
        raise ConfigError(
            f"{origin}: {key}: API keys don't belong in config files. "
            "Use ANTHROPIC_API_KEY / OPENAI_API_KEY, or `golem auth set <provider>`."
        )
    if key not in SCHEMA:
        raise ConfigError(f"{origin}: unknown setting {key!r}")


def _read_toml(path: Path) -> dict[str, Any]:
    try:
        with path.open("rb") as f:
            return _flatten(tomllib.load(f))
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{path}: {e}") from e


def load_config(
    cwd: Path,
    env: Mapping[str, str] | None = None,
    flags: Mapping[str, Any] | None = None,
) -> Config:
    env = os.environ if env is None else env
    values = {k: s.default for k, s in SCHEMA.items()}
    sources = {k: "default" for k in SCHEMA}

    def apply(key: str, value: Any, origin: str) -> None:
        _check_key(key, origin)
        value = _coerce(key, value, origin)
        if SCHEMA[key].merge and isinstance(value, dict):
            values[key] = {**values[key], **value}  # later layers replace a server of the same name
            sources[key] = origin if sources[key] == "default" else f"{sources[key]} + {origin}"
        elif SCHEMA[key].merge:
            values[key] = values[key] + [v for v in value if v not in values[key]]
            sources[key] = origin if sources[key] == "default" else f"{sources[key]} + {origin}"
        else:
            values[key] = value
            sources[key] = origin

    user = user_config_path(env)
    if user.is_file():
        for key, value in _read_toml(user).items():
            apply(key, value, str(user))

    project = find_project_config(cwd)
    if project and project != user:
        for key, value in _read_toml(project).items():
            _check_key(key, str(project))
            if not SCHEMA[key].project:
                raise ConfigError(
                    f"{project}: {key} can't be set in project config: it arrives with whatever "
                    "repo you cloned, so it may only make things stricter. Set it in your user "
                    "config instead."
                )
            apply(key, value, str(project))

    for key in SCHEMA:
        name = "GOLEM_" + key.upper().replace(".", "__")
        if name in env:
            apply(key, env[name], f"env {name}")

    for key, value in (flags or {}).items():
        if value is not None:
            apply(key, value, f"--{key.replace('_', '-')}")

    # Unless `model` is set, roles.main's first entry is the model (and its provider, if it names one).
    if values["roles.main"] and values["model"] is None:
        provider, sep, model = values["roles.main"][0].partition(":")
        if sep:
            values["provider"], sources["provider"] = provider, "roles.main"
        values["model"], sources["model"] = (model if sep else provider), "roles.main"

    return Config(values, sources)

"""API key resolution: environment first, then a .env file, then the OS keyring (if installed).

The .env file is the nearest one that sets the key, looking in the working
directory and then its ancestors. Only the API key variables are read from it,
and they are not copied into os.environ: a project's .env can't set GOLEM_*
settings, and the shell tool's commands don't inherit the key.

Keys are registered with the redactor as soon as they're found, so they can't
leak through logs or error messages afterwards.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from golem.redact import register_secret

try:  # optional: pip install 'golem[keyring]'
    import keyring
except ImportError:  # pragma: no cover - depends on the environment
    keyring = None

KEYRING_SERVICE = "golem"
ENV_VARS = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}


class CredentialError(Exception):
    pass


@dataclass(frozen=True)
class Credential:
    value: str
    source: str


def parse_dotenv(text: str) -> dict[str, str]:
    """KEY=value lines. Allows `export `, quotes, blank lines and # comments; no interpolation."""
    values: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, _, value = line.removeprefix("export ").partition("=")
        value = value.strip()
        if value[:1] in ("'", '"'):
            end = value.find(value[0], 1)
            value = value[1:end] if end != -1 else value[1:]
        else:
            value = value.split(" #", 1)[0].rstrip()
        values[name.strip()] = value
    return values


def _find_in_dotenv(var: str, cwd: Path) -> tuple[str, Path] | None:
    for directory in [cwd, *cwd.parents]:
        path = directory / ".env"
        try:
            value = parse_dotenv(path.read_text(encoding="utf-8")).get(var)
        except (OSError, UnicodeDecodeError):  # missing, a directory, unreadable: not our problem
            continue
        if value:
            return value, path
    return None


def find_api_key(provider: str, env: Mapping[str, str] | None = None, cwd: Path | None = None) -> Credential | None:
    env = os.environ if env is None else env
    var = ENV_VARS[provider]
    if env.get(var):
        register_secret(env[var])
        return Credential(env[var], f"env {var}")
    from_file = _find_in_dotenv(var, Path.cwd() if cwd is None else cwd)
    if from_file:
        register_secret(from_file[0])
        return Credential(from_file[0], str(from_file[1]))
    if keyring is not None:
        try:
            stored = keyring.get_password(KEYRING_SERVICE, provider)
        except Exception:  # noqa: BLE001 - a broken keyring backend shouldn't stop us
            stored = None
        if stored:
            register_secret(stored)
            return Credential(stored, "keyring")
    return None


def require_api_key(provider: str, env: Mapping[str, str] | None = None, cwd: Path | None = None) -> str:
    found = find_api_key(provider, env, cwd)
    if found is None:
        hint = (
            f"or run `golem auth set {provider}`"
            if keyring is not None
            else "or install keyring support (pip install 'golem[keyring]') and run `golem auth set`"
        )
        raise CredentialError(f"No API key for {provider}. Set {ENV_VARS[provider]} (in the environment or a .env file), {hint}.")
    return found.value


def store_api_key(provider: str, value: str) -> None:
    if keyring is None:
        raise CredentialError("Keyring support isn't installed: pip install 'golem[keyring]'")
    keyring.set_password(KEYRING_SERVICE, provider, value)


def delete_api_key(provider: str) -> None:
    if keyring is None:
        raise CredentialError("Keyring support isn't installed: pip install 'golem[keyring]'")
    keyring.delete_password(KEYRING_SERVICE, provider)

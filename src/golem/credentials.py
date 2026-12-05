"""API key resolution: environment first, then the OS keyring (if installed).

Keys are registered with the redactor as soon as they're found, so they can't
leak through logs or error messages afterwards.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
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


def find_api_key(provider: str, env: Mapping[str, str] | None = None) -> Credential | None:
    env = os.environ if env is None else env
    var = ENV_VARS[provider]
    if env.get(var):
        register_secret(env[var])
        return Credential(env[var], f"env {var}")
    if keyring is not None:
        try:
            stored = keyring.get_password(KEYRING_SERVICE, provider)
        except Exception:  # noqa: BLE001 - a broken keyring backend shouldn't stop us
            stored = None
        if stored:
            register_secret(stored)
            return Credential(stored, "keyring")
    return None


def require_api_key(provider: str, env: Mapping[str, str] | None = None) -> str:
    found = find_api_key(provider, env)
    if found is None:
        hint = (
            f"or run `golem auth set {provider}`"
            if keyring is not None
            else "or install keyring support (pip install 'golem[keyring]') and run `golem auth set`"
        )
        raise CredentialError(f"No API key for {provider}. Set {ENV_VARS[provider]}, {hint}.")
    return found.value


def store_api_key(provider: str, value: str) -> None:
    if keyring is None:
        raise CredentialError("Keyring support isn't installed: pip install 'golem[keyring]'")
    keyring.set_password(KEYRING_SERVICE, provider, value)


def delete_api_key(provider: str) -> None:
    if keyring is None:
        raise CredentialError("Keyring support isn't installed: pip install 'golem[keyring]'")
    keyring.delete_password(KEYRING_SERVICE, provider)

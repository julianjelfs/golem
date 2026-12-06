"""MCP server settings: [mcp.servers.NAME] in user config, checked."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

from golem.mcp.errors import McpError

SAFE_ENV = ("HOME", "LOGNAME", "PATH", "SHELL", "TERM", "USER", "LANG", "LC_ALL", "LC_CTYPE", "TMPDIR",
            "SYSTEMROOT", "APPDATA", "LOCALAPPDATA", "USERPROFILE", "PROGRAMFILES", "TEMP", "TMP",
            # How to reach the network (npx fetching a server, a server calling its API): not secrets
            # for any one service, and without them nothing behind a proxy starts.
            "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "no_proxy",
            "SSL_CERT_FILE", "SSL_CERT_DIR", "NODE_EXTRA_CA_CERTS", "REQUESTS_CA_BUNDLE")
SECRET_NAME = re.compile(r"KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL|AUTH", re.I)
REFERENCE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
NAME = re.compile(r"^[A-Za-z0-9-]+(_[A-Za-z0-9-]+)*$")  # no "__": that separates server from tool
LOOPBACK = {"localhost", "127.0.0.1", "::1"}


@dataclass(frozen=True)
class ServerConfig:
    name: str
    command: str | None = None  # stdio: the program to run...
    args: tuple[str, ...] = ()
    env: tuple[tuple[str, str], ...] = ()
    cwd: str | None = None
    url: str | None = None  # ...or Streamable HTTP: the endpoint
    headers: tuple[tuple[str, str], ...] = ()
    oauth: bool = True  # log in when the server asks (401), unless headers carry the credentials
    client_id: str | None = None  # a pre-registered OAuth client, for servers without dynamic registration
    client_secret: str | None = None  # must be a ${VAR} reference
    scopes: tuple[str, ...] = ()  # to ask for, if the server doesn't say
    callback_port: int | None = None  # for a client registered with a fixed redirect URI
    timeout: float | None = None  # per tool call; unset: tools.timeout
    startup_timeout: float = 60.0  # npx may have a package to download first
    read_only_hints: bool = False  # believe the server when it says a tool only reads
    enabled: bool = True

    @property
    def remote(self) -> bool:
        return self.url is not None


_COMMON = {"timeout": (int, float), "startup_timeout": (int, float), "read_only_hints": bool, "enabled": bool}
_STDIO = {"command": str, "args": list, "env": dict, "cwd": str}
_HTTP = {"url": str, "headers": dict, "oauth": bool, "client_id": str, "client_secret": str, "scopes": list,
         "callback_port": int}


def _secret_ok(name: str, value: str) -> bool:
    """A value whose name looks like a secret must come from the environment."""
    return not SECRET_NAME.search(name) or REFERENCE.search(value) is not None


def parse_servers(data: Any) -> list[ServerConfig]:
    """mcp.servers from config, checked. Raises ValueError with what's wrong."""
    if not isinstance(data, dict):
        raise ValueError("should be a table of servers: [mcp.servers.NAME]")
    return [_parse(name, spec) for name, spec in data.items()]


def _parse(name: str, spec: Any) -> ServerConfig:
    where = f"server {name!r}"
    if not NAME.match(name):
        raise ValueError(f"{where}: names are letters, digits, - and single _")
    if not isinstance(spec, dict) or ("command" in spec) == ("url" in spec):
        raise ValueError(f"{where}: needs either a command (a local server) or a url (a remote one)")
    fields = {**_COMMON, **(_HTTP if "url" in spec else _STDIO)}
    for key, value in spec.items():
        if key not in fields:
            other = "a local" if key in _STDIO else "a remote" if key in _HTTP else None
            hint = f" ({key} is for {other} server)" if other else f" (known: {', '.join(fields)})"
            raise ValueError(f"{where}: unknown setting {key!r}{hint}")
        if not isinstance(value, fields[key]) or (isinstance(value, bool) and fields[key] is not bool):
            raise ValueError(f"{where}: {key} has the wrong type")
    for key in ("args", "scopes"):
        if not all(isinstance(a, str) for a in spec.get(key, [])):
            raise ValueError(f"{where}: {key} should be strings")
    for key in ("env", "headers"):
        for var, value in spec.get(key, {}).items():
            if not isinstance(value, str):
                raise ValueError(f"{where}: {key} {var} should be a string")
            if not _secret_ok(var, value):
                raise ValueError(f"{where}: {key} {var} looks like a secret: refer to an environment variable "
                                 f"(\"${{MY_VAR}}\") rather than putting it in a config file")
    if "client_secret" in spec and not REFERENCE.fullmatch(spec["client_secret"].strip()):
        raise ValueError(f"{where}: client_secret must be a reference to an environment variable: \"${{MY_VAR}}\"")
    if "url" in spec:
        parts = urlsplit(spec["url"])
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError(f"{where}: url should be an http(s) URL")
        if parts.scheme == "http" and parts.hostname not in LOOPBACK:
            raise ValueError(f"{where}: url must be https (plain http only for localhost): "
                             "tokens and tool results would cross the network in the clear")
    return ServerConfig(
        name, spec.get("command"), tuple(spec.get("args", [])), tuple(spec.get("env", {}).items()), spec.get("cwd"),
        spec.get("url"), tuple(spec.get("headers", {}).items()), spec.get("oauth", True), spec.get("client_id"),
        spec.get("client_secret"), tuple(spec.get("scopes", [])), spec.get("callback_port"),
        float(spec["timeout"]) if "timeout" in spec else None, float(spec.get("startup_timeout", 60.0)),
        spec.get("read_only_hints", False), spec.get("enabled", True))


def expand(name: str, what: str, value: str, environ: Any) -> str:
    def sub(m: re.Match) -> str:
        if m.group(1) not in environ:
            raise McpError(f"{name}: {what} refers to ${{{m.group(1)}}}, which isn't set")
        return environ[m.group(1)]

    return REFERENCE.sub(sub, value)


def server_env(config: ServerConfig, environ: Any = os.environ) -> dict[str, str]:
    """What a local server runs with: the basics, plus its own env. Not golem's API keys."""
    env = {k: environ[k] for k in SAFE_ENV if k in environ}
    for var, value in config.env:
        env[var] = expand(config.name, f"env {var}", value, environ)
    return env


def server_headers(config: ServerConfig, environ: Any = os.environ) -> dict[str, str]:
    return {k: expand(config.name, f"header {k}", v, environ) for k, v in config.headers}

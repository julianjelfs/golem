"""What goes wrong talking to an MCP server."""

from __future__ import annotations

SESSION_EXPIRED = -32001  # ours: an HTTP server forgot our session (404), so start a new one


class McpError(Exception):
    def __init__(self, message: str, code: int | None = None):
        super().__init__(message)
        self.code = code


class McpAuthRequired(McpError):
    """The server wants credentials we don't have, or more than we have: someone must log in."""

    def __init__(self, server: str, why: str = "", scope: str | None = None):
        detail = f" ({why})" if why else ""
        super().__init__(f"{server} needs you to log in{detail}: golem mcp login {server}, or /mcp login {server}")
        self.server = server
        self.scope = scope

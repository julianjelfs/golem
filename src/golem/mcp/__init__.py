"""MCP client: other people's tools, resources and prompts, by hand.

Local servers are programs golem starts and talks to over stdin and stdout;
remote ones are a URL, spoken to over Streamable HTTP, logging in with OAuth
where they ask. In user config:

    [mcp.servers.filesystem]
    command = "npx"
    args = ["-y", "@modelcontextprotocol/server-filesystem", "/home/me/notes"]
    read_only_hints = true

    [mcp.servers.linear]
    url = "https://mcp.linear.app/mcp"     # then: golem mcp login linear

    [mcp.servers.github]
    command = "github-mcp-server"
    args = ["stdio"]
    env = { GITHUB_PERSONAL_ACCESS_TOKEN = "${GITHUB_TOKEN}" }   # from golem's environment

The parts:

    config.py   [mcp.servers.NAME], checked; what a local server's environment holds
    jsonrpc.py  JSON-RPC 2.0 over any transport; the stdio transport
    http.py     the Streamable HTTP transport: POST, SSE, sessions, resuming
    oauth.py    logging in: discovery, registration, PKCE, tokens
    client.py   a server's lifecycle; its tools, resources and prompts

Tools ask before running unless allowed by a rule (`mcp__filesystem__read_*`),
or the server says a tool is read-only and you've said to believe it
(`read_only_hints = true`). Rule patterns match the arguments as compact JSON:
`mcp__filesystem__write_file(*"path":"/tmp/*)`.

Servers start at the first prompt, not before, so `golem config` and friends
don't launch anything; one that won't start is reported and left out, and one
that needs a login says so. If a local server dies, the call in flight fails (it
may have done something, so it isn't retried) and the next call starts it
again, up to MAX_RESTARTS times in RESTART_WINDOW. At exit: close its stdin, then
SIGTERM, then SIGKILL, as the spec asks; a remote session is ended with DELETE.

Local servers get a minimal environment (PATH, HOME and the like) plus what
their `env` adds: not golem's whole environment, which holds your API keys.
Values naming a secret (KEY, TOKEN, SECRET, PASSWORD, AUTH) must be `${VAR}`
references, for the same reason keys don't go in config files; likewise
headers for remote servers.

Only from user config: project config arrives with whatever repo you cloned,
and a server is a program golem would run, or somewhere it would send your
prompts' contents.
"""

from golem.mcp.client import (
    CLIENT_INFO,
    MAX_RESTARTS,
    PROTOCOL_VERSIONS,
    RESTART_WINDOW,
    McpManager,
    McpServer,
    McpTool,
    list_servers,
    make_tool,
    resource_text,
    result_text,
    tool_name,
)
from golem.mcp.config import ServerConfig, parse_servers, server_env
from golem.mcp.errors import McpAuthRequired, McpError
from golem.mcp.jsonrpc import STOP_GRACE, Connection, StdioTransport

__all__ = [
    "CLIENT_INFO", "MAX_RESTARTS", "PROTOCOL_VERSIONS", "RESTART_WINDOW", "STOP_GRACE", "Connection", "McpAuthRequired",
    "McpError", "McpManager", "McpServer", "McpTool", "ServerConfig", "StdioTransport", "list_servers", "make_tool",
    "parse_servers", "resource_text", "result_text", "server_env", "tool_name",
]

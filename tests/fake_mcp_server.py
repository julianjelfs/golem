"""A small MCP server over stdio, for tests: does whatever its tools are told to.

Every message it receives is appended, as JSON, to the file named by
FAKE_MCP_LOG (if set), so tests can see what the client sent.

    --version V      answer initialize with protocol version V
    --no-tools       don't offer the tools capability
    --exit-at-start  exit before answering anything
"""

import json
import os
import sys
import threading
import time

VERSION = "2025-11-25"
LOG = os.environ.get("FAKE_MCP_LOG")
write_lock = threading.Lock()
cancelled: set = set()
pending_from_client: dict = {}

TOOLS = [
    {"name": "echo", "description": "Say it back.", "annotations": {"readOnlyHint": True},
     "inputSchema": {"$schema": "https://json-schema.org/draft/2020-12/schema", "type": "object",
                     "properties": {"text": {"type": "string"}}, "required": ["text"]}},
    {"name": "add", "description": "Add two numbers; structured output only.",
     "inputSchema": {"type": "object", "properties": {"a": {"type": "number"}, "b": {"type": "number"}}}},
    {"name": "fail", "description": "Always fails.", "inputSchema": {"type": "object"}},
    {"name": "slow", "description": "Sleeps, unless cancelled.",
     "inputSchema": {"type": "object", "properties": {"seconds": {"type": "number"}}}},
    {"name": "crash", "description": "Exits the server.", "inputSchema": {"type": "object"}},
    {"name": "grow", "description": "Adds a tool, and says so.", "inputSchema": {"type": "object"}},
    {"name": "ping_me", "description": "Pings the client before answering.", "inputSchema": {"type": "object"}},
    {"name": "env", "description": "Reports an environment variable.",
     "inputSchema": {"type": "object", "properties": {"name": {"type": "string"}}}},
    {"name": "picture", "description": "Returns an image and a link.", "inputSchema": {"type": "object"}},
]


def send(message):
    with write_lock:
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", **message}) + "\n")
        sys.stdout.flush()


def log(message):
    if LOG:
        with open(LOG, "a") as f:
            f.write(json.dumps(message) + "\n")


def text(t, error=False):
    return {"content": [{"type": "text", "text": t}], "isError": error}


def call(rid, name, args):
    match name:
        case "echo":
            result = text(args["text"])
        case "add":
            result = {"content": [], "structuredContent": {"sum": args["a"] + args["b"]}}
        case "fail":
            result = text("it went wrong", error=True)
        case "slow":
            end = time.monotonic() + args.get("seconds", 30)
            while time.monotonic() < end:
                if rid in cancelled:
                    return  # the spec: don't answer a cancelled request
                time.sleep(0.01)
            result = text("finished")
        case "crash":
            sys.stderr.write("about to crash\n")
            sys.stderr.flush()
            os._exit(3)
        case "grow":
            if not any(t["name"] == "new_tool" for t in TOOLS):
                TOOLS.append({"name": "new_tool", "description": "New.", "inputSchema": {"type": "object"}})
            send({"method": "notifications/tools/list_changed"})
            result = text("grown")
        case "ping_me":
            event = threading.Event()
            pending_from_client["p1"] = event
            send({"id": "p1", "method": "ping"})
            ok = event.wait(5)
            result = text("pong received" if ok else "no pong")
        case "env":
            result = text(os.environ.get(args["name"], "(unset)"))
        case "picture":
            result = {"content": [{"type": "image", "data": "aGVsbG8=", "mimeType": "image/png"},
                                  {"type": "resource_link", "uri": "file:///x.txt", "name": "x.txt"}]}
        case _:
            send({"id": rid, "error": {"code": -32602, "message": f"Unknown tool: {name}"}})
            return
    send({"id": rid, "result": result})


def main():
    args = sys.argv[1:]
    version = args[args.index("--version") + 1] if "--version" in args else VERSION
    if "--exit-at-start" in args:
        sys.stderr.write("cannot start: misconfigured\n")
        sys.exit(1)
    for line in sys.stdin:
        message = json.loads(line)
        log(message)
        method, rid = message.get("method"), message.get("id")
        if method is None:  # a response to our ping
            if (event := pending_from_client.get(rid)) is not None:
                event.set()
        elif method == "initialize":
            capabilities = {} if "--no-tools" in args else {"tools": {"listChanged": True}}
            send({"id": rid, "result": {"protocolVersion": version, "capabilities": capabilities,
                                        "serverInfo": {"name": "fake", "version": "1.0"}}})
        elif method == "tools/list":
            # Two to a page, to make the client follow nextCursor.
            start = int((message.get("params") or {}).get("cursor") or 0)
            page = {"tools": TOOLS[start:start + 2]}
            if start + 2 < len(TOOLS):
                page["nextCursor"] = str(start + 2)
            send({"id": rid, "result": page})
        elif method == "tools/call":
            p = message["params"]
            threading.Thread(target=call, args=(rid, p["name"], p.get("arguments") or {}), daemon=True).start()
        elif method == "notifications/cancelled":
            cancelled.add(message["params"]["requestId"])
        elif rid is not None:
            send({"id": rid, "error": {"code": -32601, "message": f"Method not found: {method}"}})


if __name__ == "__main__":
    main()

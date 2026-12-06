"""The web UI: who may connect, and driving a session from a browser."""

import asyncio
import re

import pytest

pytest.importorskip("starlette")
pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")  # starlette's TestClient on httpx
from starlette.testclient import TestClient  # noqa: E402
from starlette.websockets import WebSocketDisconnect  # noqa: E402

from golem import (  # noqa: E402
    Agent,
    Message,
    Response,
    StopReason,
    Text,
    ToolCall,
    ToolRegistry,
    Usage,
)
from golem.conversation import Conversation  # noqa: E402
from golem.providers import ScriptedProvider  # noqa: E402
from golem.ui.web import COOKIE, WebSession, create_app, markdown_html  # noqa: E402

PORT = 8123
TOKEN = "t0k3n-for-tests-only"
HOST = f"127.0.0.1:{PORT}"
ORIGIN = f"http://{HOST}"


def resp(blocks, stop=StopReason.END_TURN):
    return Response(Message("assistant", blocks), stop, Usage(10, 5), "m")


def make(responses, tools=None, conversation=None, **kwargs):
    agent = Agent(ScriptedProvider(responses), "m", tools or ToolRegistry(), **kwargs)
    session = WebSession(agent, conversation or Conversation(), title="golem · test", session_id="s1")
    client = TestClient(create_app(session, TOKEN, PORT), base_url=f"http://127.0.0.1:{PORT}")
    return session, client


def connect(client, **kwargs):
    # TestClient's websockets say Host: testserver whatever the base_url, which golem rightly refuses.
    headers = {"host": HOST, "origin": ORIGIN, **kwargs.pop("headers", {})}
    return client.websocket_connect(f"/ws?token={TOKEN}", headers=headers, **kwargs)


def until(ws, kind, seen=None):
    """Read messages up to and including the first of this type."""
    seen = [] if seen is None else seen
    while True:
        message = ws.receive_json()
        seen.append(message)
        if message["type"] == kind:
            return message


# --- who may connect --------------------------------------------------------------------------------


def test_the_page_needs_the_token():
    _, client = make([])
    assert client.get("/").status_code == 403
    assert client.get("/?token=wrong").status_code == 403
    page = client.get(f"/?token={TOKEN}")
    assert page.status_code == 200
    # Swapped for a cookie, which then works alone (a reload, after the page drops the token from the URL).
    cookie = page.headers["set-cookie"]
    assert f"{COOKIE}={TOKEN}" in cookie and "HttpOnly" in cookie and "SameSite=strict" in cookie
    assert client.get("/").status_code == 200


def test_the_page_is_locked_down():
    _, client = make([])
    page = client.get(f"/?token={TOKEN}")
    csp = page.headers["content-security-policy"]
    nonce = re.search(r"'nonce-([^']+)'", csp).group(1)
    assert f'<script nonce="{nonce}">' in page.text and f'<style nonce="{nonce}">' in page.text
    assert "frame-ancestors 'none'" in csp and "default-src 'none'" in csp
    assert f"connect-src ws://127.0.0.1:{PORT} ws://localhost:{PORT}" in csp
    assert page.headers["x-frame-options"] == "DENY"
    assert page.headers["referrer-policy"] == "no-referrer"
    assert page.headers["cache-control"] == "no-store"


def test_dns_rebinding_is_refused():
    """evil.example resolving to 127.0.0.1: the browser sends Host: evil.example, token or not."""
    _, client = make([])
    assert client.get(f"/?token={TOKEN}", headers={"host": f"evil.example:{PORT}"}).status_code == 403
    assert client.get(f"/?token={TOKEN}", headers={"host": f"localhost:{PORT}"}).status_code == 200


@pytest.mark.parametrize("headers, query", [
    ({}, f"?token={TOKEN}"),                                            # no Origin: not a browser page of ours
    ({"origin": "https://evil.example"}, f"?token={TOKEN}"),          # another site, even with the token
    ({"origin": f"http://127.0.0.1:{PORT + 1}"}, f"?token={TOKEN}"),  # another local port is another origin
    ({"origin": ORIGIN}, ""),                                            # ours, but no token
    ({"origin": ORIGIN}, "?token=wrong"),
])
def test_unauthorised_websockets_are_refused(headers, query):
    session, client = make([])
    with pytest.raises(WebSocketDisconnect) as e:
        with client.websocket_connect(f"/ws{query}", headers={"host": HOST, **headers}):
            pass
    assert e.value.code == 1008
    assert session._send is None


def test_a_cross_origin_page_with_the_cookie_is_still_refused():
    _, client = make([])
    cookie = client.get(f"/?token={TOKEN}").headers["set-cookie"].split(";")[0]
    # (TestClient's websockets don't use its cookie jar: send the cookie as a browser would.)
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws", headers={"host": HOST, "origin": "https://evil.example", "cookie": cookie}):
            pass
    with client.websocket_connect("/ws", headers={"host": HOST, "origin": ORIGIN, "cookie": cookie}) as ws:
        assert ws.receive_json()["type"] == "hello"  # the cookie alone, from our own page


def test_other_paths_are_not_found():
    _, client = make([])
    assert client.get(f"/static/../../etc/passwd?token={TOKEN}").status_code == 404


# --- driving a session ------------------------------------------------------------------------------


def writer(tmp_path):
    tools = ToolRegistry()

    @tools.tool(mutating=True, subject=lambda args: args["path"])
    def write_file(path: str, text: str) -> str:
        """Write a file."""
        (tmp_path / path).write_text(text)
        return f"wrote {path}"

    return tools


def test_done_when_a_session_is_driven_from_the_browser_with_approvals(tmp_path):
    session, client = make([
        resp([Text("I'll write it."), ToolCall("c1", "write_file", {"path": "a.txt", "text": "hello"})], StopReason.TOOL_USE),
        resp([Text("Done: **a.txt** says hello.")]),
    ], tools=writer(tmp_path))
    with connect(client) as ws:
        hello = ws.receive_json()
        assert (hello["type"], hello["model"], hello["session"], hello["busy"]) == ("hello", "m", "s1", False)
        ws.send_json({"type": "prompt", "text": "write hello to a.txt"})
        seen = []
        approval = until(ws, "approval", seen)
        assert not (tmp_path / "a.txt").exists()  # nothing runs before the answer
        assert approval["tool"] == "write_file" and approval["exact"] == "write_file(a.txt)"
        assert approval["reason"] == "changes things"
        ws.send_json({"type": "answer", "id": approval["id"], "answer": "once"})
        done = until(ws, "done", seen)
        until(ws, "idle", seen)
    kinds = [m["type"] for m in seen]
    assert kinds[:2] == ["user", "busy"]
    assert kinds.index("approval") < kinds.index("answered") < kinds.index("tool") < kinds.index("tool_done")
    assert (tmp_path / "a.txt").read_text() == "hello"
    final = [m for m in seen if m["type"] == "text_done"][-1]
    assert final["html"] == "<p>Done: <strong>a.txt</strong> says hello.</p>\n"
    assert "2 model calls" in done["summary"]


def test_declining_in_the_browser_tells_the_model_why(tmp_path):
    session, client = make([
        resp([ToolCall("c1", "write_file", {"path": "a.txt", "text": "x"})], StopReason.TOOL_USE),
        resp([Text("Understood.")]),
    ], tools=writer(tmp_path))
    with connect(client) as ws:
        ws.receive_json()
        ws.send_json({"type": "prompt", "text": "go"})
        approval = until(ws, "approval")
        ws.send_json({"type": "answer", "id": approval["id"], "answer": "deny", "reason": "use b.txt instead"})
        denied = until(ws, "tool_denied")
        until(ws, "idle")
    assert "use b.txt instead" in denied["reason"]
    assert not (tmp_path / "a.txt").exists()
    result = session.agent.provider.requests[1].messages[-1].content[0]
    assert result.is_error and "use b.txt instead" in result.content


def test_always_means_always_for_the_session(tmp_path):
    session, client = make([
        resp([ToolCall("c1", "write_file", {"path": "a.txt", "text": "1"})], StopReason.TOOL_USE),
        resp([ToolCall("c2", "write_file", {"path": "b.txt", "text": "2"})], StopReason.TOOL_USE),
        resp([Text("Both written.")]),
    ], tools=writer(tmp_path))
    with connect(client) as ws:
        ws.receive_json()
        ws.send_json({"type": "prompt", "text": "go"})
        approval = until(ws, "approval")
        ws.send_json({"type": "answer", "id": approval["id"], "answer": "always_tool"})
        seen = []
        until(ws, "idle", seen)
    assert "approval" not in [m["type"] for m in seen]
    assert (tmp_path / "b.txt").read_text() == "2"


def test_cancelling_from_the_browser():
    class Hangs(ScriptedProvider):
        async def stream(self, request):
            self.requests.append(request)
            yield __import__("golem").messages.TextDelta(0, "Thinking about it")
            await asyncio.sleep(30)

    agent = Agent(Hangs([]), "m")
    session = WebSession(agent, Conversation())
    client = TestClient(create_app(session, TOKEN, PORT), base_url=f"http://127.0.0.1:{PORT}")
    with connect(client) as ws:
        ws.receive_json()
        ws.send_json({"type": "prompt", "text": "think hard"})
        until(ws, "text")
        ws.send_json({"type": "cancel"})
        seen = []
        until(ws, "idle", seen)
    assert {"type": "notice", "style": "yellow", "text": "[cancelled]"} in seen
    assert not session.busy
    assert "interrupted" in session.conversation.messages[-1].text.lower()  # repaired, as in the REPL


def test_asking_whether_to_carry_on_after_max_turns(tmp_path):
    loop = [resp([ToolCall(f"c{i}", "write_file", {"path": f"{i}.txt", "text": "x"})], StopReason.TOOL_USE) for i in range(3)]
    session, client = make(loop, tools=writer(tmp_path), max_turns=1)
    session.agent.permissions.yolo = True
    with connect(client) as ws:
        ws.receive_json()
        ws.send_json({"type": "prompt", "text": "go"})
        question = until(ws, "confirm")
        assert "max_turns" in question["question"]
        ws.send_json({"type": "answer", "id": question["id"], "answer": "yes"})
        question = until(ws, "confirm")
        ws.send_json({"type": "answer", "id": question["id"], "answer": "no"})
        until(ws, "idle")
    assert len(session.agent.provider.requests) == 2


def test_a_refused_prompt_is_taken_back():
    session, client = make([resp([Text("No.")], StopReason.REFUSAL)])
    with connect(client) as ws:
        ws.receive_json()
        ws.send_json({"type": "prompt", "text": "something bad"})
        seen = []
        until(ws, "idle", seen)
    assert any(m["type"] == "notice" and "taken out of the conversation" in m["text"] for m in seen)
    assert session.conversation.messages == []


def test_a_reload_gets_the_history_and_any_question_still_waiting(tmp_path):
    conversation = Conversation([Message.user("earlier"), Message("assistant", [Text("Earlier *reply*.")])])
    session, client = make([
        resp([ToolCall("c1", "write_file", {"path": "a.txt", "text": "x"})], StopReason.TOOL_USE),
        resp([Text("ok")]),
    ], tools=writer(tmp_path), conversation=conversation)
    # One event loop for both connections, as under uvicorn (TestClient otherwise gives each its own).
    with client, connect(client) as first:
        first.receive_json()
        first.send_json({"type": "prompt", "text": "now"})
        approval = until(first, "approval")
        with connect(client) as second:  # a reload, or another tab: it takes over
            hello = second.receive_json()
            assert hello["busy"] and [p["id"] for p in hello["pending"]] == [approval["id"]]
            assert hello["history"][:2] == [{"type": "user", "text": "earlier"},
                                            {"type": "text_done", "html": "<p>Earlier <em>reply</em>.</p>\n"}]
            with pytest.raises(WebSocketDisconnect) as e:
                first.receive_json()
            assert e.value.code == 4000
            second.send_json({"type": "answer", "id": approval["id"], "answer": "once"})
            until(second, "idle")
    assert (tmp_path / "a.txt").exists()


def test_one_prompt_at_a_time():
    class Slow(ScriptedProvider):
        async def stream(self, request):
            await asyncio.sleep(0.2)
            async for e in super().stream(request):
                yield e

    agent = Agent(Slow([resp([Text("one")])]), "m")
    session = WebSession(agent, Conversation())
    client = TestClient(create_app(session, TOKEN, PORT), base_url=f"http://127.0.0.1:{PORT}")
    with connect(client) as ws:
        ws.receive_json()
        ws.send_json({"type": "prompt", "text": "first"})
        until(ws, "busy")
        ws.send_json({"type": "prompt", "text": "second"})
        assert "Still working" in until(ws, "error")["text"]
        until(ws, "idle")
    assert [m.text for m in session.conversation.messages] == ["first", "one"]


# --- rendering ----------------------------------------------------------------------------------------


def test_model_output_cannot_inject_html_or_script():
    html = markdown_html('<script>alert(1)</script> <img src=x onerror=alert(1)> [x](javascript:alert(1))')
    assert "<script>" not in html and "<img" not in html and 'href="javascript' not in html
    assert "&lt;script&gt;" in html


def test_code_is_highlighted():
    html = markdown_html("```python\ndef f():\n    return 1\n```")
    assert '<pre><code class="language-python">' in html and '<span class="k">def</span>' in html

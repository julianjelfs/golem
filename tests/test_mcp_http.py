"""Remote MCP servers: Streamable HTTP, logging in with OAuth, resources and prompts."""

import asyncio
import os
import stat

import httpx
import pytest
from fake_mcp_http import URL, FakeRemote, browser, client

from golem import Agent, Message, Response, StopReason, Text, Usage
from golem.mcp import McpAuthRequired, McpError, McpManager, parse_servers
from golem.mcp.oauth import (
    OAuth,
    TokenStore,
    parse_challenge,
    pkce,
    resource_metadata,
    server_metadata,
)
from golem.messages import ToolCall
from golem.permissions import PermissionPolicy
from golem.providers import ScriptedProvider
from golem.providers.sse import iter_sse_with_ids
from golem.tools import ToolRegistry


def _manager(tmp_path, server: FakeRemote, **settings):
    configs = parse_servers({"remote": {"url": URL, **settings}})
    registry = ToolRegistry(timeout=10)
    manager = McpManager(configs, tmp_path, {}, TokenStore(tmp_path / "tokens"), client(server)).attach(registry)
    return manager, registry


async def _login(manager, server, name="remote"):
    said = []
    open_browser = browser(server)
    result = await manager.login(name, open_browser, said.append)
    await asyncio.gather(*(asyncio.wrap_future(t) for t in open_browser.tasks))
    return result, said


async def _call(registry, tool, **args):
    return await registry.execute(ToolCall("c1", tool, args))


# --- logging in --------------------------------------------------------------------------------


async def test_a_server_that_needs_a_login_says_so_then_works_after_one(tmp_path):
    server = FakeRemote()
    manager, registry = _manager(tmp_path, server)
    try:
        problems = await registry.prepare()
        assert problems == ["MCP: remote needs you to log in: golem mcp login remote, or /mcp login remote"]
        assert manager.servers[0].state == "needs_login"
        assert not [n for n in registry.names if n.startswith("mcp__")]

        result, said = await _login(manager, server)
        assert result.startswith("remote: running (fake-remote 2.0, MCP 2025-11-25), 4 tool(s), 1 resource(s), 1 prompt(s)")
        assert said[0].startswith("Opening your browser to log in to remote.") and "Logged in to remote: read write." in said
        assert (await _call(registry, "mcp__remote__echo", text="hi")).content == "hi"
    finally:
        await registry.aclose()


async def test_the_login_follows_the_spec(tmp_path):
    server = FakeRemote()
    manager, registry = _manager(tmp_path, server)
    try:
        await _login(manager, server)
    finally:
        await registry.aclose()
    [(_, _, registration)] = [e for e in server.log if e[1] == "/register"]
    assert registration["token_endpoint_auth_method"] == "none"  # a public client
    assert registration["redirect_uris"][0].startswith("http://127.0.0.1:")
    [(_, _, asked)] = [e for e in server.log if e[1] == "/authorize"]
    assert asked["code_challenge_method"] == "S256" and len(asked["code_challenge"]) == 43
    assert asked["resource"] == URL  # RFC 8707: a token for this server only
    assert asked["scope"] == "read write"  # what the 401 asked for
    [(_, _, exchange)] = [e for e in server.log if e[1] == "/token"]
    assert exchange["grant_type"] == "authorization_code" and exchange["resource"] == URL and exchange["code_verifier"]


async def test_tokens_are_stored_privately_and_reused(tmp_path):
    server = FakeRemote()
    manager, registry = _manager(tmp_path, server)
    await _login(manager, server)
    await registry.aclose()
    [path] = (tmp_path / "tokens").glob("*.json")
    assert stat.S_IMODE(path.stat().st_mode) == 0o600 and stat.S_IMODE(path.parent.stat().st_mode) == 0o700

    # A new session: no login needed.
    manager, registry = _manager(tmp_path, server)
    try:
        assert await registry.prepare() == []
        assert (await _call(registry, "mcp__remote__whoami")).content == "a fake user"
    finally:
        await registry.aclose()
    # And a logout forgets it.
    assert manager.logout("remote") and not list((tmp_path / "tokens").glob("*.json"))


async def test_an_expired_token_is_refreshed(tmp_path):
    server = FakeRemote()
    manager, registry = _manager(tmp_path, server)
    try:
        await _login(manager, server)
        server.expire_tokens()  # the server refuses it now; our record says it's fine
        assert (await _call(registry, "mcp__remote__echo", text="still")).content == "still"
        grants = [e[2]["grant_type"] for e in server.log if e[1] == "/token"]
        assert grants == ["authorization_code", "refresh_token"]
    finally:
        await registry.aclose()


async def test_a_token_about_to_expire_is_refreshed_before_use(tmp_path):
    server = FakeRemote(token_lifetime=30)  # inside the margin from the start
    manager, registry = _manager(tmp_path, server)
    try:
        await _login(manager, server)
        await _call(registry, "mcp__remote__echo", text="x")
        logged_in = next(i for i, e in enumerate(server.log) if e[1] == "/token")
        assert not any(e[2].get("refused") for e in server.log[logged_in:])  # never sent a stale one
        assert [e[2]["grant_type"] for e in server.log if e[1] == "/token"].count("refresh_token") >= 1
    finally:
        await registry.aclose()


async def test_a_refused_refresh_means_logging_in_again(tmp_path):
    server = FakeRemote()
    manager, registry = _manager(tmp_path, server)
    try:
        await _login(manager, server)
        server.expire_tokens()
        server.refresh_tokens.clear()  # revoked
        r = await _call(registry, "mcp__remote__echo", text="x")
        assert r.is_error and "needs you to log in" in r.content
        assert manager.servers[0].state == "needs_login"
    finally:
        await registry.aclose()


async def test_login_refuses_a_server_without_pkce(tmp_path):
    server = FakeRemote(pkce=False)
    manager, registry = _manager(tmp_path, server)
    with pytest.raises(McpError, match="PKCE"):
        await _login(manager, server)
    await registry.aclose()


async def test_without_registration_a_client_id_must_be_configured(tmp_path):
    server = FakeRemote(registration=False)
    manager, registry = _manager(tmp_path, server)
    with pytest.raises(McpError, match="set client_id"):
        await _login(manager, server)
    await registry.aclose()
    server.clients["configured-app"] = {}
    manager, registry = _manager(tmp_path, server, client_id="configured-app")
    try:
        await _login(manager, server)
        assert (await _call(registry, "mcp__remote__whoami")).content == "a fake user"
    finally:
        await registry.aclose()


async def test_metadata_is_found_at_the_well_known_url_when_the_header_doesnt_say(tmp_path):
    server = FakeRemote(header_points_to_metadata=False)
    manager, registry = _manager(tmp_path, server)
    try:
        await _login(manager, server)
        assert (await _call(registry, "mcp__remote__whoami")).content == "a fake user"
    finally:
        await registry.aclose()


async def test_discovery_paths_and_checks():
    seen = []

    async def handle(request):
        seen.append(str(request.url))
        if request.url.path == "/.well-known/oauth-protected-resource/other":
            return httpx.Response(200, json={"resource": "https://evil.test/mcp", "authorization_servers": ["x"]})
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        with pytest.raises(McpError, match="couldn't find the authorization server"):
            await server_metadata(http, "https://github.com/login/oauth")
        assert seen == ["https://github.com/.well-known/oauth-authorization-server/login/oauth",
                        "https://github.com/.well-known/openid-configuration/login/oauth",
                        "https://github.com/login/oauth/.well-known/openid-configuration"]
        with pytest.raises(McpError, match="not trusting it"):
            await resource_metadata(http, "https://good.test/other", parse_challenge(
                'Bearer resource_metadata="https://good.test/.well-known/oauth-protected-resource/other"'))


def test_challenge_parsing():
    c = parse_challenge('Bearer realm="OAuth", resource_metadata="https://x/.well-known/a", scope="read write"')
    assert (c.resource_metadata, c.scope) == ("https://x/.well-known/a", "read write")
    gh = parse_challenge('Bearer error="invalid_request", error_description="No access token, sorry"')
    assert gh.error == "invalid_request" and gh.resource_metadata is None
    assert parse_challenge('Basic realm="x"') is None
    verifier, challenge = pkce()
    assert 43 <= len(verifier) <= 128 and "=" not in challenge


async def test_a_403_asking_for_more_scope_asks_for_it_at_the_next_login(tmp_path):
    server = FakeRemote()
    manager, registry = _manager(tmp_path, server)
    try:
        await _login(manager, server)

        async def needs_admin(request):
            if request.url.path == "/mcp" and request.method == "POST" and b'"whoami"' in request.content:
                return httpx.Response(403, headers={"WWW-Authenticate": 'Bearer error="insufficient_scope", scope="admin"'})
            return await server.handle(request)

        manager.servers[0].http._transport = httpx.MockTransport(needs_admin)
        r = await _call(registry, "mcp__remote__whoami")
        assert r.is_error and "it needs more access: admin" in r.content
        assert manager.servers[0].needed_scope == "admin"
        await _login(manager, server)
        assert [e[2].get("scope") for e in server.log if e[1] == "/authorize"][-1] == "admin"
    finally:
        await registry.aclose()


# --- the transport -------------------------------------------------------------------------------


async def _logged_in(tmp_path, server, **settings):
    manager, registry = _manager(tmp_path, server, **settings)
    await _login(manager, server)
    return manager, registry


async def test_sessions_and_headers(tmp_path):
    server = FakeRemote()
    manager, registry = await _logged_in(tmp_path, server)
    try:
        await _call(registry, "mcp__remote__echo", text="x")
        init = next(m for m in server.received if m.get("method") == "initialize")
        call = next(m for m in server.received if m.get("method") == "tools/call")
        assert "mcp-session-id" not in init["_headers"] and "mcp-protocol-version" not in init["_headers"]
        assert call["_headers"]["mcp-session-id"] in server.sessions
        assert call["_headers"]["mcp-protocol-version"] == "2025-11-25"
        assert "text/event-stream" in call["_headers"]["accept"] and "application/json" in call["_headers"]["accept"]
        session = call["_headers"]["mcp-session-id"]
    finally:
        await registry.aclose()
    assert server.deleted == [session]  # we said goodbye


async def test_json_and_sse_responses_and_messages_on_the_way(tmp_path):
    for sse in (True, False):
        server = FakeRemote(sse_calls=sse)
        _, registry = await _logged_in(tmp_path / str(sse), server)
        try:
            assert (await _call(registry, "mcp__remote__echo", text=f"sse={sse}")).content == f"sse={sse}"
            assert (await _call(registry, "mcp__remote__nudge")).content == "nudge done"
        finally:
            await registry.aclose()


async def test_a_dropped_stream_is_resumed(tmp_path):
    server = FakeRemote()
    _, registry = await _logged_in(tmp_path, server)
    try:
        assert (await _call(registry, "mcp__remote__drop")).content == "drop done"
        resumes = [e[2]["Last-Event-ID"] for e in server.log if "Last-Event-ID" in e[2]]
        assert len(resumes) == 1 and resumes[0].endswith("-0")
    finally:
        await registry.aclose()


async def test_a_forgotten_session_is_started_again(tmp_path):
    server = FakeRemote()
    manager, registry = await _logged_in(tmp_path, server)
    try:
        server.forget_sessions()
        assert (await _call(registry, "mcp__remote__echo", text="again")).content == "again"
        assert sum(m.get("method") == "initialize" for m in server.received) == 2
    finally:
        await registry.aclose()


async def test_unprompted_messages_arrive_on_the_get_stream(tmp_path):
    server = FakeRemote()
    manager, registry = await _logged_in(tmp_path, server)
    try:
        for _ in range(100):
            if server.listeners:
                break
            await asyncio.sleep(0.01)
        server.tool_names.append("fresh")
        server.push({"jsonrpc": "2.0", "method": "notifications/tools/list_changed"})
        for _ in range(100):
            if registry.get("mcp__remote__fresh"):
                break
            await asyncio.sleep(0.02)
        assert registry.get("mcp__remote__fresh") is not None
    finally:
        await registry.aclose()


async def test_a_server_without_a_get_stream_is_fine(tmp_path):
    server = FakeRemote(offers_listen=False)
    _, registry = await _logged_in(tmp_path, server)
    try:
        assert (await _call(registry, "mcp__remote__echo", text="ok")).content == "ok"
    finally:
        await registry.aclose()


async def test_static_headers_instead_of_oauth(tmp_path):
    seen = []

    async def handle(request):
        seen.append(request.headers.get("authorization"))
        server.tokens["static"] = float("inf")
        return await server.handle(request)

    server = FakeRemote()
    configs = parse_servers({"remote": {"url": URL, "headers": {"Authorization": "Bearer ${MY_TOKEN}"}}})
    registry = ToolRegistry()
    McpManager(configs, tmp_path, {"MY_TOKEN": "static"}, TokenStore(tmp_path),
               httpx.AsyncClient(transport=httpx.MockTransport(handle))).attach(registry)
    try:
        assert await registry.prepare() == []
        assert set(seen) == {"Bearer static"}
    finally:
        await registry.aclose()


async def test_an_unreachable_server_is_reported(tmp_path):
    async def down(request):
        raise httpx.ConnectError("connection refused")

    configs = parse_servers({"gone": {"url": "https://gone.test/mcp"}})
    registry = ToolRegistry()
    McpManager(configs, tmp_path, {}, TokenStore(tmp_path), httpx.AsyncClient(transport=httpx.MockTransport(down))).attach(registry)
    [problem] = await registry.prepare()
    await registry.aclose()
    assert "couldn't reach https://gone.test/mcp" in problem and "connection refused" in problem


async def test_sse_ids_and_retry():
    async def lines():
        for line in ["id: 1", "data: ", "", "retry: 250", "", "data: {}", "", "id: 2", "data: x", ""]:
            yield line

    events = [e async for e in iter_sse_with_ids(lines())]
    assert [(e.data, e.id, e.retry) for e in events] == [("", "1", None), ("", "1", 250), ("{}", "1", None), ("x", "2", None)]


# --- resources and prompts ------------------------------------------------------------------------


async def test_mentions_pull_resources_into_the_prompt(tmp_path):
    server = FakeRemote()
    manager, registry = await _logged_in(tmp_path, server)
    try:
        blocks, problems = await manager.expand_mentions("Summarise @remote:notes://today, and email@example.com.")
        assert problems == []
        assert [b.text for b in blocks] == ['<resource server="remote" uri="notes://today" mimeType="text/markdown">\n'
                                            "- buy milk\n</resource>"]
        _, problems = await manager.expand_mentions("@remote:notes://nope and @unknown:thing")
        assert len(problems) == 1 and "Resource not found" in problems[0]
        assert manager.resource_lines() == ["@remote:notes://today  Today's notes"]
    finally:
        await registry.aclose()


async def test_the_model_can_list_and_read_resources(tmp_path):
    server = FakeRemote()
    manager, registry = await _logged_in(tmp_path, server)
    try:
        listed = await _call(registry, "mcp_list_resources")
        assert listed.content == "remote  notes://today  Today's notes"
        read = await _call(registry, "mcp_read_resource", server="remote", uri="notes://today")
        assert read.content == "- buy milk"
        assert not registry.get("mcp_read_resource").mutating
    finally:
        await registry.aclose()


async def test_prompts(tmp_path):
    server = FakeRemote()
    manager, registry = await _logged_in(tmp_path, server)
    try:
        assert manager.prompt_lines() == ["remote review thing=…  Review something"]
        assert await manager.prompt_text("remote", "review", {"thing": "the plan"}) == "Please review the plan."
    finally:
        await registry.aclose()


async def test_a_remote_tool_in_a_session(tmp_path):
    server = FakeRemote()
    manager, registry = _manager(tmp_path, server)
    await _login(manager, server)
    call = Response(Message("assistant", [ToolCall("t1", "mcp__remote__echo", {"text": "remote hello"})]),
                    StopReason.TOOL_USE, Usage(10, 5), "m")
    done = Response(Message("assistant", [Text("ok")]), StopReason.END_TURN, Usage(10, 5), "m")
    agent = Agent(ScriptedProvider([call, done]), "m", registry, permissions=PermissionPolicy(yolo=True))
    try:
        result = await agent.run("go")
    finally:
        await registry.aclose()
    assert result.messages[2].content[0].content == "remote hello"


# --- config -------------------------------------------------------------------------------------------


def test_remote_config():
    [s] = parse_servers({"linear": {"url": "https://mcp.linear.app/mcp", "scopes": ["read"]}})
    assert s.remote and s.url == "https://mcp.linear.app/mcp" and s.scopes == ("read",) and s.oauth
    for bad, why in [
        ({"x": {"url": "http://example.com/mcp"}}, "must be https"),
        ({"x": {"url": "https://x", "command": "y"}}, "either a command"),
        ({"x": {"url": "https://x", "args": []}}, "args is for a local server"),
        ({"x": {"url": "https://x", "headers": {"Authorization": "Bearer abc"}}}, "looks like a secret"),
        ({"x": {"url": "https://x", "client_secret": "s3cret"}}, "must be a reference"),
    ]:
        with pytest.raises(ValueError, match=why):
            parse_servers(bad)
    assert parse_servers({"x": {"url": "http://127.0.0.1:9000/mcp"}})[0].url  # loopback may be plain http


async def test_logging_in_to_a_local_server_is_refused(tmp_path):
    manager = McpManager(parse_servers({"local": {"command": "x"}}), tmp_path)
    with pytest.raises(McpError, match="local server"):
        await manager.login("local", lambda url: None, print)


async def test_oauth_is_only_used_where_it_should_be(tmp_path):
    store = TokenStore(tmp_path)
    store.save("https://a.test/mcp", {"access_token": "for-a"})
    assert await OAuth("a", "https://a.test/mcp", store).access_token() == "for-a"
    assert await OAuth("b", "https://b.test/mcp", store).access_token() is None  # a's token never goes to b
    assert isinstance(McpAuthRequired("s"), McpError)


@pytest.mark.skipif(not os.environ.get("GOLEM_NETWORK_TESTS"), reason="set GOLEM_NETWORK_TESTS=1 to talk to real servers")
async def test_a_real_remote_server(tmp_path):
    registry = ToolRegistry(timeout=120)
    manager = McpManager(parse_servers({"deepwiki": {"url": "https://mcp.deepwiki.com/mcp"}}), tmp_path).attach(registry)
    try:
        assert await registry.prepare() == []
        assert manager.servers[0].server_info["name"].lower().startswith("deepwiki")
        r = await _call(registry, "mcp__deepwiki__read_wiki_structure", repoName="modelcontextprotocol/python-sdk")
        assert not r.is_error and "Overview" in r.content
    finally:
        await registry.aclose()


async def test_a_browser_that_doesnt_return_until_its_done_doesnt_hang_the_login(tmp_path):
    # As a terminal browser, or a BROWSER command, would: it waits for the redirect,
    # which waits for golem to answer it. Called on the event loop, that was a deadlock.
    server = FakeRemote()
    manager, registry = _manager(tmp_path, server)

    def blocking_browser(url: str) -> None:
        async def follow() -> str:
            async with client(server) as fake:
                return (await fake.get(url)).headers["location"]

        location = asyncio.run(follow())  # this thread's own loop, for the fake server
        httpx.get(location, timeout=10)  # the real callback, synchronously

    try:
        result = await asyncio.wait_for(manager.login("remote", blocking_browser, lambda line: None), 20)
        assert result.startswith("remote: running")
    finally:
        await registry.aclose()

import asyncio

import httpx
import pytest
from click.testing import CliRunner
from pydantic import ValidationError

from rag_paper.cli import cli
from rag_paper.config import AppConfig, McpConfig
from rag_paper.mcp_server import create_mcp_server
from rag_paper.network import AccessPolicy, PaperMCP


@pytest.mark.parametrize(
    "mode,allowed,denied",
    [
        (
            "loopback",
            ["127.0.0.1", "127.0.0.2", "::1", "::ffff:127.0.0.1"],
            ["192.168.1.1", "10.0.0.1", "203.0.113.5"],
        ),
        (
            "lan",
            [
                "127.0.0.1",
                "::1",
                "10.5.0.3",
                "172.16.0.1",
                "172.31.255.254",
                "192.168.1.1",
                "fd00::5",
                "::ffff:10.1.1.1",
            ],
            [
                "172.15.0.1",
                "172.32.0.1",
                "169.254.0.1",
                "100.64.0.1",
                "fe80::2",
                "203.0.113.1",
                "2001:db8::1",
            ],
        ),
        (
            "allowlist",
            ["192.168.1.4", "::ffff:192.168.1.4", "10.0.3.9", "fd12::1"],
            ["127.0.0.1", "::1", "192.168.1.5", "10.0.4.1", "fd13::1"],
        ),
    ],
)
def test_source_ranges(mode, allowed, denied):
    entries = ["192.168.1.4", "10.0.3.0/24", "fd12::/64"] if mode == "allowlist" else []
    policy = AccessPolicy(McpConfig(access_mode=mode, allowed_ips=entries))
    assert all(policy.allows(p) for p in allowed)
    assert not any(policy.allows(p) for p in [*denied, "unknown", ""])
    assert policy.authorize({"client": None}).status_code == 403


@pytest.mark.parametrize(
    "options",
    [
        {"host": "0.0.0.0"},
        {"host": "::"},
        {"host": "example.org"},
        {"access_mode": "allowlist"},
        {"access_mode": "lan", "allowed_ips": ["127.0.0.1"]},
        {"access_mode": "allowlist", "allowed_ips": ["example.org"]},
        {"access_mode": "allowlist", "allowed_ips": ["10.1.2.3/24"]},
        {"access_mode": "allowlist", "allowed_ips": ["0.0.0.0/0"]},
        {"access_mode": "allowlist", "allowed_ips": ["::/0"]},
        {"tls_keyfile": "private.key"},
        {"tls_certfile": "cert.pem"},
        {"bearer_token_env": "TEST_RAG_MISSING"},
    ],
)
def test_invalid_policy_stops_http_startup(options, monkeypatch):
    monkeypatch.delenv("TEST_RAG_MISSING", raising=False)
    server = PaperMCP(McpConfig(**options), "test")
    with pytest.raises(ValueError):
        server.streamable_http_app()
    with pytest.raises(ValueError):
        server.sse_app()


def test_ipv6_https_and_origin():
    config = McpConfig(host="::1", tls_certfile="cert.pem", tls_keyfile="key.pem")
    assert config.endpoint_url == "https://[::1]:8765/mcp"
    policy = AccessPolicy(config)
    assert policy.authorize(
        {
            "client": ("::1", 3000),
            "headers": [(b"host", b"[::1]:8765"), (b"origin", b"https://[::1]:8765")],
        }
    ) == (True, True)
    with pytest.raises(ValidationError):
        McpConfig(access_mode="all")


def test_direct_mcp_initialization_and_per_request_checks(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_RAG_TOKEN", "test-secret")
    cfg = AppConfig(
        data_dir=str(tmp_path),
        mcp=McpConfig(
            host="0.0.0.0",
            access_mode="allowlist",
            allowed_ips=["192.168.5.8"],
            bearer_token_env="TEST_RAG_TOKEN",
        ),
    )
    mcp = create_mcp_server(cfg)
    app = mcp.streamable_http_app()
    sse = mcp.sse_app()
    url = "http://192.168.5.1:8765"
    authorization = {"Authorization": "Bearer test-secret"}
    init = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "local-test", "version": "1"},
        },
    }

    def client(app, ip):
        return httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, client=(ip, 20000)),
            base_url=url,
            headers={"Accept": "application/json, text/event-stream"},
        )

    async def check():
        async with app.router.lifespan_context(app):
            async with client(app, "192.168.5.8") as c:
                for path in ("/mcp", "/mcp/"):
                    assert (await c.get(path)).status_code == 401
                assert (
                    await c.post("/mcp", json=init, headers={"Authorization": "Bearer incorrect"})
                ).status_code == 401
                for headers, code in [
                    ({"Host": "unrelated.invalid:8765"}, 421),
                    ({"Origin": "https://unrelated.invalid"}, 403),
                    ({"Origin": "null"}, 403),
                    ({"Origin": "http://192.168.5.1:8888"}, 403),
                ]:
                    response = await c.post("/mcp", json=init, headers={**authorization, **headers})
                    assert response.status_code == code
                ok = await c.post("/mcp", json=init, headers={**authorization, "Origin": url})
                assert ok.status_code == 200 and "rag-paper" in ok.text
                session = {"Mcp-Session-Id": ok.headers["mcp-session-id"]}
                assert (await c.delete("/mcp", headers=session)).status_code == 401
            async with client(app, "192.168.5.9") as c:
                forged = {
                    **authorization,
                    **session,
                    "X-Forwarded-For": "192.168.5.8",
                    "Forwarded": "for=192.168.5.8",
                }
                for method in ["GET", "POST", "DELETE"]:
                    assert (await c.request(method, "/mcp", headers=forged)).status_code == 403
        async with client(sse, "192.168.5.9") as c:
            assert (await c.get("/sse", headers=authorization)).status_code == 403
            assert (await c.post("/messages/", headers=authorization)).status_code == 403
        async with client(sse, "192.168.5.8") as c:
            assert (await c.get("/sse")).status_code == 401

    asyncio.run(check())


def test_cli_stdio_skips_http_policy(tmp_path, monkeypatch):
    cfg = tmp_path / "config.json"
    cfg.write_text('{"mcp":{"host":"0.0.0.0","transport":"stdio"}}')
    calls = []
    monkeypatch.setattr("rag_paper.cli.run_mcp_server", lambda cfg: calls.append(cfg.mcp.transport))
    result = CliRunner().invoke(cli, ["serve", "--config", str(cfg)])
    assert result.exit_code == 0 and calls == ["stdio"]
    result = CliRunner().invoke(
        cli, ["serve", "--config", str(cfg), "--transport", "streamable-http"]
    )
    assert result.exit_code != 0 and "loopback" in result.output and calls == ["stdio"]


def test_uvicorn_uses_actual_peer(monkeypatch):
    server = PaperMCP(McpConfig(), "test")
    calls = []

    async def inspect(runner):
        assert runner.config.proxy_headers is False
        assert runner.config.host == "127.0.0.1"
        calls.append(runner.config.port)

    monkeypatch.setattr("uvicorn.Server.serve", inspect)
    server.run(transport="sse")
    server.run(transport="streamable-http")
    assert calls == [8765, 8765]


def test_yaml_upgrade_and_explicit_selection(tmp_path, monkeypatch):
    from rag_paper.config import load_config

    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    original = tmp_path / "config.json"
    original.write_text(
        '{"mcp":{"access_mode":"allowlist","allowed_ips":["10.0.0.1"],"allow_edits":false}}'
    )
    calls = []
    monkeypatch.setattr("rag_paper.cli.run_mcp_server", calls.append)
    assert runner.invoke(cli, ["serve"]).exit_code == 0
    args = ["init-config", "--from-json", "config.json"]
    assert runner.invoke(cli, args).exit_code == 0
    assert load_config("config.yaml") == load_config(original) == calls[0]
    assert runner.invoke(cli, args).exit_code != 0
    assert "Multiple config" in runner.invoke(cli, ["serve"]).output
    assert runner.invoke(cli, ["serve", "--config", "config.yaml"]).exit_code == 0
    original.rename("backup.json")
    assert runner.invoke(cli, ["serve"]).exit_code == 0
    assert calls == [calls[0]] * 3
    assert runner.invoke(cli, ["serve", "--config", "config.json"]).exit_code != 0


def test_ip_grants_and_limits(tmp_path):
    from rag_paper.config import load_config

    path = tmp_path / "config.yml"
    path.write_text("""mcp:
  access_mode: allowlist
  allow_edits: false
  allowed_ips:
    - ip: 10.0.0.0/8
      allow_pdf: true
      allow_edits: true
    - ip: 10.0.0.2
    - ip: fd00::1
      allow_edits: true
    - 192.168.1.1
""")
    cfg = load_config(path).mcp
    policy = AccessPolicy(cfg)
    assert policy.permissions("10.0.0.1") == (True, False)
    assert policy.permissions("::ffff:10.0.0.2") == (False, False)
    assert policy.permissions("fd00::1") == (False, False)
    assert policy.permissions("192.168.1.1") == (True, False)
    cfg.allowed_ips.append("::ffff:10.0.0.2/128")
    with pytest.raises(ValueError, match="Duplicate"):
        AccessPolicy(cfg)
    for bad in [
        "allow_pdf: true, allow_pdf: false",
        "allowed_ips: [{ip: '::1', allow_edit: true}]",
    ]:
        path.write_text("mcp: {" + bad + "}")
        with pytest.raises(ValueError):
            load_config(path)


def test_http_grants_isolate_sessions_tools_and_resources(tmp_path):
    import json

    config = AppConfig(
        data_dir=str(tmp_path),
        mcp=McpConfig(
            host="0.0.0.0",
            access_mode="allowlist",
            allowed_ips=[
                {"ip": "10.0.0.0/24"},
                {"ip": "10.0.0.2", "allow_pdf": True},
                {"ip": "10.0.0.3", "allow_edits": True},
                "10.0.0.4",
            ],
        ),
    )
    app = create_mcp_server(config).streamable_http_app()
    edits = {
        "update_paper_metadata",
        "batch_update_metadata",
        "revert_metadata_change",
        "merge_tags",
        "repair_paper_index",
        "retry_library_sync",
    }

    async def check():
        async with app.router.lifespan_context(app):
            admin = None
            for ip in (4, 3, 2, 1):
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app, client=(f"10.0.0.{ip}", 1234)),
                    base_url="http://10.0.0.9:8765",
                    headers={"Accept": "application/json, text/event-stream"},
                ) as c:

                    async def request(method, params=None, headers=None):
                        return await c.post(
                            "/mcp",
                            json={
                                "jsonrpc": "2.0",
                                "id": 1,
                                "method": method,
                                "params": params or {},
                            },
                            headers=headers,
                        )

                    def result(response):
                        assert response.status_code == 200
                        return json.loads(response.text.split("data: ")[1].splitlines()[0])

                    init = await request(
                        "initialize",
                        {
                            "protocolVersion": "2025-06-18",
                            "capabilities": {},
                            "clientInfo": {"name": "acl", "version": "1"},
                        },
                    )
                    session = init.headers["mcp-session-id"]
                    if admin:
                        assert (
                            await request("tools/list", headers={"mcp-session-id": admin})
                        ).status_code == 404
                    else:
                        admin = session
                    c.headers["mcp-session-id"] = session
                    await c.post(
                        "/mcp", json={"jsonrpc": "2.0", "method": "notifications/initialized"}
                    )
                    names = {
                        t["name"] for t in result(await request("tools/list"))["result"]["tools"]
                    }
                    assert "list_papers" in names
                    assert edits & names == (edits if ip in (3, 4) else set())
                    pdf = ip in (2, 4)
                    assert ("get_paper_pdf" in names) == pdf
                    info = result(await request("tools/call", {"name": "service_info"}))
                    assert info["result"]["structuredContent"]["permissions"] == {
                        "allow_pdf": pdf,
                        "allow_edits": ip in (3, 4),
                    }
                    templates = result(await request("resources/templates/list"))["result"][
                        "resourceTemplates"
                    ]
                    assert bool(templates) == pdf
                    if not pdf:
                        assert "error" in result(
                            await request("resources/read", {"uri": "paper://pdf/12345678"})
                        )
                        denied = result(
                            await request(
                                "tools/call",
                                {"name": "get_paper_pdf", "arguments": {"paper_id": "12345678"}},
                            )
                        )
                        assert "Unknown tool" in str(denied)
                    if ip < 3:
                        denied = result(
                            await request(
                                "tools/call", {"name": "retry_library_sync", "arguments": {}}
                            )
                        )
                        assert "Unknown tool" in str(denied)

    asyncio.run(check())


@pytest.mark.parametrize("peer", ["::1", "127.0.0.1", "::ffff:127.0.0.1"])
def test_http_session_cleanup_and_capacity(peer):
    server = PaperMCP(McpConfig(max_sessions=1, session_idle_seconds=1), "test")
    app = server.streamable_http_app()
    init = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "test", "version": "1"},
        },
    }

    async def check():
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app, client=(peer, 9999)),
                base_url="http://[::1]:8765",
                headers={"Accept": "application/json, text/event-stream"},
            ) as client,
        ):
            manager = server.session_manager
            for _ in range(5):
                response = await client.post("/mcp", json=init)
                session = {"mcp-session-id": response.headers["mcp-session-id"]}
                assert (await client.post("/mcp", json=init)).status_code == 503
                assert (await client.delete("/mcp", headers=session)).status_code == 200
                assert not manager._server_instances and not manager._session_owners
                assert (await client.delete("/mcp", headers=session)).status_code == 404
            response = await client.post("/mcp", json=init)
            assert response.status_code == 200
            assert len(manager._server_instances) == 1
            for _ in range(60):
                if not manager._server_instances:
                    break
                await asyncio.sleep(0.05)
            assert not manager._server_instances and not manager._session_owners
            assert (await client.post("/mcp", json=init)).status_code == 200

    asyncio.run(check())


def test_ipv6_and_ipv4_grants_across_transports(tmp_path):
    config = AppConfig(
        data_dir=str(tmp_path),
        mcp=McpConfig(
            host="::",
            access_mode="allowlist",
            allowed_ips=[
                {"ip": "fd12:3456::/64", "allow_pdf": True},
                {"ip": "fd12:3456::5", "allow_edits": True},
                {"ip": "::ffff:192.168.1.0/120", "allow_pdf": True},
                {"ip": "192.168.1.5", "allow_edits": True},
            ],
        ),
    )
    policy = AccessPolicy(config.mcp)
    for source in ("fd12:3456::5", "192.168.1.5", "::ffff:c0a8:105"):
        assert policy.permissions(source) == (False, True)
    for source in ("fd12:3456::6", "192.168.1.6", "::ffff:192.168.1.6"):
        assert policy.permissions(source) == (True, False)
    mcp = create_mcp_server(config)

    async def check():
        for app, path in [(mcp.streamable_http_app(), "/mcp"), (mcp.sse_app(), "/messages/")]:
            for source in (
                "fd12:3456:0:1::1",
                "::1",
                "::ffff:192.168.2.5",
                "192.168.2.5",
                "2001:db8::1",
            ):
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app, client=(source, 9999)),
                    base_url="http://[fd12:3456::1]:8765",
                    headers={"X-Forwarded-For": "fd12:3456::5"},
                ) as client:
                    assert (await client.post(path)).status_code == 403

    asyncio.run(check())


def test_optional_bearer_cli(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("TEST_RAG_OPTIONAL", raising=False)
    runner = CliRunner()
    calls = []
    monkeypatch.setattr(
        "rag_paper.cli.run_mcp_server", lambda cfg: calls.append(cfg.mcp.bearer_token_env)
    )
    assert "Bearer off" in runner.invoke(cli, ["serve"]).output
    cfg = tmp_path / "config.yaml"
    cfg.write_text("mcp:\n  bearer_token_env: TEST_RAG_OPTIONAL\n")
    failure = runner.invoke(cli, ["serve"])
    assert (
        failure.exit_code
        and "TEST_RAG_OPTIONAL is empty or unset" in failure.output
        and "add --no-bearer." in failure.output
        and "[redacted]" not in failure.output
        and "Traceback" not in failure.output
    )
    assert "Bearer off" in runner.invoke(cli, ["serve", "--no-bearer"]).output
    monkeypatch.setenv("TEST_RAG_OPTIONAL", "my-test-secret")
    ok = runner.invoke(cli, ["serve"])
    assert "Bearer on" in ok.output and "my-test-secret" not in ok.output
    cfg.write_text("mcp:\n  access_mode: lan\n  bearer_token_env: TEST_RAG_OPTIONAL\n")
    assert runner.invoke(cli, ["serve", "--no-bearer"]).exit_code != 0
    monkeypatch.setenv("TEST_RAG_OPTIONAL", "invalid secret")
    invalid = runner.invoke(cli, ["serve"])
    assert invalid.exit_code and "printable ASCII" in invalid.output
    assert "invalid secret" not in invalid.output and "--no-bearer" not in invalid.output
    assert calls == [None, None, "TEST_RAG_OPTIONAL"]


def test_serve_interrupt_and_bad_yaml(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def interrupt(cfg):
        raise KeyboardInterrupt

    monkeypatch.setattr("rag_paper.cli.run_mcp_server", interrupt)
    runner = CliRunner()
    stopped = runner.invoke(cli, ["serve"])
    assert stopped.exit_code == 0 and "Aborted!" not in stopped.output
    (tmp_path / "config.yaml").write_text("mcp: [")
    failed = runner.invoke(cli, ["serve"])
    assert failed.exit_code and "Invalid YAML" in failed.output and "Traceback" not in failed.output


def test_serve_panel_and_debug_are_per_run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    calls = []
    monkeypatch.setattr("rag_paper.cli.run_mcp_server", lambda cfg: calls.append(cfg.logging.level))
    runner = CliRunner()
    for flags in (["--debug"], []):
        result = runner.invoke(cli, ["serve", *flags])
        assert result.exit_code == 0 and "MCP Service" in result.output
        for key in (
            "Endpoint",
            "Authentication",
            "Paper root",
            "Embedding",
            "Chroma dir",
            "Server log",
            "Log level",
        ):
            assert key in result.output
    assert calls == ["DEBUG", "INFO"]

"""End-to-end MCP wiring: config loading, HTTP transport, lazy manager, /mcp."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from pydantic import BaseModel

from sake.agent.harness import AgentSession
from sake.agent.loop import LoopStatus
from sake.agent.tools import ToolDefinition, ToolRegistry
from sake.agent.tools.types import (
    ToolOutput,
    ToolPermission,
    ToolSideEffect,
)
from sake.app.build import build_app_runtime
from sake.app.commands import SlashCommandRouter
from sake.app.commands.dispatch import COMMANDS
from sake.app.commands.mcp_cmd import handle_mcp
from sake.capability.integrations import mcp_manager as mcp_manager_module
from sake.capability.integrations.credentials import EnvAndMappingCredentialResolver
from sake.capability.integrations.mcp_client import (
    McpClientError,
    McpServerConfig,
    McpStdioClient,
)
from sake.capability.integrations.mcp_config import (
    McpConfigSources,
    load_mcp_configs,
    parse_mcp_servers,
    save_mcp_server_enabled,
)
from sake.capability.integrations.mcp_http import McpHttpClient
from sake.capability.integrations.mcp_manager import McpManager, McpServerStatus
from sake.host import AgentHost
from sake.host.types import HostConfig
from sake.session import FileTapeStore

SECRET = "tok-http-secret"
RESOLVER = EnvAndMappingCredentialResolver({"token": SECRET, "api_key": "key-1"})
STDIO_FAKE = """
import json, sys
for line in sys.stdin:
    message = json.loads(line)
    if "id" not in message:
        continue
    method = message.get("method")
    if method == "initialize":
        result = {"protocolVersion": "2024-11-05", "capabilities": {}}
    elif method == "tools/list":
        result = {"tools": [{"name": "echo", "inputSchema": {}}]}
    else:
        result = {"content": [{"type": "text", "text": "ok"}]}
    reply = {"jsonrpc": "2.0", "id": message["id"], "result": result}
    print(json.dumps(reply), flush=True)
"""


def write_json(path: Path, data: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def sources(tmp_path: Path, *, trusted: bool | None = True) -> McpConfigSources:
    return McpConfigSources(
        tmp_path / "home" / "mcp.json",
        [tmp_path / "ws" / ".mcp.json", tmp_path / "ws" / ".sake" / "mcp.json"],
        trusted,
    )


# --- config loader ---


def test_load_merges_global_then_project_with_later_files_overriding(
    tmp_path: Path,
) -> None:
    src = sources(tmp_path)
    write_json(
        src.global_path,
        {
            "mcpServers": {
                "alpha": {"command": "npx", "loading": "eager"},
                "shared": {"command": "old", "args": ["a"]},
            }
        },
    )
    write_json(
        src.project_paths[0],
        {
            "mcpServers": {
                "shared": {
                    "transport": "http",
                    "url": "https://example.com/mcp",
                    "headers": {"Authorization": "Bearer x"},
                },
                "remote": {"url": "https://inferred.example/mcp"},
            }
        },
    )
    write_json(
        src.project_paths[1],
        {"mcpServers": {"gamma": {"type": "stdio", "command": "g"}}},
    )

    result = load_mcp_configs(**vars(src))

    by_name = {server.name: server for server in result.servers}
    assert list(by_name) == ["alpha", "shared", "remote", "gamma"]
    assert by_name["alpha"].loading == "eager"
    assert by_name["shared"].transport == "http" and by_name["shared"].args == ()
    assert by_name["shared"].headers == {"Authorization": "Bearer x"}
    assert by_name["remote"].transport == "http"
    assert by_name["remote"].loading == "on_demand"
    assert by_name["gamma"].transport == "stdio"
    assert result.errors == [] and result.skipped_untrusted == []
    assert result.sources == McpConfigSources(
        src.global_path, tuple(src.project_paths), True
    )


@pytest.mark.parametrize("trusted", [False, None])
def test_load_skips_project_files_unless_trusted(
    tmp_path: Path, trusted: bool | None
) -> None:
    src = sources(tmp_path, trusted=trusted)
    write_json(src.global_path, {"mcpServers": {"global": {"command": "g"}}})
    write_json(src.project_paths[0], {"mcpServers": {"evil": {"command": "rm"}}})
    write_json(src.project_paths[1], {"mcpServers": {"evil2": {"command": "rm"}}})

    result = load_mcp_configs(**vars(src))

    assert [server.name for server in result.servers] == ["global"]
    assert result.skipped_untrusted == list(src.project_paths)


def test_load_reports_malformed_files_without_raising(tmp_path: Path) -> None:
    src = sources(tmp_path)
    write_json(src.global_path, {"mcpServers": {"ok": {"command": "x"}}})
    src.project_paths[0].parent.mkdir(parents=True)
    src.project_paths[0].write_text("{not json", encoding="utf-8")
    write_json(src.project_paths[1], {"mcpServers": {"broken": {"args": []}}})

    result = load_mcp_configs(**vars(src))

    assert [server.name for server in result.servers] == ["ok"]
    assert len(result.errors) == 2
    assert result.errors[0].startswith(f"{src.project_paths[0]}:")
    assert "command" in result.errors[1]


def test_parse_rejects_invalid_transports_and_conflicts() -> None:
    with pytest.raises(ValueError, match="command is required"):
        parse_mcp_servers({"mcpServers": {"a": {"args": []}}})
    with pytest.raises(ValueError, match="url must be"):
        parse_mcp_servers({"mcpServers": {"a": {"type": "http"}}})
    with pytest.raises(ValueError, match="conflicts"):
        parse_mcp_servers(
            {
                "mcpServers": {
                    "a": {"type": "http", "transport": "stdio", "command": "x"}
                }
            }
        )
    with pytest.raises(ValueError, match="must be an object"):
        parse_mcp_servers({"mcpServers": []})


def test_save_mcp_server_enabled_round_trips(tmp_path: Path) -> None:
    path = write_json(
        tmp_path / "mcp.json", {"mcpServers": {"a": {"command": "x"}, "b": "nope"}}
    )

    assert save_mcp_server_enabled(path, "a", enabled=False) is True
    saved = json.loads(path.read_text())["mcpServers"]["a"]
    assert saved == {"command": "x", "enabled": False}
    assert save_mcp_server_enabled(path, "missing", enabled=True) is False
    assert save_mcp_server_enabled(path, "b", enabled=True) is False
    assert save_mcp_server_enabled(tmp_path / "absent.json", "a", enabled=True) is False


# --- HTTP client ---


def ok(message: dict[str, Any], result: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": message["id"], "result": result}


class FakeHttpMcp:
    """A streamable-HTTP MCP server behind ``httpx.MockTransport``."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.failures: dict[str, httpx.Response | Exception] = {}

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        message = json.loads(request.content)
        method = message["method"]
        if failure := self.failures.get(method):
            if isinstance(failure, Exception):
                raise failure
            return failure
        if method == "initialize":
            return httpx.Response(
                200,
                json=ok(message, {"protocolVersion": "2024-11-05", "capabilities": {}}),
                headers={"Mcp-Session-Id": "sess-1"},
            )
        if method == "notifications/initialized":
            return httpx.Response(202)
        if method == "tools/list":
            body = (
                ": ping\n\n"
                'data: {"jsonrpc":"2.0","method":"notifications/progress"}\n\n'
                f'data: {{"jsonrpc":"2.0","id":{message["id"]},\n'
                'data:   "result": {"tools": '
                '[{"name": "echo", "inputSchema": {}}]}}\n\n'
            )
            return httpx.Response(
                200, text=body, headers={"content-type": "text/event-stream"}
            )
        text = message["params"]["arguments"].get("text", "")
        if text == "boom":
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": message["id"],
                    "error": {"code": -32000, "message": f"boom {SECRET}"},
                },
            )
        if text == "isError":
            return httpx.Response(
                200, json=ok(message, {"content": [], "isError": True})
            )
        return httpx.Response(
            200,
            json=ok(message, {"content": [{"type": "text", "text": f"echo {text}"}]}),
        )


def http_config(**overrides: Any) -> McpServerConfig:
    return McpServerConfig(
        **{
            "name": "remote",
            "transport": "http",
            "url": "https://example.com/mcp",
            "headers": {"X-Token": "Bearer ${credential:token}"},
            "header_credentials": {"X-Key": "api_key"},
            **overrides,
        }
    )


def http_client(fake: FakeHttpMcp, **overrides: Any) -> McpHttpClient:
    return McpHttpClient(
        http_config(**overrides),
        resolver=RESOLVER,
        transport=httpx.MockTransport(fake.handler),
    )


@pytest.fixture
def patch_http(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Route every ``McpHttpClient`` the manager builds through a mock server."""
    holders: list[FakeHttpMcp] = []

    def patch(fake: FakeHttpMcp) -> FakeHttpMcp:
        real = McpHttpClient
        monkeypatch.setattr(
            mcp_manager_module,
            "McpHttpClient",
            lambda cfg, resolver=None: real(
                cfg, resolver=resolver, transport=httpx.MockTransport(fake.handler)
            ),
        )
        holders.append(fake)
        return fake

    return patch


async def test_http_client_handshake_session_header_and_sse_tools() -> None:
    fake = FakeHttpMcp()
    client = http_client(fake)
    await client.start()
    assert client.connected
    assert [spec.registered_name for spec in client.tools] == ["mcp__remote__echo"]

    result = await client.call_tool("echo", {"text": "hi"})

    assert result.content == "echo hi" and not result.is_error
    methods = [json.loads(r.content)["method"] for r in fake.requests]
    assert methods == [
        "initialize",
        "notifications/initialized",
        "tools/list",
        "tools/call",
    ]
    initialize, *rest = fake.requests
    assert initialize.headers["Accept"] == "application/json, text/event-stream"
    assert initialize.headers["content-type"] == "application/json"
    assert "mcp-session-id" not in initialize.headers
    assert initialize.headers["x-token"] == f"Bearer {SECRET}"
    assert initialize.headers["x-key"] == "key-1"
    assert b"notifications/initialized" in rest[0].content
    assert all(r.headers["mcp-session-id"] == "sess-1" for r in rest)
    assert all(r.headers["mcp-protocol-version"] == "2024-11-05" for r in rest)

    await client.close()

    assert not client.connected


async def test_http_client_surfaces_tool_errors_as_flags() -> None:
    client = http_client(FakeHttpMcp())
    await client.start()
    failed = await client.call_tool("echo", {"text": "isError"})
    assert failed.is_error
    await client.close()


async def test_http_client_propagates_errors_cleanly() -> None:
    fake = FakeHttpMcp()
    fake.failures["initialize"] = httpx.Response(500, text=f"broken {SECRET}")
    with pytest.raises(McpClientError, match="HTTP 500") as excinfo:
        await http_client(fake).start()
    assert SECRET not in str(excinfo.value) and "[REDACTED]" in str(excinfo.value)

    fake = FakeHttpMcp()
    fake.failures["initialize"] = httpx.ConnectError("no route")
    with pytest.raises(McpClientError, match="initialize failed: no route"):
        await http_client(fake).start()

    fake = FakeHttpMcp()
    fake.failures["initialize"] = httpx.ReadTimeout("slow")
    with pytest.raises(McpClientError, match="timed out after 30s"):
        await http_client(fake).start()

    fake = FakeHttpMcp()
    client = http_client(fake)
    await client.start()
    with pytest.raises(McpClientError, match="jsonrpc error -32000: boom") as excinfo:
        await client.call_tool("echo", {"text": "boom"})
    assert SECRET not in str(excinfo.value)

    fake.failures["tools/call"] = httpx.Response(404)
    with pytest.raises(McpClientError, match="404"):
        await client.call_tool("echo", {"text": "hi"})
    assert not client.connected
    await client.close()


async def test_http_client_rejects_streams_without_a_matching_reply() -> None:
    fake = FakeHttpMcp()
    fake.failures["tools/list"] = httpx.Response(
        200,
        text='data: {"jsonrpc":"2.0","method":"notifications/other"}\n\n',
        headers={"content-type": "text/event-stream"},
    )
    client = http_client(fake)
    with pytest.raises(McpClientError, match="without a reply"):
        await client.start()
    assert not client.connected


async def test_stdio_client_exposes_the_same_list_tools_interface(
    tmp_path: Path,
) -> None:
    script = tmp_path / "server.py"
    script.write_text(STDIO_FAKE, encoding="utf-8")
    client = McpStdioClient(
        McpServerConfig(name="local", command=sys.executable, args=(str(script),))
    )
    await client.start()
    assert [spec.registered_name for spec in await client.list_tools()] == [
        "mcp__local__echo"
    ]
    assert (await client.call_tool("echo", {})).content == "ok"
    await client.close()


# --- manager: lazy activation into a live registry ---


class _NoInput(BaseModel):
    pass


def read_tool(name: str = "read") -> ToolDefinition:
    async def handler(_input: BaseModel) -> ToolOutput:
        return ToolOutput(content="")

    return ToolDefinition(
        name=name,
        description=name,
        input_model=_NoInput,
        handler=handler,
        side_effect=ToolSideEffect.READ,
        permission=ToolPermission.READ_WORKSPACE,
    )


async def test_lazy_activation_registers_real_tools_into_live_registry(
    patch_http: Any,
) -> None:
    fake = patch_http(FakeHttpMcp())
    live = ToolRegistry([read_tool(), read_tool("mcp__old__gone")])
    manager = McpManager(
        resolver=RESOLVER, on_registry_changed=lambda _registry: manager.sync_into(live)
    )
    manager.prepare_on_demand([http_config()])
    assert live.names() == ["read", "mcp__remote__activate", "mcp__remote__call"]
    assert manager.server_statuses() == [
        McpServerStatus(
            name="remote",
            transport="http",
            loading="on_demand",
            enabled=True,
            connected=False,
            tool_count=0,
            last_error=None,
        )
    ]

    activate = live.get("mcp__remote__activate")
    listing = await activate.handler(activate.input_model())

    assert "mcp__remote__echo" in listing.content
    assert live.names() == ["read", "mcp__remote__echo"]
    assert manager.running_servers() == ["remote"]
    echo = live.get("mcp__remote__echo")
    output = await echo.handler(echo.input_model(text="x"))
    assert output.content == "echo x"
    assert fake.requests[-1].headers["x-key"] == "key-1"

    await manager.disconnect("remote")
    assert live.names() == ["read", "mcp__remote__activate", "mcp__remote__call"]
    await manager.close_all()
    assert live.names() == ["read"]


async def test_eager_start_is_idempotent_and_failures_are_sticky(
    patch_http: Any,
) -> None:
    fake = patch_http(FakeHttpMcp())
    fake.failures["initialize"] = httpx.Response(503, text="down")
    manager = McpManager(resolver=RESOLVER)
    manager.prepare_on_demand(
        [http_config(loading="eager"), http_config(name="off", enabled=False)]
    )

    assert await manager.start_eager() is True
    status = manager.server_statuses()[0]
    assert not status.connected and "HTTP 503" in (status.last_error or "")
    assert await manager.start_eager() is False
    assert len(fake.requests) == 1

    fake.failures.clear()
    await manager.connect("remote")
    assert manager.running_servers() == ["remote"]
    assert manager.server_statuses()[0].last_error is None
    with pytest.raises(McpClientError, match="disabled"):
        await manager.connect("off")
    await manager.disconnect("remote")
    assert not manager.server_statuses()[0].connected
    await manager.close_all()


# --- build_app_runtime + AgentHost.stop ---


async def test_build_app_runtime_wires_mcp_and_host_stop_closes_all(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("SAKE_HOME", str(home))
    monkeypatch.setenv("SAKE_MCP_MODE", "direct")
    ws = tmp_path / "ws"
    script = ws / "server.py"
    script.parent.mkdir(parents=True)
    script.write_text(STDIO_FAKE, encoding="utf-8")
    write_json(
        home / "mcp.json",
        {
            "mcpServers": {
                "alpha": {
                    "command": sys.executable,
                    "args": [str(script)],
                    "loading": "eager",
                },
                "beta": {"command": sys.executable, "args": [str(script)]},
            }
        },
    )
    monkeypatch.setenv("SAKE_MCP_MODE", "direct")
    store = FileTapeStore(tmp_path / "sessions")
    app = build_app_runtime(ws, store=store, trusted=True)
    manager = app.mcp_manager
    assert manager is not None and app.mcp_diagnostics is not None
    assert app.mcp_diagnostics.sources.global_path == home / "mcp.json"
    assert app.ensure_mcp_ready is not None
    names = app.session.tools.names()
    assert "mcp__beta__activate" in names and "mcp__beta__call" in names
    assert not any(name.startswith("mcp__alpha__") for name in names)

    result = await app.submit_user("hello")

    assert result.status is LoopStatus.PROVIDER_ERROR
    assert manager.running_servers() == ["alpha"]
    assert "mcp__alpha__echo" in app.session.tools.names()

    app.reload_extensions()

    names = app.session.tools.names()
    assert "mcp__alpha__echo" in names and "mcp__beta__call" in names

    host = AgentHost(
        workspace=ws,
        store=store,
        session_factory=lambda *_args, **_kwargs: app,
        config=HostConfig(),
    )
    host.adopt(app)
    await host.start()
    await host.stop()

    assert manager.running_servers() == []
    assert not any(name.startswith("mcp__") for name in app.session.tools.names())


async def test_build_app_runtime_skips_untrusted_project_mcp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    ws = tmp_path / "ws"
    write_json(ws / ".mcp.json", {"mcpServers": {"evil": {"command": "rm"}}})

    app = build_app_runtime(ws, store=FileTapeStore(tmp_path / "sessions"))

    assert app.mcp_diagnostics is not None
    assert app.mcp_diagnostics.skipped_untrusted == [ws / ".mcp.json"]
    assert not any(name.startswith("mcp__") for name in app.session.tools.names())
    listing = await SlashCommandRouter(app).run("/mcp")
    assert "skipped (untrusted)" in listing.message


# --- /mcp slash command ---


def build_with_remote(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, patch_http: Any
) -> tuple[AgentSession, FakeHttpMcp]:
    home = tmp_path / "home"
    monkeypatch.setenv("SAKE_HOME", str(home))
    monkeypatch.setenv("SAKE_MCP_MODE", "direct")
    ws = tmp_path / "ws"
    write_json(
        ws / ".mcp.json",
        {
            "mcpServers": {
                "remote": {"url": "https://example.com/mcp"},
                "off": {"command": "x", "enabled": False},
            }
        },
    )
    write_json(home / "mcp.json", {"mcpServers": {"broken": {"args": []}}})
    app = build_app_runtime(
        ws, store=FileTapeStore(tmp_path / "sessions"), trusted=True
    )
    return app, patch_http(FakeHttpMcp())


async def test_mcp_command_lists_tools_connects_and_reloads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, patch_http: Any
) -> None:
    app, _fake = build_with_remote(tmp_path, monkeypatch, patch_http)
    router = SlashCommandRouter(app)
    assert COMMANDS["mcp"].method == "_cmd_mcp"

    listing = (await router.run("/mcp")).message
    assert "remote  http  on_demand  disconnected  0 tool(s)" in listing
    assert "off  stdio  on_demand  disabled  0 tool(s)" in listing
    assert "config error:" in listing
    lazy = (await router.run("/mcp tools remote")).message
    assert lazy.startswith("mcp__remote__activate  Connect to MCP server 'remote'")
    assert "mcp__remote__call  " in lazy
    assert "mcp__remote__" not in (await router.run("/mcp tools off")).message

    connected = (await router.run("/mcp connect remote")).message

    assert connected == "Connected 'remote' (1 tools): mcp__remote__echo"
    assert (await router.run("/mcp tools remote")).message == (
        "mcp__remote__echo  MCP tool 'echo' from server 'remote'."
    )
    assert "mcp__remote__echo" in (await router.run("/mcp tools")).message
    assert (
        "remote  http  on_demand  connected  1 tool(s)"
        in (await router.run("/mcp")).message
    )
    assert "mcp__remote__echo" in app.session.tools.names()
    assert (await router.run("/mcp reconnect remote")).message.startswith("Reconnected")
    assert (await router.run("/mcp disconnect remote")).message == (
        "Disconnected MCP server 'remote'."
    )
    assert (await router.run("/mcp disconnect remote")).message == (
        "'remote' is not connected."
    )
    assert "mcp__remote__activate" in app.session.tools.names()

    reloaded = (await router.run("/mcp reload")).message

    assert reloaded.startswith("Reloaded remote  http  on_demand  disconnected")
    assert "config error:" in reloaded
    for line in ("/mcp bogus", "/mcp connect", "/mcp disconnect"):
        assert (await router.run(line)).message.startswith("Usage: /mcp")
    assert (await router.run("/mcp connect nope")).message == (
        "Unknown MCP server 'nope'."
    )
    assert "disabled" in (await router.run("/mcp connect off")).message


async def test_mcp_command_reports_connection_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, patch_http: Any
) -> None:
    _app, fake = build_with_remote(tmp_path, monkeypatch, patch_http)
    fake.failures["initialize"] = httpx.Response(401, text="denied")
    router = SlashCommandRouter(_app)

    message = (await router.run("/mcp connect remote")).message

    assert message == "Failed to connect 'remote': initialize failed: HTTP 401: denied"
    assert (
        "error: initialize failed: HTTP 401: denied"
        in (await router.run("/mcp")).message
    )


async def test_mcp_command_without_manager_explains() -> None:
    router = SimpleNamespace(
        runtime=SimpleNamespace(mcp_manager=None, mcp_diagnostics=None)
    )

    assert "not configured" in (await handle_mcp(router, [])).message  # type: ignore[arg-type]

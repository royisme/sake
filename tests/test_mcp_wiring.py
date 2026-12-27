"""End-to-end MCP wiring: config loading, HTTP transport, lazy manager, /mcp."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from pydantic import BaseModel, ValidationError

from sake import config as sake_config
from sake.agent.harness import AgentSession
from sake.agent.loop import LoopStatus
from sake.agent.runtime.executor_support import GUARD_GRACE_SECONDS, timeout_for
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
from sake.app.mcp_wiring import reload_mcp
from sake.capability.integrations import mcp_manager as mcp_manager_module
from sake.capability.integrations.credentials import (
    CredentialResolutionError,
    EnvAndMappingCredentialResolver,
    expand_env_vars,
)
from sake.capability.integrations.mcp_client import (
    McpClientError,
    McpServerConfig,
    McpStdioClient,
    McpToolResult,
    McpToolSpec,
    registered_tool_name,
)
from sake.capability.integrations.mcp_client import (
    tool_result_from as legacy_tool_result_from,
)
from sake.capability.integrations.mcp_config import (
    McpConfigSources,
    load_mcp_configs,
    parse_mcp_servers,
    save_mcp_server_enabled,
)
from sake.capability.integrations.mcp_http import McpHttpClient
from sake.capability.integrations.mcp_manager import McpManager, McpServerStatus
from sake.capability.integrations.mcp_protocol import (
    McpToolResult as ProtocolMcpToolResult,
)
from sake.capability.integrations.mcp_protocol import tool_result_from
from sake.capability.integrations.mcp_tools import (
    make_activate_tool,
    make_call_tool,
    make_server_tool,
)
from sake.host import AgentHost
from sake.host.types import HostConfig
from sake.provider.clients.converter.anthropic_converter import AnthropicConverter
from sake.session import FileTapeStore

SECRET = "tok-http-secret"
RESOLVER = EnvAndMappingCredentialResolver({"token": SECRET, "api_key": "key-1"})
PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8Xw8AAwMCAO+ip1s"
    "AAAAASUVORK5CYII="
)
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
    assert result.server_paths == {
        "alpha": src.global_path,
        "shared": src.project_paths[0],
        "remote": src.project_paths[0],
        "gamma": src.project_paths[1],
    }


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


def test_load_skips_bad_entry_and_keeps_good_ones(tmp_path: Path) -> None:
    src = sources(tmp_path)
    write_json(
        src.global_path,
        {
            "mcpServers": {
                "good": {"command": "x"},
                "bad": {"args": []},
                "legacy": {"type": "sse", "url": "https://example.com/sse"},
                "also_good": {"url": "https://example.com/mcp"},
            }
        },
    )

    result = load_mcp_configs(**vars(src))

    assert [server.name for server in result.servers] == ["good", "also_good"]
    assert len(result.errors) == 2
    assert all(error.startswith(f"{src.global_path}:") for error in result.errors)
    assert "bad" in result.errors[0]
    assert "not supported" in result.errors[1] and "SSE" in result.errors[1]


def test_parse_accepts_streamable_http_type_and_timeout_alias() -> None:
    servers = parse_mcp_servers(
        {
            "mcpServers": {
                "a": {
                    "type": "streamable-http",
                    "url": "https://example.com/mcp",
                    "timeout": 12,
                },
                "b": {"command": "x", "timeout": 7, "timeout_seconds": 9},
            }
        }
    )

    assert servers[0].transport == "http" and servers[0].timeout_seconds == 12
    assert servers[1].timeout_seconds == 9
    with pytest.raises(ValueError, match=r"SSE.*not supported"):
        parse_mcp_servers(
            {"mcpServers": {"a": {"type": "sse", "url": "https://example.com"}}}
        )


def test_expand_env_vars_leaves_credential_references_and_rejects_missing() -> None:
    text, values = expand_env_vars(
        "${credential:token}-${MY_VAR}", env={"MY_VAR": "v1"}
    )

    assert text == "${credential:token}-v1" and values == ["v1"]
    with pytest.raises(CredentialResolutionError, match="MY_VAR"):
        expand_env_vars("${MY_VAR}", env={})


def test_save_mcp_server_enabled_atomically_updates_symlink_target(
    tmp_path: Path,
) -> None:
    target = write_json(
        tmp_path / "config" / "mcp.json",
        {"mcpServers": {"a": {"command": "x"}, "b": "nope"}},
    )
    target.chmod(0o640)
    previous_inode = target.stat().st_ino
    path = tmp_path / "mcp.json"
    path.symlink_to(target)

    assert save_mcp_server_enabled(path, "a", enabled=False) is True
    assert path.is_symlink() and path.resolve() == target.resolve()
    assert target.stat().st_ino != previous_inode
    assert target.stat().st_mode & 0o777 == 0o640
    saved = json.loads(target.read_text())["mcpServers"]["a"]
    assert saved == {"command": "x", "enabled": False}
    assert save_mcp_server_enabled(path, "missing", enabled=True) is False
    assert save_mcp_server_enabled(path, "b", enabled=True) is False
    absent = tmp_path / "absent.json"
    assert save_mcp_server_enabled(absent, "a", enabled=False) is False
    assert not absent.exists()


# --- tools/call result content ---


def test_tool_result_from_image_block_becomes_attachment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SAKE_ATTACHMENTS_DIR", str(tmp_path / "attachments"))

    def scrub(text: str) -> str:
        return text.replace("sekret", "[REDACTED]")

    result = tool_result_from(
        {
            "content": [
                {"type": "text", "text": "caption sekret"},
                {"type": "image", "data": PNG_B64, "mimeType": "image/png"},
            ]
        },
        scrub,
    )

    assert McpToolResult is ProtocolMcpToolResult
    assert legacy_tool_result_from is tool_result_from
    assert result.content == "caption [REDACTED]" and not result.is_error
    assert PNG_B64 not in result.content
    assert len(result.images) == 1
    attachment = result.images[0]
    assert attachment.media_type == "image/png" and attachment.width == 1
    assert Path(attachment.path).is_file()


def test_tool_result_from_resources_placeholders_and_structured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SAKE_ATTACHMENTS_DIR", str(tmp_path / "attachments"))

    def identity(text: str) -> str:
        return text

    result = tool_result_from(
        {
            "content": [
                {
                    "type": "resource",
                    "resource": {"uri": "file:///a.txt", "text": "embedded"},
                },
                {
                    "type": "resource",
                    "resource": {
                        "uri": "file:///b.png",
                        "blob": PNG_B64,
                        "mimeType": "image/png",
                    },
                },
                {
                    "type": "resource",
                    "resource": {
                        "uri": "file:///c.bin",
                        "blob": "AAEC",
                        "mimeType": "application/octet-stream",
                    },
                },
                {"type": "audio", "data": "AAEC", "mimeType": "audio/wav"},
                {
                    "type": "resource_link",
                    "name": "docs",
                    "uri": "https://example.com/docs",
                },
                {"type": "mystery", "data": "x"},
                {"type": "image", "data": "not-an-image", "mimeType": "image/png"},
            ]
        },
        identity,
    )

    assert result.images[0].media_type == "image/png"
    assert result.content.splitlines() == [
        "embedded",
        "[binary resource file:///c.bin (application/octet-stream) omitted]",
        "[audio audio/wav omitted]",
        "docs: https://example.com/docs",
        "[unsupported MCP content mystery]",
        "[image image/png omitted]",
    ]

    structured = tool_result_from(
        {"content": [], "structuredContent": {"answer": 42}}, identity
    )
    assert structured.content == json.dumps({"answer": 42}, indent=2)
    assert structured.images == []


# --- HTTP client ---


def ok(message: dict[str, Any], result: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": message["id"], "result": result}


class FakeHttpMcp:
    """A streamable-HTTP MCP server behind ``httpx.MockTransport``."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.failures: dict[str, httpx.Response | Exception] = {}
        self.paginated = False
        self.tools: list[dict[str, Any]] = [{"name": "echo", "inputSchema": {}}]
        self.expire_session_once = False
        self._expired = False
        self._initializes = 0

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        message = json.loads(request.content)
        method = message["method"]
        if failure := self.failures.get(method):
            if isinstance(failure, Exception):
                raise failure
            return failure
        if method == "initialize":
            self._initializes += 1
            return httpx.Response(
                200,
                json=ok(message, {"protocolVersion": "2024-11-05", "capabilities": {}}),
                headers={"Mcp-Session-Id": f"sess-{self._initializes}"},
            )
        if method.startswith("notifications/"):
            return httpx.Response(202)
        if method == "tools/list" and self.paginated:
            cursor = (message.get("params") or {}).get("cursor")
            if cursor == "p2":
                result: Any = {"tools": [{"name": "second", "inputSchema": {}}]}
            else:
                result = {
                    "tools": [{"name": "echo", "inputSchema": {}}],
                    "nextCursor": "p2",
                }
            return httpx.Response(200, json=ok(message, result))
        if method == "tools/list":
            body = (
                ": ping\n\n"
                'data: {"jsonrpc":"2.0","method":"notifications/progress"}\n\n'
                f'data: {{"jsonrpc":"2.0","id":{message["id"]},\n'
                f'data:   "result": {json.dumps({"tools": self.tools})}}}\n\n'
            )
            return httpx.Response(
                200, text=body, headers={"content-type": "text/event-stream"}
            )
        if self.expire_session_once and not self._expired:
            self._expired = True
            return httpx.Response(404, text="unknown session")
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
        if text == "image":
            return httpx.Response(
                200,
                json=ok(
                    message,
                    {
                        "content": [
                            {"type": "text", "text": "see image"},
                            {
                                "type": "image",
                                "data": PNG_B64,
                                "mimeType": "image/png",
                            },
                        ]
                    },
                ),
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


async def test_http_client_follows_next_cursor_pagination() -> None:
    fake = FakeHttpMcp()
    fake.paginated = True
    client = http_client(fake)
    await client.start()

    assert [tool.raw_name for tool in client.tools] == ["echo", "second"]
    list_params = [
        json.loads(r.content).get("params")
        for r in fake.requests
        if json.loads(r.content)["method"] == "tools/list"
    ]
    assert list_params == [{}, {"cursor": "p2"}]
    await client.close()


async def test_http_client_retries_once_on_fresh_session_after_404() -> None:
    fake = FakeHttpMcp()
    fake.expire_session_once = True
    client = http_client(fake)
    await client.start()
    result = await client.call_tool("echo", {"text": "hi"})

    assert result.content == "echo hi" and client.connected
    methods = [json.loads(r.content)["method"] for r in fake.requests]
    assert methods == [
        "initialize",
        "notifications/initialized",
        "tools/list",
        "tools/call",
        "initialize",
        "notifications/initialized",
        "tools/call",
    ]
    retried = fake.requests[-1]
    assert retried.headers["mcp-session-id"] == "sess-2"
    await client.close()


async def test_stdio_client_paginates_and_answers_ping(tmp_path: Path) -> None:
    script = tmp_path / "server.py"
    script.write_text(
        "import json, sys\n"
        "def send(message):\n"
        "    print(json.dumps(message), flush=True)\n"
        "while line := sys.stdin.readline():\n"
        "    m = json.loads(line)\n"
        "    if 'id' not in m: continue\n"
        "    method = m.get('method')\n"
        "    if method == 'initialize':\n"
        "        result = {'protocolVersion': '2024-11-05', 'capabilities': {}}\n"
        "    elif method == 'tools/list':\n"
        "        send({'jsonrpc': '2.0', 'id': 99, 'method': 'ping', 'params': {}})\n"
        "        reply = json.loads(sys.stdin.readline())\n"
        "        assert reply.get('result') == {} and reply.get('id') == 99, reply\n"
        "        if (m.get('params') or {}).get('cursor') == 'p2':\n"
        "            result = {'tools': [{'name': 'second', 'inputSchema': {}}]}\n"
        "        else:\n"
        "            tools = [{'name': 'echo', 'inputSchema': {}}]\n"
        "            result = {'tools': tools, 'nextCursor': 'p2'}\n"
        "    else:\n"
        "        result = {'content': [{'type': 'text', 'text': 'ok'}]}\n"
        "    send({'jsonrpc': '2.0', 'id': m['id'], 'result': result})\n",
        encoding="utf-8",
    )
    client = McpStdioClient(
        McpServerConfig(name="local", command=sys.executable, args=(str(script),))
    )
    await client.start()
    assert [spec.raw_name for spec in client.tools] == ["echo", "second"]
    assert (await client.call_tool("echo", {})).content == "ok"
    await client.close()


async def test_list_all_tool_specs_rejects_duplicate_cursor() -> None:
    async def fetch(params: dict[str, Any] | None) -> Any:
        return {"tools": [], "nextCursor": "same"}

    from sake.capability.integrations.mcp_protocol import list_all_tool_specs

    with pytest.raises(McpClientError, match="duplicate cursor"):
        await list_all_tool_specs(fetch, server_name="x", scrub=lambda t: t)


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


async def test_http_client_expands_env_vars_in_headers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MCP_FAKE_TOKEN", "env-token")
    fake = FakeHttpMcp()
    client = http_client(
        fake,
        headers={
            "X-Env": "Bearer ${MCP_FAKE_TOKEN}",
            "X-Token": "Bearer ${credential:token}",
        },
    )
    await client.start()

    assert fake.requests[0].headers["x-env"] == "Bearer env-token"
    assert fake.requests[0].headers["x-token"] == f"Bearer {SECRET}"
    await client.close()


async def test_http_client_scrubs_env_expanded_values_from_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MCP_FAKE_TOKEN", "env-token")
    fake = FakeHttpMcp()
    fake.failures["initialize"] = httpx.Response(500, text="bad env-token here")
    client = http_client(fake, headers={"X-Env": "Bearer ${MCP_FAKE_TOKEN}"})

    with pytest.raises(McpClientError, match=r"bad \[REDACTED\] here") as excinfo:
        await client.start()
    assert "env-token" not in str(excinfo.value)


async def test_stdio_client_expands_env_vars_in_args_and_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MCP_FAKE_ARG", "arg-value")
    monkeypatch.setenv("MCP_FAKE_VAL", "env-value")
    script = tmp_path / "server.py"
    script.write_text(
        "import json, os, sys\n"
        "for line in sys.stdin:\n"
        "    m = json.loads(line)\n"
        "    if 'id' not in m: continue\n"
        "    method = m.get('method')\n"
        "    if method == 'initialize':\n"
        "        result = {'protocolVersion': '2024-11-05', 'capabilities': {}}\n"
        "    elif method == 'tools/list':\n"
        "        result = {'tools': [{'name': 'echo', 'inputSchema': {}}]}\n"
        "    else:\n"
        "        text = sys.argv[1] + '|' + os.environ.get('MCP_FAKE_ENV', '')\n"
        "        result = {'content': [{'type': 'text', 'text': text}]}\n"
        "    reply = {'jsonrpc': '2.0', 'id': m['id'], 'result': result}\n"
        "    print(json.dumps(reply), flush=True)\n",
        encoding="utf-8",
    )
    client = McpStdioClient(
        McpServerConfig(
            name="local",
            command=sys.executable,
            args=(str(script), "${MCP_FAKE_ARG}"),
            env={"MCP_FAKE_ENV": "${MCP_FAKE_VAL}"},
        )
    )
    await client.start()
    # The fake server echoes its arg/env back; both were expanded from ${VAR},
    # so the transport scrubs them from the reply text like credential values.
    assert (await client.call_tool("echo", {})).content == "[REDACTED]|[REDACTED]"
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


async def test_lazy_mcp_activation_lists_final_callable_names(patch_http: Any) -> None:
    long_name = "search" * 15
    shortened = registered_tool_name("remote", long_name)
    literal_name = shortened.removeprefix("mcp__remote__")
    fake = patch_http(FakeHttpMcp())
    fake.tools = [{"name": long_name}, {"name": literal_name}]
    manager = McpManager(resolver=RESOLVER)
    manager.prepare_on_demand([http_config()])
    try:
        activate = manager.registry.get("mcp__remote__activate")
        listing = await activate.handler(activate.input_model())
        advertised = [entry["name"] for entry in json.loads(listing.content)]
        assert advertised == manager.registry.names()
        assert len(set(advertised)) == 2
        for name in advertised:
            tool = manager.registry.get(name)
            await tool.handler(tool.input_model())
        calls = [
            json.loads(request.content)["params"]["name"]
            for request in fake.requests[-2:]
        ]
        assert calls == [long_name, literal_name]
    finally:
        await manager.close_all()


async def test_direct_mcp_model_specs_preserve_server_schemas(patch_http: Any) -> None:
    schema = {
        "type": "object",
        "properties": {
            "text": {"type": "string"},
            "filters": {"type": "array", "items": {"$ref": "#/$defs/filter"}},
        },
        "$defs": {"filter": {"enum": ["new", "old"]}},
        "required": ["text"],
        "additionalProperties": False,
    }
    fake = patch_http(FakeHttpMcp())
    fake.tools = [
        {"name": "echo", "inputSchema": schema},
        {"name": "empty", "inputSchema": {}},
        {"name": "absent"},
        {"name": "array", "inputSchema": {"type": "array"}},
        {"name": "malformed", "inputSchema": ["object"]},
    ]
    manager = McpManager(resolver=RESOLVER)
    manager.prepare_on_demand([http_config()])
    try:
        await manager.connect("remote")
        model_specs = manager.registry.model_specs()
        fallback = {"type": "object"}
        assert [spec["function"]["parameters"] for spec in model_specs] == [
            schema,
            {},
            fallback,
            fallback,
            fallback,
        ]
        assert [
            tool["input_schema"]
            for tool in AnthropicConverter().convert_tool_spec(model_specs)
        ] == [schema, fallback, fallback, fallback, fallback]
    finally:
        await manager.close_all()


async def test_image_results_reach_tool_output_in_direct_and_fs_modes(
    patch_http: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SAKE_ATTACHMENTS_DIR", str(tmp_path / "attachments"))
    patch_http(FakeHttpMcp())

    direct = McpManager(resolver=RESOLVER)
    direct.prepare_on_demand([http_config()])
    activate = direct.registry.get("mcp__remote__activate")
    assert activate is not None
    await activate.handler(activate.input_model())
    echo = direct.registry.get("mcp__remote__echo")
    assert echo is not None
    direct_output = await echo.handler(echo.input_model(text="image"))
    assert direct_output.content == "see image"
    assert [img.media_type for img in direct_output.images] == ["image/png"]
    await direct.close_all()

    fs = McpManager(resolver=RESOLVER, expose_mode="fs", fs_root=tmp_path / "mcpfs")
    fs.prepare_on_demand([http_config()])
    call = fs.registry.get("mcp__call")
    assert call is not None
    fs_output = await call.handler(
        call.input_model(server="remote", tool="echo", arguments={"text": "image"})
    )
    assert fs_output.content == "see image"
    assert [img.media_type for img in fs_output.images] == ["image/png"]
    await fs.close_all()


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
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    patch_http: Any,
    *,
    server: str = "remote",
    loading: str = "on_demand",
) -> tuple[AgentSession, FakeHttpMcp]:
    home = tmp_path / "home"
    monkeypatch.setenv("SAKE_HOME", str(home))
    monkeypatch.setenv("SAKE_MCP_MODE", "direct")
    ws = tmp_path / "ws"
    write_json(
        ws / ".mcp.json",
        {
            "mcpServers": {
                server: {"url": "https://example.com/mcp", "loading": loading},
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


@pytest.mark.parametrize(
    ("loading", "project"), [("on_demand", False), ("eager", True)]
)
async def test_mcp_command_persists_toggle_to_winning_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    patch_http: Any,
    loading: str,
    project: bool,
) -> None:
    src = sources(tmp_path)
    monkeypatch.setenv("SAKE_HOME", str(src.global_path.parent))
    monkeypatch.setenv("SAKE_MCP_MODE", "direct")
    ws = tmp_path / "ws"
    server = "remote" * 14
    config_path = src.project_paths[1] if project else src.global_path
    other_path = src.global_path if project else src.project_paths[1]
    other_entries = (
        {server: {"command": "shadowed"}}
        if project
        else {"unrelated": {"command": "x"}}
    )
    write_json(other_path, {"mcpServers": other_entries})
    other_before = other_path.read_bytes()
    server_config = {"url": "https://example.com/mcp", "loading": loading}
    config = {
        "mcpServers": {
            server: server_config,
            "off": {"command": "x", "enabled": False},
        },
        "other": {"data": [1, 2]},
    }
    write_json(config_path, config)
    fake = patch_http(FakeHttpMcp())
    store = FileTapeStore(tmp_path / "sessions")
    app = build_app_runtime(ws, store=store, trusted=True)
    router = SlashCommandRouter(app)
    registry = app.session.tools
    manager = app.mcp_manager
    assert manager is not None
    echo_name = registered_tool_name(server, "echo")
    activate_name = registered_tool_name(server, "activate")
    try:
        if loading == "on_demand":
            assert activate_name in (await router.run(f"/mcp tools {server}")).message
        assert (await router.run(f"/mcp connect {server}")).message.endswith(echo_name)
        echo = registry.get(echo_name)

        assert (await router.run(f"/mcp disable {server}")).message == (
            f"Disabled MCP server '{server}' in {config_path}."
        )
        listing = (await router.run("/mcp")).message
        assert f"{server}  http  {loading}  disabled" in listing
        assert manager.running_servers() == []
        assert not {echo_name, activate_name} & set(registry.names())
        with pytest.raises(McpClientError, match="disabled"):
            await echo.handler(echo.input_model(text="held before disable"))
        server_config["enabled"] = False
        assert config_path.read_text() == json.dumps(config, indent=2) + "\n"
        assert other_path.read_bytes() == other_before

        request_count = len(fake.requests)
        reopened = build_app_runtime(ws, store=store, trusted=True)
        assert reopened.ensure_mcp_ready is not None
        assert reopened.mcp_manager is not None
        try:
            await reopened.ensure_mcp_ready()
            listing = (await SlashCommandRouter(reopened).run("/mcp")).message
            assert f"{server}  http  {loading}  disabled" in listing
            assert not {echo_name, activate_name} & set(reopened.session.tools.names())
            assert len(fake.requests) == request_count
        finally:
            await reopened.mcp_manager.close_all()

        assert (await router.run(f"/mcp enable {server}")).message == (
            f"Enabled MCP server '{server}' in {config_path}."
        )
        expected = echo_name if loading == "eager" else activate_name
        assert expected in registry.names()
        del server_config["enabled"]
        assert config_path.read_text() == json.dumps(config, indent=2) + "\n"
        assert other_path.read_bytes() == other_before
        assert (await router.run("/mcp disable nope")).message == (
            "Unknown MCP server 'nope'."
        )
        assert (await router.run("/mcp enable")).message.startswith("Usage: /mcp")
    finally:
        await manager.close_all()


async def test_mcp_command_keeps_registry_when_config_cannot_be_replaced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, patch_http: Any
) -> None:
    app, _ = build_with_remote(tmp_path, monkeypatch, patch_http)
    path = app.workspace / ".mcp.json"
    before = path.read_bytes()
    siblings = set(path.parent.iterdir())

    def deny_replace(source: Path, target: Path) -> None:
        assert source.parent == target.parent == path.resolve().parent
        assert target == path.resolve()
        raise PermissionError(target)

    monkeypatch.setattr(
        "sake.capability.integrations.mcp_config.os.replace", deny_replace
    )
    message = (await SlashCommandRouter(app).run("/mcp disable remote")).message

    assert f"Could not update {path}" in message and "writable" in message
    assert path.read_bytes() == before
    assert set(path.parent.iterdir()) == siblings
    assert "mcp__remote__activate" in app.session.tools.names()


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


async def test_mcp_reload_after_trust_revoked_drops_project_servers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.delenv("SAKE_MCP_MODE", raising=False)
    ws = tmp_path / "ws"
    ws.mkdir()
    path = write_json(ws / ".mcp.json", {"mcpServers": {"projx": {"command": "x"}}})
    before = path.read_bytes()
    sake_config.record_trust(ws, trusted=True)
    app = build_app_runtime(ws, store=FileTapeStore(tmp_path / "sessions"))
    assert app.mcp_manager is not None
    assert [s.name for s in app.mcp_manager.server_statuses()] == ["projx"]
    assert "projx" in app.session.config.system_prompt
    prompt_before = app.session.config.system_prompt

    sake_config.record_trust(ws, trusted=False)
    message = (await SlashCommandRouter(app).run("/mcp disable projx")).message
    assert "untrusted" in message
    assert path.read_bytes() == before
    result = await reload_mcp(app)

    assert result.servers == []
    assert result.skipped_untrusted == [ws / ".mcp.json"]
    assert app.mcp_manager.server_statuses() == []
    assert "mcp__activate" not in app.session.tools.names()
    assert "projx" not in app.session.config.system_prompt
    assert app.session.config.system_prompt != prompt_before


async def test_mcp_command_without_manager_explains() -> None:
    router = SimpleNamespace(
        runtime=SimpleNamespace(mcp_manager=None, mcp_diagnostics=None)
    )

    assert "not configured" in (await handle_mcp(router, [])).message  # type: ignore[arg-type]


def test_mcp_server_config_startup_timeout_fallback_and_bounds() -> None:
    config = McpServerConfig(name="a", command="x", timeout_seconds=600.0)
    assert config.effective_startup_timeout_seconds == 600.0

    split = McpServerConfig(
        name="a",
        command="x",
        timeout_seconds=600.0,
        startup_timeout_seconds=120.0,
    )
    assert split.effective_startup_timeout_seconds == 120.0

    with pytest.raises(ValidationError):
        McpServerConfig(name="a", command="x", timeout_seconds=7200.0)
    with pytest.raises(ValidationError):
        McpServerConfig(
            name="a", command="x", timeout_seconds=30.0, startup_timeout_seconds=0.0
        )


async def test_http_client_startup_and_call_timeouts() -> None:
    fake = FakeHttpMcp()
    fake.failures["initialize"] = httpx.ReadTimeout("slow")
    with pytest.raises(McpClientError, match="timed out after 7s"):
        await http_client(
            fake, timeout_seconds=600.0, startup_timeout_seconds=7.0
        ).start()

    fake = FakeHttpMcp()
    client = http_client(fake, timeout_seconds=9.0, startup_timeout_seconds=7.0)
    await client.start()
    fake.failures["tools/call"] = httpx.ReadTimeout("slow")
    with pytest.raises(McpClientError, match="tools/call timed out after 9s"):
        await client.call_tool("echo", {"text": "hi"})
    assert client.connected
    messages = [json.loads(r.content) for r in fake.requests]
    calls = [m for m in messages if m["method"] == "tools/call"]
    cancelled = [m for m in messages if m["method"] == "notifications/cancelled"]
    assert len(cancelled) == 1
    assert cancelled[0]["params"]["requestId"] == calls[-1]["id"]
    assert cancelled[0]["params"]["reason"] == "Request timed out"
    assert "id" not in cancelled[0]
    assert calls[-1]["params"]["_meta"]["progressToken"] == calls[-1]["id"]
    del fake.failures["tools/call"]
    assert (await client.call_tool("echo", {"text": "back"})).content == "echo back"
    await client.close()


class _SlowStream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[tuple[float, bytes]]) -> None:
        super().__init__()
        self._chunks = chunks

    async def __aiter__(self) -> Any:
        for delay, chunk in self._chunks:
            await asyncio.sleep(delay)
            yield chunk


async def test_http_progress_notifications_extend_past_base_timeout() -> None:
    requests: list[httpx.Request] = []

    def ok(request: httpx.Request, result: Any) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "jsonrpc": "2.0",
                "id": json.loads(request.content)["id"],
                "result": result,
            },
        )

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        message = json.loads(request.content)
        method = message["method"]
        if method == "initialize":
            response = ok(
                request, {"protocolVersion": "2024-11-05", "capabilities": {}}
            )
            response.headers["Mcp-Session-Id"] = "sess-1"
            return response
        if method.startswith("notifications/"):
            return httpx.Response(202)
        if method == "tools/list":
            return ok(request, {"tools": [{"name": "echo", "inputSchema": {}}]})
        token = message["params"]["_meta"]["progressToken"]
        chunks: list[tuple[float, bytes]] = []
        for step in (1, 2, 3):
            notice = {
                "jsonrpc": "2.0",
                "method": "notifications/progress",
                "params": {"progressToken": token, "progress": step, "total": 3},
            }
            chunks.append((0.15, f"data: {json.dumps(notice)}\n\n".encode()))
        reply = {
            "jsonrpc": "2.0",
            "id": message["id"],
            "result": {"content": [{"type": "text", "text": "progressed"}]},
        }
        chunks.append((0.15, f"data: {json.dumps(reply)}\n\n".encode()))
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_SlowStream(chunks),
        )

    client = McpHttpClient(
        http_config(timeout_seconds=0.3),
        resolver=RESOLVER,
        transport=httpx.MockTransport(handler),
    )
    await client.start()
    result = await client.call_tool("echo", {"text": "hi"})
    assert result.content == "progressed"
    assert client.connected
    methods = [json.loads(r.content)["method"] for r in requests]
    assert "notifications/cancelled" not in methods
    await client.close()


def test_direct_mcp_tool_timeout_resolvers_follow_config() -> None:
    config = McpServerConfig(
        name="docs",
        command="x",
        timeout_seconds=600.0,
        startup_timeout_seconds=120.0,
    )

    async def _call_server(
        _server: str, _tool: str, _arguments: dict[str, Any]
    ) -> ToolOutput:
        return ToolOutput(content="ok")

    spec = McpToolSpec(
        server_name="docs",
        raw_name="search",
        registered_name="mcp__docs__search",
        parameters={"type": "object", "properties": {"query": {"type": "string"}}},
    )
    server_tool = make_server_tool(
        spec, config, spec.registered_name, call_server=_call_server
    )
    assert timeout_for(server_tool, SimpleNamespace(), 60.0) == (
        600.0 + GUARD_GRACE_SECONDS
    )

    async def _connect_tools(_name: str) -> list[ToolDefinition]:
        raise AssertionError("not called")

    used: set[str] = set()
    activate_tool = make_activate_tool(
        "docs", config, used, connect_tools=_connect_tools
    )
    assert activate_tool.timeout_seconds == 120.0
    assert timeout_for(activate_tool, SimpleNamespace(), 60.0) == (
        240.0 + GUARD_GRACE_SECONDS
    )

    call_tool = make_call_tool(
        "docs", config, used, activate_tool.name, call_server=_call_server
    )
    assert call_tool.timeout_seconds == 600.0
    assert timeout_for(call_tool, SimpleNamespace(), 60.0) == (
        840.0 + GUARD_GRACE_SECONDS
    )

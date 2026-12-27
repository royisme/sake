"""Unit and stdio-subprocess integration tests for capability integrations."""

from __future__ import annotations

import asyncio
import json
import re
import sys
from pathlib import Path

import pytest

from sake.agent.tools.types import (
    ToolExecutionError,
    ToolPermission,
    ToolSideEffect,
)
from sake.capability.integrations.credentials import (
    REDACTED,
    CredentialResolutionError,
    EnvAndMappingCredentialResolver,
    expand_credentials,
    scrub_resolved_secrets,
)
from sake.capability.integrations.lsp_stdio import (
    LSP_METHODS,
    LspDefinitionInput,
    LspError,
    LspReferencesInput,
    LspRouter,
    LspServerConfig,
    LspSymbolsInput,
    create_lsp_tools,
)
from sake.capability.integrations.mcp_client import (
    McpClientError,
    McpServerConfig,
    McpStdioClient,
    registered_tool_name,
)
from sake.capability.integrations.mcp_manager import McpCallInput, McpManager

SECRET = "tok-9f3a-super-secret"

FAKE_MCP_SERVER = """
import json
import os
import sys
import time

args = sys.argv[1:]
marker = args[args.index("--marker") + 1] if "--marker" in args else None
if marker:
    open(marker, "w").close()
token = os.environ.get("FAKE_TOKEN", "")
mode = args[args.index("--mode") + 1] if "--mode" in args else "serve"
if mode == "crash":
    sys.stderr.write("bad token " + token + "\\n")
    sys.stderr.flush()
    time.sleep(0.3)
    sys.exit(7)

TOOLS = [
    {
        "name": "echo",
        "description": "Echo text back",
        "inputSchema": {
            "type": "object",
            "properties": {"text": {"type": "string", "description": "Text"}},
            "required": ["text"],
        },
    },
    {"name": "leak env", "description": "Return the token", "inputSchema": {}},
    {"name": "fail", "description": "Always fails", "inputSchema": {}},
    {"name": "slow", "description": "Answers late", "inputSchema": {}},
]


def send(message):
    sys.stdout.write(json.dumps(message) + "\\n")
    sys.stdout.flush()


for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    message = json.loads(line)
    method = message.get("method")
    if method == "notifications/initialized":
        continue
    if method == "initialize":
        if mode == "slow_initialize":
            time.sleep(1.2)
        result = {"protocolVersion": "2024-11-05", "capabilities": {}, "serverInfo": {}}
    elif method == "tools/list":
        result = {"tools": TOOLS}
    elif method == "tools/call":
        params = message.get("params") or {}
        arguments = params.get("arguments") or {}
        name = params.get("name")
        if name == "echo":
            result = {"content": [{"type": "text", "text": str(arguments["text"])}]}
        elif name == "leak env":
            result = {"content": [{"type": "text", "text": token}]}
        elif name == "slow":
            time.sleep(1.5)
            result = {"content": [{"type": "text", "text": "late"}]}
        else:
            result = {
                "content": [{"type": "text", "text": "denied for " + token}],
                "isError": True,
            }
    else:
        result = {}
    send({"jsonrpc": "2.0", "id": message["id"], "result": result})
"""

THREADED_MCP_SERVER = """
import json
import sys
import threading
import time

log = sys.argv[1]
lock = threading.Lock()


def record(entry):
    with open(log, "a", encoding="utf-8") as handle:
        handle.write(entry + "\\n")


def send(message):
    with lock:
        sys.stdout.write(json.dumps(message) + "\\n")
        sys.stdout.flush()


def text_result(text):
    return {"content": [{"type": "text", "text": text}]}


def reply(message, result):
    send({"jsonrpc": "2.0", "id": message["id"], "result": result})


def handle_call(message):
    params = message.get("params") or {}
    name = params.get("name")
    if name == "slow":
        time.sleep(2.0)
        reply(message, text_result("late"))
        record("late-reply")
        return
    if name == "progressing":
        token = (params.get("_meta") or {}).get("progressToken")
        record(f"token {token}")
        for step in (1, 2, 3):
            time.sleep(0.4)
            send({
                "jsonrpc": "2.0",
                "method": "notifications/progress",
                "params": {"progressToken": token, "progress": step},
            })
        reply(message, text_result("progressed"))
        return
    text = str((params.get("arguments") or {}).get("text", ""))
    reply(message, text_result(text))


TOOLS = [
    {"name": "echo", "inputSchema": {}},
    {"name": "slow", "inputSchema": {}},
    {"name": "progressing", "inputSchema": {}},
]
for line in sys.stdin:
    message = json.loads(line)
    method = message.get("method")
    if method == "notifications/cancelled":
        params = message.get("params") or {}
        record(f"cancelled {params.get('requestId')} {params.get('reason')}")
        continue
    if "id" not in message:
        continue
    if method == "initialize":
        result = {"protocolVersion": "2024-11-05", "capabilities": {}}
        reply(message, result)
    elif method == "tools/list":
        reply(message, {"tools": TOOLS})
    elif method == "tools/call":
        threading.Thread(target=handle_call, args=(message,), daemon=True).start()
"""


def threaded_client(tmp_path: Path) -> tuple[McpStdioClient, Path]:
    script = fake_server(tmp_path, THREADED_MCP_SERVER, "threaded_server.py")
    log = tmp_path / "server.log"
    config = McpServerConfig(
        name="alpha",
        command=sys.executable,
        args=(str(script), str(log)),
        timeout_seconds=1.0,
        startup_timeout_seconds=30.0,
    )
    return McpStdioClient(config), log


async def wait_for_log(log: Path, needle: str) -> str:
    for _ in range(100):
        if log.exists() and needle in log.read_text(encoding="utf-8"):
            return log.read_text(encoding="utf-8")
        await asyncio.sleep(0.05)
    raise AssertionError(f"{needle!r} never appeared in {log}")


FAKE_LSP_SERVER = """
import json
import sys
from pathlib import Path

args = sys.argv[1:]
log = args[args.index("--log") + 1] if "--log" in args else None


def record(entry):
    if log:
        with open(log, "a", encoding="utf-8") as handle:
            handle.write(entry + "\\n")


def read_message():
    headers = {}
    while True:
        line = sys.stdin.buffer.readline()
        if not line:
            return None
        if line in (b"\\r\\n", b"\\n"):
            break
        key, _, value = line.decode().partition(":")
        headers[key.strip().lower()] = value.strip()
    return json.loads(sys.stdin.buffer.read(int(headers["content-length"])))


def send(message):
    body = json.dumps(message).encode()
    sys.stdout.buffer.write(b"Content-Length: %d\\r\\n\\r\\n" % len(body) + body)
    sys.stdout.buffer.flush()


while True:
    message = read_message()
    if message is None:
        break
    method = message.get("method")
    params = message.get("params") or {}
    if method == "textDocument/didOpen":
        record("didOpen " + params["textDocument"]["languageId"])
    else:
        record(str(method))
    if "id" not in message:
        continue
    if method == "initialize":
        result = {"capabilities": {"definitionProvider": True}}
    elif method == "textDocument/definition":
        result = [
            {
                "uri": params["textDocument"]["uri"],
                "range": {
                    "start": {"line": 1, "character": 2},
                    "end": {"line": 1, "character": 5},
                },
            }
        ]
    elif method == "textDocument/references":
        result = [
            {
                "uri": params["textDocument"]["uri"],
                "range": {
                    "start": {"line": 4, "character": 0},
                    "end": {"line": 4, "character": 3},
                },
            },
            {
                "uri": (Path.cwd() / "other.py").as_uri(),
                "range": {
                    "start": {"line": 9, "character": 1},
                    "end": {"line": 9, "character": 2},
                },
            },
        ]
    elif method == "textDocument/hover":
        result = {"contents": {"kind": "markdown", "value": "hover:int"}}
    elif method == "textDocument/documentSymbol":
        result = [
            {
                "name": "alpha",
                "kind": 12,
                "range": {
                    "start": {"line": 3, "character": 4},
                    "end": {"line": 3, "character": 8},
                },
            }
        ]
    else:
        send(
            {
                "jsonrpc": "2.0",
                "id": message["id"],
                "error": {"code": -32601, "message": "unexpected"},
            }
        )
        continue
    send({"jsonrpc": "2.0", "id": message["id"], "result": result})
"""


def fake_server(tmp_path: Path, source: str, name: str) -> Path:
    path = tmp_path / name
    path.write_text(source, encoding="utf-8")
    return path


def mcp_config(
    script: Path,
    *,
    name: str = "alpha",
    loading: str = "eager",
    marker: Path | None = None,
    mode: str | None = None,
    timeout_seconds: float = 30.0,
    startup_timeout_seconds: float | None = None,
    token: str | None = "${credential:token}",
) -> McpServerConfig:
    args = [str(script)]
    if marker is not None:
        args += ["--marker", str(marker)]
    if mode is not None:
        args += ["--mode", mode]
    env = {"FAKE_TOKEN": token} if token is not None else {}
    return McpServerConfig(
        name=name,
        command=sys.executable,
        args=tuple(args),
        env=env,
        loading=loading,
        timeout_seconds=timeout_seconds,
        startup_timeout_seconds=startup_timeout_seconds,
    )


def test_expand_credentials_replaces_references_and_collects_secrets() -> None:
    resolver = EnvAndMappingCredentialResolver({"token": SECRET, "host": "example.com"})

    text, secrets = expand_credentials(
        "https://${credential:host}/${credential:token}", resolver
    )

    assert text == f"https://example.com/{SECRET}"
    assert secrets == ["example.com", SECRET]


def test_expand_credentials_missing_value_raises_without_secret() -> None:
    resolver = EnvAndMappingCredentialResolver({}, env={})

    with pytest.raises(CredentialResolutionError, match="credential 'token'"):
        expand_credentials("${credential:token}", resolver)


def test_resolver_prefers_mapping_over_environment() -> None:
    resolver = EnvAndMappingCredentialResolver(
        {"token": "mapped"}, env={"token": "env"}
    )

    assert resolver.resolve("token") == "mapped"


def test_scrub_resolved_secrets_redacts_longest_first_and_ignores_empty() -> None:
    text = f"a={SECRET} b={SECRET[:6]} c={SECRET}"

    scrubbed = scrub_resolved_secrets(text, [SECRET[:6], SECRET, ""])

    assert SECRET not in scrubbed
    assert SECRET[:6] not in scrubbed
    assert scrubbed == f"a={REDACTED} b={REDACTED} c={REDACTED}"


def test_registered_tool_name_sanitizes_and_prefixes() -> None:
    assert registered_tool_name("my server!", "do/thing") == "mcp__my_server___do_thing"


def test_registered_tool_name_hashes_full_names_with_the_same_truncated_prefix() -> (
    None
):
    tool = "x" * 100
    name = registered_tool_name("server", tool)
    assert re.fullmatch(r"mcp__server__x{42}_[0-9a-f]{8}", name)
    assert len(name) == 64
    assert registered_tool_name("server", tool) == name
    assert registered_tool_name("server", tool + "y") != name
    assert registered_tool_name("server", tool + "/") != registered_tool_name(
        "server", tool + "?"
    )


def test_lazy_mcp_names_remain_bounded_when_sanitized_names_collide() -> None:
    prefix = "x" * 48
    manager = McpManager()
    names = manager.prepare_on_demand(
        [McpServerConfig(name=prefix + char, command="fake") for char in "/?"]
    )

    assert len(names) == len(set(names)) == 4
    assert max(map(len, names)) == 64


async def test_reconcile_registers_eager_and_keeps_on_demand_dark(
    tmp_path: Path,
) -> None:
    script = fake_server(tmp_path, FAKE_MCP_SERVER, "mcp_server.py")
    eager_marker = tmp_path / "eager.started"
    lazy_marker = tmp_path / "lazy.started"
    manager = McpManager(resolver=EnvAndMappingCredentialResolver({"token": SECRET}))
    try:
        names = await manager.reconcile(
            [
                mcp_config(script, name="alpha", marker=eager_marker),
                mcp_config(
                    script, name="beta", loading="on_demand", marker=lazy_marker
                ),
            ]
        )

        assert eager_marker.exists()
        assert not lazy_marker.exists()
        assert manager.running_servers() == ["alpha"]
        assert "mcp__alpha__echo" in names
        assert "mcp__beta__activate" in names
        assert "mcp__beta__call" in names
        assert "mcp__alpha__leak_env" in names

        echo = manager.registry.get("mcp__alpha__echo")
        output = await echo.handler(echo.input_model(text="hi"))
        assert output.content == "hi"
        assert output.metadata["server"] == "alpha"

        activate = manager.registry.get("mcp__beta__activate")
        listing = await activate.handler(activate.input_model())
        assert lazy_marker.exists()
        assert "mcp__beta__echo" in listing.content
        assert "mcp__beta__echo" in manager.registry.names()
        assert manager.running_servers() == ["alpha", "beta"]
    finally:
        await manager.close_all()

    assert manager.running_servers() == []


async def test_on_demand_call_tool_connects_on_first_use(tmp_path: Path) -> None:
    script = fake_server(tmp_path, FAKE_MCP_SERVER, "mcp_server.py")
    marker = tmp_path / "lazy.started"
    manager = McpManager(resolver=EnvAndMappingCredentialResolver({"token": SECRET}))
    try:
        await manager.reconcile(
            [mcp_config(script, name="beta", loading="on_demand", marker=marker)]
        )
        assert not marker.exists()

        call = manager.registry.get("mcp__beta__call")
        output = await call.handler(
            McpCallInput(name="echo", arguments={"text": "lazy"})
        )

        assert output.content == "lazy"
        assert marker.exists()
        assert "mcp__beta__echo" in manager.registry.names()
    finally:
        await manager.close_all()


async def test_credentials_never_leak_through_results_or_errors(
    tmp_path: Path,
) -> None:
    script = fake_server(tmp_path, FAKE_MCP_SERVER, "mcp_server.py")
    manager = McpManager(resolver=EnvAndMappingCredentialResolver({"token": SECRET}))
    try:
        await manager.reconcile([mcp_config(script)])

        leak = manager.registry.get("mcp__alpha__leak_env")
        leaked = await leak.handler(leak.input_model())
        assert leaked.content == REDACTED

        fail = manager.registry.get("mcp__alpha__fail")
        with pytest.raises(ToolExecutionError) as excinfo:
            await fail.handler(fail.input_model())
        assert REDACTED in str(excinfo.value)
        assert SECRET not in str(excinfo.value)
    finally:
        await manager.close_all()


async def test_start_failure_scrubs_stderr_and_is_recorded(tmp_path: Path) -> None:
    script = fake_server(tmp_path, FAKE_MCP_SERVER, "mcp_server.py")
    manager = McpManager(resolver=EnvAndMappingCredentialResolver({"token": SECRET}))
    try:
        names = await manager.reconcile(
            [mcp_config(script, name="broken", mode="crash")]
        )

        assert names == []
        assert manager.running_servers() == []
        reason = manager.failures["broken"]
        assert SECRET not in reason
        assert REDACTED in reason
    finally:
        await manager.close_all()


async def test_missing_credential_fails_server_without_leaking(tmp_path: Path) -> None:
    script = fake_server(tmp_path, FAKE_MCP_SERVER, "mcp_server.py")
    manager = McpManager(resolver=EnvAndMappingCredentialResolver({}, env={}))
    try:
        names = await manager.reconcile([mcp_config(script)])

        assert names == []
        assert "credential 'token'" in manager.failures["alpha"]
    finally:
        await manager.close_all()


async def test_reconcile_restarts_changed_servers_and_drops_removed(
    tmp_path: Path,
) -> None:
    script = fake_server(tmp_path, FAKE_MCP_SERVER, "mcp_server.py")
    first = tmp_path / "first.started"
    second = tmp_path / "second.started"
    manager = McpManager(resolver=EnvAndMappingCredentialResolver({"token": SECRET}))
    try:
        await manager.reconcile([mcp_config(script, marker=first)])
        assert first.exists()

        await manager.reconcile([mcp_config(script, marker=second)])
        assert second.exists()
        assert "mcp__alpha__echo" in manager.registry.names()

        assert await manager.reconcile([]) == []
        assert manager.running_servers() == []
        assert manager.registry.names() == []
    finally:
        await manager.close_all()


async def test_unconfigured_manager_starts_nothing() -> None:
    manager = McpManager()

    assert await manager.reconcile([]) == []
    assert manager.running_servers() == []
    assert manager.registry.names() == []


async def test_reconcile_rejects_duplicate_server_names(tmp_path: Path) -> None:
    script = fake_server(tmp_path, FAKE_MCP_SERVER, "mcp_server.py")
    manager = McpManager()
    try:
        with pytest.raises(ValueError, match="duplicate"):
            await manager.reconcile(
                [mcp_config(script, name="dup"), mcp_config(script, name="dup")]
            )
    finally:
        await manager.close_all()


async def test_colliding_sanitized_names_are_disambiguated(tmp_path: Path) -> None:
    script = fake_server(tmp_path, FAKE_MCP_SERVER, "mcp_server.py")
    manager = McpManager(resolver=EnvAndMappingCredentialResolver({"token": SECRET}))
    try:
        names = await manager.reconcile(
            [
                mcp_config(script, name="alpha one"),
                mcp_config(script, name="alpha?one"),
            ]
        )

        assert "mcp__alpha_one__echo" in names
        assert "mcp__alpha_one__echo_2" in names
    finally:
        await manager.close_all()


async def test_client_timeout_cancels_without_killing_server(
    tmp_path: Path,
) -> None:
    script = fake_server(tmp_path, FAKE_MCP_SERVER, "mcp_server.py")
    config = mcp_config(script, timeout_seconds=0.3, startup_timeout_seconds=30.0)
    client = McpStdioClient(
        config, resolver=EnvAndMappingCredentialResolver({"token": SECRET})
    )
    try:
        await client.start()
        with pytest.raises(McpClientError, match="timed out") as excinfo:
            await client.call_tool("slow", {})
        assert "will restart on next use" not in str(excinfo.value)
        assert client.connected
    finally:
        await client.close()


async def test_client_timeout_leaves_concurrent_call_working(tmp_path: Path) -> None:
    client, log = threaded_client(tmp_path)
    try:
        await client.start()
        slow = asyncio.create_task(client.call_tool("slow", {}))
        echo = await client.call_tool("echo", {"text": "hi"})
        assert echo.content == "hi"
        with pytest.raises(McpClientError, match=r"tools/call timed out after 1s"):
            await slow
        assert client.connected
        entries = await wait_for_log(log, "cancelled")
        cancelled = next(e for e in entries.splitlines() if e.startswith("cancelled"))
        request_id = cancelled.split()[1]
        assert request_id.isdigit() and "Request timed out" in cancelled
        await wait_for_log(log, "late-reply")
        assert (await client.call_tool("echo", {"text": "again"})).content == "again"
        assert client.connected
    finally:
        await client.close()


async def test_client_progress_notifications_extend_past_base_timeout(
    tmp_path: Path,
) -> None:
    client, log = threaded_client(tmp_path)
    try:
        await client.start()
        result = await client.call_tool("progressing", {})
        assert result.content == "progressed"
        assert client.connected
        entries = await wait_for_log(log, "token")
        token = next(
            e.split()[1] for e in entries.splitlines() if e.startswith("token")
        )
        assert token.isdigit()
    finally:
        await client.close()


async def test_client_startup_timeout_bounds_initialize_separately(
    tmp_path: Path,
) -> None:
    script = fake_server(tmp_path, FAKE_MCP_SERVER, "mcp_server.py")
    config = mcp_config(
        script,
        timeout_seconds=30.0,
        startup_timeout_seconds=0.3,
        mode="slow_initialize",
    )
    client = McpStdioClient(
        config, resolver=EnvAndMappingCredentialResolver({"token": SECRET})
    )
    try:
        with pytest.raises(McpClientError, match=r"initialize timed out after 0\.3s"):
            await client.start()
        assert not client.connected
    finally:
        await client.close()


def lsp_config(
    script: Path, log: Path, *, name: str, extensions: tuple[str, ...]
) -> LspServerConfig:
    return LspServerConfig(
        name=name,
        extensions=extensions,
        command=sys.executable,
        args=(str(script), "--log", str(log)),
    )


def test_lsp_config_normalizes_extensions() -> None:
    config = LspServerConfig(name="py", extensions=("py",), command="x")

    assert config.extensions == (".py",)
    with pytest.raises(ValueError, match="extension"):
        LspServerConfig(name="py", extensions=(), command="x")


async def test_lsp_tools_serve_four_read_only_operations(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / "a.py").write_text("def add():\n    return 1\n", encoding="utf-8")
    (workspace / "b.ts").write_text("const add = 1\n", encoding="utf-8")
    script = fake_server(tmp_path, FAKE_LSP_SERVER, "lsp_server.py")
    py_log, ts_log = tmp_path / "py.log", tmp_path / "ts.log"
    router = LspRouter(
        workspace,
        [
            lsp_config(script, py_log, name="py", extensions=(".py",)),
            lsp_config(script, ts_log, name="ts", extensions=("ts",)),
        ],
    )
    tools = {tool.name: tool for tool in create_lsp_tools(router, workspace)}
    try:
        assert set(tools) == {
            "lsp_definition",
            "lsp_references",
            "lsp_hover",
            "lsp_document_symbols",
        }
        for tool in tools.values():
            assert tool.side_effect is ToolSideEffect.READ
            assert tool.permission is ToolPermission.READ_WORKSPACE

        definition = await tools["lsp_definition"].handler(
            LspDefinitionInput(path="a.py", line=0, character=0)
        )
        locations = json.loads(definition.content)
        assert len(locations) == 1
        assert Path(locations[0]["path"]).name == "a.py"
        assert (locations[0]["line"], locations[0]["character"]) == (1, 2)

        references = await tools["lsp_references"].handler(
            LspReferencesInput(
                path="a.py", line=0, character=0, include_declaration=True
            )
        )
        refs = json.loads(references.content)
        assert len(refs) == 2
        assert Path(refs[1]["path"]).name == "other.py"

        hover = await tools["lsp_hover"].handler(
            LspDefinitionInput(path="a.py", line=0, character=0)
        )
        assert json.loads(hover.content)["contents"] == "hover:int"

        symbols = await tools["lsp_document_symbols"].handler(
            LspSymbolsInput(path="a.py")
        )
        assert json.loads(symbols.content) == [
            {
                "name": "alpha",
                "kind": 12,
                "path": str(workspace / "a.py"),
                "line": 3,
                "character": 4,
            }
        ]

        await tools["lsp_document_symbols"].handler(LspSymbolsInput(path="b.ts"))
        assert "textDocument/documentSymbol" in ts_log.read_text(encoding="utf-8")
        assert "didOpen typescript" in ts_log.read_text(encoding="utf-8")
        assert "didOpen python" in py_log.read_text(encoding="utf-8")
        assert router.running_servers() == ["py", "ts"]
    finally:
        await router.close_all()

    assert router.running_servers() == []


async def test_lsp_tools_only_speak_documented_read_only_methods(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / "a.py").write_text("x = 1\n", encoding="utf-8")
    script = fake_server(tmp_path, FAKE_LSP_SERVER, "lsp_server.py")
    log = tmp_path / "py.log"
    router = LspRouter(
        workspace, [lsp_config(script, log, name="py", extensions=(".py",))]
    )
    tools = {tool.name: tool for tool in create_lsp_tools(router, workspace)}
    try:
        await tools["lsp_definition"].handler(
            LspDefinitionInput(path="a.py", line=0, character=0)
        )
        await tools["lsp_references"].handler(
            LspReferencesInput(path="a.py", line=0, character=0)
        )
        await tools["lsp_hover"].handler(
            LspDefinitionInput(path="a.py", line=0, character=0)
        )
        await tools["lsp_document_symbols"].handler(LspSymbolsInput(path="a.py"))

        methods = log.read_text(encoding="utf-8").split()
        assert set(methods) <= LSP_METHODS | {
            "initialize",
            "initialized",
            "didOpen",
            "python",
        }
        assert {
            "textDocument/definition",
            "textDocument/references",
            "textDocument/hover",
            "textDocument/documentSymbol",
        } == LSP_METHODS
        assert not any("request" in name or "raw" in name for name in tools)

        client = router.client_for(workspace / "a.py")
        with pytest.raises(LspError, match="non read-only"):
            await client._request("workspace/executeCommand", {})
    finally:
        await router.close_all()


async def test_lsp_tools_reject_paths_outside_workspace(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    script = fake_server(tmp_path, FAKE_LSP_SERVER, "lsp_server.py")
    log = tmp_path / "py.log"
    router = LspRouter(
        workspace, [lsp_config(script, log, name="py", extensions=(".py",))]
    )
    definition = {tool.name: tool for tool in create_lsp_tools(router, workspace)}[
        "lsp_definition"
    ]
    try:
        with pytest.raises(ToolExecutionError, match="escapes workspace"):
            await definition.handler(
                LspDefinitionInput(path="../escape.py", line=0, character=0)
            )
        assert not log.exists()
        with pytest.raises(LspError, match="no LSP server"):
            router.client_for(workspace / "notes.txt")
    finally:
        await router.close_all()

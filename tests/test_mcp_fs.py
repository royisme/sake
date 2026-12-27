"""Tests for OpenAI mcpfs-style flat MCP directory projection and tools."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from sake.agent.tools import ToolRegistry
from sake.agent.tools.types import ToolOutput
from sake.app.build import build_app_runtime
from sake.app.commands.router import SlashCommandRouter
from sake.app.mcp_wiring import mcp_directory_getter
from sake.capability.codemode.catalog import RegistryCatalog
from sake.capability.integrations.mcp_client import McpServerConfig, McpToolSpec
from sake.capability.integrations.mcp_fs import (
    McpFsActivateInput,
    McpFsCallInput,
    flat_tool_filenames,
    make_fs_tools,
    mcp_prompt_section,
    project_mcp_directory,
)
from sake.capability.integrations.mcp_manager import McpManager, McpServerStatus
from sake.session import FileTapeStore


class _FakeClient:
    def __init__(self, specs: list[McpToolSpec]) -> None:
        self._specs = tuple(specs)
        self.connected = False
        self.calls: list[tuple[str, dict[str, Any]]] = []

    @property
    def tools(self) -> tuple[McpToolSpec, ...]:
        return self._specs

    async def start(self) -> None:
        self.connected = True

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        from sake.capability.integrations.mcp_client import McpToolResult

        self.calls.append((name, arguments))
        return McpToolResult(content=f"{name}:{json.dumps(arguments, sort_keys=True)}")

    async def close(self) -> None:
        self.connected = False


def _spec(server: str, name: str, desc: str = "") -> McpToolSpec:
    return McpToolSpec(
        server_name=server,
        raw_name=name,
        registered_name=f"mcp__{server}__{name}",
        description=desc or f"Run {name} on {server}",
        parameters={
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    )


def test_flat_tool_filenames_uses_bare_name_and_prefixes_only_on_collision() -> None:
    specs = [
        _spec("github", "list_issues"),
        _spec("github", "search"),
        _spec("linear", "search"),
        _spec("linear", "create_ticket"),
    ]
    names = flat_tool_filenames(specs)
    assert names[("github", "list_issues")] == "list_issues.json"
    assert names[("linear", "create_ticket")] == "create_ticket.json"
    assert names[("github", "search")] == "github__search.json"
    assert names[("linear", "search")] == "linear__search.json"


def test_project_mcp_directory_materializes_index_and_prunes_stale_files(
    tmp_path: Path,
) -> None:
    root = tmp_path / "mcp"
    statuses = [
        McpServerStatus("github", "stdio", "on_demand", True, True, 2),
        McpServerStatus("linear", "http", "on_demand", True, False, 0),
    ]
    specs = [
        _spec("github", "list_issues", "List repo issues"),
        _spec("github", "get_pr"),
    ]

    proj = project_mcp_directory(root, statuses, specs)

    assert proj.index_path.is_file()
    index_text = proj.index_path.read_text(encoding="utf-8")
    assert "tools/list_issues.json" in index_text
    assert "tools/get_pr.json" in index_text
    assert "linear (http, on_demand, disconnected, 0 tool(s))" in index_text

    issue_doc = json.loads(
        (root / "tools" / "list_issues.json").read_text(encoding="utf-8")
    )
    assert issue_doc["server"] == "github"
    assert issue_doc["tool"] == "list_issues"
    assert issue_doc["parameters"]["required"] == ["query"]

    # Disconnecting prunes stale tool files while keeping INDEX.md.
    project_mcp_directory(root, [statuses[1]], [])
    assert not (root / "tools" / "list_issues.json").exists()
    assert proj.index_path.is_file()

    # Empty server set clears projection cleanly.
    project_mcp_directory(root, (), ())
    assert not proj.index_path.exists()
    assert mcp_prompt_section(root, (), ()) == ""


def test_mcp_prompt_section_is_static_across_connection_state(tmp_path: Path) -> None:
    root = tmp_path / "mcp"
    disconnected = McpServerStatus("github", "stdio", "on_demand", True, False, 0)
    connected = McpServerStatus("github", "stdio", "on_demand", True, True, 7)
    before = mcp_prompt_section(root, [disconnected], [])
    after = mcp_prompt_section(root, [connected], [_entry(root)])
    assert before == after
    assert "github" in before
    assert "on_demand" not in before and "connected" not in before
    assert "mcp__activate" in before and "mcp__call" in before
    assert "search_tools" in before
    linear = McpServerStatus("linear", "stdio", "on_demand", True, False, 0)
    assert "- Servers: github, linear" in mcp_prompt_section(
        root, [linear, disconnected], []
    )


def _entry(root: Path) -> Any:
    from sake.capability.integrations.mcp_fs import McpFsEntry

    return McpFsEntry("x.json", "github", "x", "desc", root / "tools" / "x.json")


@pytest.mark.asyncio
async def test_fs_mode_keeps_registry_constant_at_two_tools_for_many_mcp_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "mcp"
    live = ToolRegistry()
    manager = McpManager(
        expose_mode="fs",
        fs_root=root,
        on_registry_changed=lambda _reg: manager.sync_into(live),
    )

    clients = {
        "github": _FakeClient(
            [_spec("github", f"gh_{i}") for i in range(10)]
            + [_spec("github", "search")]
        ),
        "linear": _FakeClient(
            [_spec("linear", f"lin_{i}") for i in range(10)]
            + [_spec("linear", "search")]
        ),
    }

    async def fake_connect(self: McpManager, cfg: McpServerConfig) -> Any:
        client = clients[cfg.name]
        await client.start()
        self._clients[cfg.name] = client  # type: ignore[assignment]
        return client

    monkeypatch.setattr(McpManager, "_connect", fake_connect)

    manager.prepare_on_demand(
        [
            McpServerConfig(name="github", command="gh-mcp"),
            McpServerConfig(name="linear", command="lin-mcp"),
        ]
    )
    assert sorted(live.names()) == ["mcp__activate", "mcp__call"]
    assert (root / "INDEX.md").is_file()

    # Activate both servers (22 tools total) -> registry STILL has only 2 tools!
    activate = live.get("mcp__activate")
    out_gh = await activate.handler(activate.input_model(server="github"))
    assert "gh_0" in out_gh.content
    await activate.handler(activate.input_model(server="linear"))

    assert sorted(live.names()) == ["mcp__activate", "mcp__call"]
    assert (root / "tools" / "gh_0.json").is_file()
    assert (root / "tools" / "github__search.json").is_file()
    assert (root / "tools" / "linear__search.json").is_file()

    # Model calls using the projected filename (tools/github__search.json) or raw name.
    call = live.get("mcp__call")
    res = await call.handler(
        call.input_model(
            server="github",
            tool="tools/github__search.json",
            arguments={"query": "bug"},
        )
    )
    assert res.content == 'search:{"query": "bug"}'
    assert clients["github"].calls == [("search", {"query": "bug"})]

    prompt_block = manager.prompt_section()
    assert str(root) in prompt_block
    assert "github" in prompt_block and "linear" in prompt_block
    assert "connected" not in prompt_block
    assert "parameters" not in prompt_block
    prompt_before = prompt_block

    assert manager.prompt_section() == prompt_before

    await manager.disconnect("github")
    assert manager.prompt_section() == prompt_before
    assert not (root / "tools" / "gh_0.json").exists()
    assert (root / "tools" / "search.json").is_file()  # no longer collides!

    await manager.close_all()
    assert live.names() == []
    assert not (root / "INDEX.md").exists()


@pytest.mark.asyncio
async def test_catalog_reads_connected_mcp_specs_without_reconnecting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "mcp"
    live = ToolRegistry()
    manager = McpManager(
        expose_mode="fs",
        fs_root=root,
        on_registry_changed=lambda _reg: manager.sync_into(live),
    )
    spec = _spec("github", "search", "Search code")
    spec = spec.model_copy(
        update={
            "parameters": {
                "type": "object",
                "properties": {"q": {"type": "string", "enum": ["bug", "feat"]}},
                "required": ["q"],
            }
        }
    )
    clients = {
        "github": _FakeClient([spec]),
        "linear": _FakeClient([_spec("linear", "create_ticket")]),
    }
    connects: list[str] = []

    async def fake_connect(self: McpManager, cfg: McpServerConfig) -> Any:
        connects.append(cfg.name)
        client = clients[cfg.name]
        await client.start()
        self._clients[cfg.name] = client  # type: ignore[assignment]
        return client

    monkeypatch.setattr(McpManager, "_connect", fake_connect)
    manager.prepare_on_demand(
        [
            McpServerConfig(name="github", command="gh"),
            McpServerConfig(name="linear", command="lin"),
        ]
    )
    prompt_before = manager.prompt_section()
    activate = live.get("mcp__activate")
    await activate.handler(activate.input_model(server="github"))
    assert manager.prompt_section() == prompt_before
    connects.clear()

    catalog = RegistryCatalog(lambda: live, mcp_directory_getter(manager))
    described = catalog.handle_rpc("catalog.describe_tool", {"name": "search"})
    assert described["server"] == "github"
    assert described["schema"]["properties"]["q"]["enum"] == ["bug", "feat"]
    assert described["example"].startswith(
        "await tools.mcp__call(server='github', tool='search'"
    )
    pending = catalog.handle_rpc("catalog.describe_tool", {"name": "linear"})
    assert pending["connected"] is False
    assert "mcp__activate(server='linear')" in pending["example"]
    assert connects == []
    await manager.close_all()


@pytest.mark.asyncio
async def test_build_app_runtime_defaults_to_flat_fs_mcp_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("SAKE_HOME", str(home))
    monkeypatch.delenv("SAKE_MCP_MODE", raising=False)
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / ".mcp.json").write_text(
        json.dumps({"mcpServers": {"docs": {"url": "https://example.com/mcp"}}}),
        encoding="utf-8",
    )

    app = build_app_runtime(
        ws, store=FileTapeStore(tmp_path / "sessions"), trusted=True
    )

    assert app.mcp_manager is not None
    assert app.mcp_manager.expose_mode == "fs"
    assert app.mcp_manager.fs_root is not None
    assert (app.mcp_manager.fs_root / "INDEX.md").is_file()
    assert "mcp__activate" in app.session.tools.names()
    assert "mcp__call" in app.session.tools.names()
    assert "MCP tools directory (flattened files):" in app.session.config.system_prompt

    # Prompt reload preserves the compact MCP directory pointer.
    app.reload_extensions()
    assert "MCP tools directory (flattened files):" in app.session.config.system_prompt

    router = SlashCommandRouter(app)
    status = (await router.run("/mcp")).message
    assert f"directory: {app.mcp_manager.fs_root}" in status
    tools_msg = (await router.run("/mcp tools")).message
    assert "mcp__activate" in tools_msg

    await router.run("/mcp disable docs")
    assert "mcp__activate" not in app.session.tools.names()
    assert "MCP tools directory" not in app.session.config.system_prompt
    await router.run("/mcp enable docs")
    assert "mcp__activate" in app.session.tools.names()
    assert "MCP tools directory" in app.session.config.system_prompt


def test_fs_tool_timeout_resolvers_price_calls_from_server_config() -> None:
    configs = {
        "github": McpServerConfig(
            name="github",
            command="gh",
            timeout_seconds=600.0,
            startup_timeout_seconds=120.0,
        ),
        "linear": McpServerConfig(name="linear", command="lin", timeout_seconds=45.0),
    }

    async def _connect(_server: str) -> list[McpToolSpec]:
        return []

    async def _call(_server: str, _tool: str, _arguments: dict[str, Any]) -> ToolOutput:
        return ToolOutput(content="ok")

    tools = {
        tool.name: tool
        for tool in make_fs_tools(
            prefix="mcp__",
            is_enabled=lambda _s: True,
            connect_server=_connect,
            call_server=_call,
            get_projection=lambda: None,
            get_config=configs.get,
        )
    }
    activate = tools["mcp__activate"]
    call = tools["mcp__call"]
    assert activate.timeout_seconds is None
    assert call.timeout_seconds is None
    assert activate.timeout_resolver is not None
    assert call.timeout_resolver is not None

    # Activate backstops initialize + tools/list; call also backstops the
    # call budget. Linear has no startup override, so it falls back to its
    # call timeout.
    assert activate.timeout_resolver(McpFsActivateInput(server="github")) == 240.0
    assert activate.timeout_resolver(McpFsActivateInput(server="linear")) == 90.0
    assert (
        call.timeout_resolver(McpFsCallInput(server="github", tool="search")) == 840.0
    )
    assert (
        call.timeout_resolver(McpFsCallInput(server="linear", tool="search")) == 135.0
    )
    assert (
        call.timeout_resolver(McpFsCallInput(server="missing", tool="search")) is None
    )
    assert call.timeout_resolver({"server": "github", "tool": "search"}) == 840.0

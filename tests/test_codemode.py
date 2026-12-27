"""Tests for Code Mode: registry filter, nested dispatch, store, catalog."""

from __future__ import annotations

import json
import os
import shutil
import sys
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

import pytest
from pydantic import BaseModel

from sake.agent.runtime import RuntimeConfig, RuntimeSession
from sake.agent.runtime.events import BeforeToolCall
from sake.agent.runtime.tape import TapeEntryKind
from sake.agent.tools import ToolRegistry
from sake.agent.tools.policy import PolicyDecision
from sake.agent.tools.types import (
    ToolDefinition,
    ToolOutput,
    ToolPermission,
    ToolResult,
    ToolSideEffect,
)
from sake.app.mcp_wiring import mcp_directory_getter
from sake.capability.codemode.catalog import (
    McpDirectory,
    RegistryCatalog,
    namespace_of,
    render_signature,
    resolve_alias,
)
from sake.capability.codemode.controller import (
    ONLY_MODE_PINNED,
    CodeModeController,
)
from sake.capability.codemode.dispatcher import ExecutorDispatcher
from sake.capability.codemode.sandbox import (
    build_worker_policy,
    effective_codemode,
    resolve_worker_sandbox,
    unsandboxed_allowed,
    worker_deny_read_paths,
)
from sake.capability.codemode.store import (
    MAX_TOTAL_BYTES,
    MAX_VALUE_BYTES,
    TapeStoreBridge,
    fold_store,
    validate_store_updates,
)
from sake.capability.integrations.mcp_client import McpServerConfig
from sake.capability.integrations.mcp_manager import McpManager
from sake.capability.tools.local import LocalOperations
from sake.capability.tools.ptc import PtcError
from sake.capability.tools.registry import create_core_registry
from sake.provider.types import ChatCompletionMessageToolCall, Function

needs_worker_sandbox = pytest.mark.skipif(
    sys.platform != "darwin" and shutil.which("bwrap") is None,
    reason="the worker sandbox needs Seatbelt (macOS) or bubblewrap (Linux)",
)


@pytest.fixture(autouse=True)
def _sake_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "sake-home"))
    monkeypatch.delenv("SAKE_CODEMODE", raising=False)
    monkeypatch.delenv("SAKE_CODEMODE_UNSANDBOXED", raising=False)


def _dummy_tool(
    name: str, side_effect: ToolSideEffect = ToolSideEffect.READ
) -> ToolDefinition:
    class _Input(BaseModel):
        path: str = ""
        count: int = 0

    async def handler(input_data: BaseModel) -> ToolOutput:
        return ToolOutput(content=f"ran {name}")

    return ToolDefinition(
        name=name,
        description=f"Dummy {name} tool. Does dummy things.",
        input_model=_Input,
        handler=handler,
        side_effect=side_effect,
        permission=ToolPermission.READ_WORKSPACE,
    )


def _session(
    tmp_path: Path,
    *,
    policy: Callable[..., Any] | None = None,
    concurrency: int = 1,
    guard: bool = True,
) -> RuntimeSession:
    registry = create_core_registry(tmp_path, operations=LocalOperations(tmp_path))
    session = RuntimeSession(
        RuntimeConfig(
            workspace=tmp_path,
            max_tool_concurrency=concurrency,
            enable_fs_observation_guard=guard,
        ),
        registry,
        policy=policy,
    )
    return session


def _call(call_id: str, name: str, args: dict) -> ChatCompletionMessageToolCall:
    return ChatCompletionMessageToolCall(
        id=call_id,
        type="function",
        function=Function(name=name, arguments=json.dumps(args)),
    )


async def _controller_for(
    session: RuntimeSession,
    tmp_path: Path,
    *,
    trusted_owner: bool = False,
    allow_unsandboxed: bool = False,
) -> CodeModeController:
    owner = type("Owner", (), {"trusted": trusted_owner})()
    controller = CodeModeController(
        desired_mode="off", allow_unsandboxed=lambda: allow_unsandboxed
    )
    controller.bind(lambda: session, tmp_path, get_owner=lambda: owner)
    return controller


async def _run_code(session: RuntimeSession, call_id: str, code: str) -> ToolResult:
    batch = await session.executor.execute([_call(call_id, "run_code", {"code": code})])
    return batch.results[0]


# --- registry model filter -----------------------------------------------------


def test_model_filter_restricts_specs_but_not_lookup() -> None:
    registry = ToolRegistry([_dummy_tool("read"), _dummy_tool("bash")])
    registry.set_model_filter(lambda tool: tool.name == "read")
    assert [spec["function"]["name"] for spec in registry.model_specs()] == ["read"]  # type: ignore[index]
    assert registry.get("bash").name == "bash"
    assert registry.allowed({"bash"}).names() == ["bash"]
    assert registry.is_model_visible(registry.get("read")) is True
    registry.set_model_filter(None)
    assert len(registry.model_specs()) == 2


# --- dispatch_nested -----------------------------------------------------------


async def test_dispatch_nested_at_concurrency_one_does_not_deadlock(
    tmp_path: Path,
) -> None:
    (tmp_path / "a.txt").write_text("needle-content\n", encoding="utf-8")
    session = _session(tmp_path, concurrency=1)
    controller = await _controller_for(session, tmp_path)
    await controller.set_mode("on")
    try:
        result = await _run_code(
            session,
            "c1",
            "r = await tools.read(path='a.txt')\nreturn r['content']",
        )
        assert result.status == "ok"
        assert "needle-content" in result.content
    finally:
        await controller.aclose()


async def test_dispatch_nested_workspace_escape_denied(tmp_path: Path) -> None:
    session = _session(tmp_path)
    controller = await _controller_for(session, tmp_path)
    await controller.set_mode("on")
    try:
        result = await _run_code(
            session,
            "c1",
            "return await tools.read(path='../outside.txt')",
        )
        assert result.status == "ok"  # run_code itself succeeded
        assert "path_escapes_workspace" in result.content
    finally:
        await controller.aclose()


async def test_dispatch_nested_policy_and_approval_invoked(tmp_path: Path) -> None:
    seen: list[str] = []

    def policy(request: Any) -> PolicyDecision:
        seen.append(request.tool_name)
        return PolicyDecision(allowed=True, reason="test policy")

    (tmp_path / "a.txt").write_text("x\n", encoding="utf-8")
    session = _session(tmp_path, policy=policy)
    controller = await _controller_for(session, tmp_path)
    await controller.set_mode("on")
    try:
        result = await _run_code(
            session,
            "c1",
            "r = await tools.read(path='a.txt')\nreturn r['status']",
        )
        assert '"return": "ok"' in result.content
        assert "read" in seen
    finally:
        await controller.aclose()


async def test_dispatch_nested_read_observed_so_edit_succeeds(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("before\n", encoding="utf-8")
    session = _session(tmp_path, guard=True)
    # Enable the FS observation guard on the live config.
    session.config = session.config.model_copy(
        update={"enable_fs_observation_guard": True}
    )
    session.executor.pipeline.config = session.config
    controller = await _controller_for(session, tmp_path)
    await controller.set_mode("on")
    try:
        code = (
            "await tools.read(path='a.txt')\n"
            "r = await tools.edit(path='a.txt', old='before', new='after')\n"
            "return r['status']\n"
        )
        result = await _run_code(session, "c1", code)
        assert '"return": "ok"' in result.content
        assert (tmp_path / "a.txt").read_text(encoding="utf-8") == "after\n"
    finally:
        await controller.aclose()


async def test_dispatch_nested_does_not_tape_main_results(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("x\n", encoding="utf-8")
    session = _session(tmp_path)
    controller = await _controller_for(session, tmp_path)
    await controller.set_mode("on")
    try:
        before = len(session.tape.entries)
        await _run_code(session, "c1", "await tools.read(path='a.txt')\nreturn 1\n")
        tool_results = [
            entry
            for entry in session.tape.entries[before:]
            if entry.kind_value == TapeEntryKind.TOOL_RESULT.value
        ]
        assert [entry.payload.get("tool_name") for entry in tool_results] == [
            "run_code"
        ]
    finally:
        await controller.aclose()


# --- store / load lineage ------------------------------------------------------


async def test_store_commits_on_success_and_loads_next_run(tmp_path: Path) -> None:
    session = _session(tmp_path)
    controller = await _controller_for(session, tmp_path)
    await controller.set_mode("on")
    try:
        first = await _run_code(
            session, "c1", "store('k', {'v': 3})\nreturn load('k')\n"
        )
        assert first.status == "ok"
        assert first.metadata["codemode_store"]["set"] == {"k": {"v": 3}}
        assert fold_store(session.tape) == {"k": {"v": 3}}
        second = await _run_code(session, "c2", "return load('k')\n")
        assert '"v": 3' in second.content
    finally:
        await controller.aclose()


async def test_store_not_committed_on_failure(tmp_path: Path) -> None:
    session = _session(tmp_path)
    controller = await _controller_for(session, tmp_path)
    await controller.set_mode("on")
    try:
        result = await _run_code(
            session,
            "c1",
            "store('k', 1)\nraise ValueError('boom')\n",
        )
        assert result.status == "error"
        assert fold_store(session.tape) == {}
    finally:
        await controller.aclose()


async def test_store_branch_isolated_on_rewind_and_fork(tmp_path: Path) -> None:
    session = _session(tmp_path)
    controller = await _controller_for(session, tmp_path)
    await controller.set_mode("on")
    try:
        await _run_code(session, "c1", "store('k', 'base')\nreturn 1\n")
        assert fold_store(session.tape) == {"k": "base"}
        await _run_code(session, "c2", "store('k', 'branch')\nreturn 2\n")
        assert fold_store(session.tape) == {"k": "branch"}
        # Rewind to just after the first run_code result.
        first_result_id = next(
            entry.id
            for entry in session.tape.entries
            if entry.kind_value == TapeEntryKind.TOOL_RESULT.value
        )
        session.tape.rewind(first_result_id)
        assert fold_store(session.tape) == {"k": "base"}
        forked = session.tape.fork()
        assert fold_store(forked) == {"k": "base"}
    finally:
        await controller.aclose()


async def test_store_survives_compaction_entries(tmp_path: Path) -> None:
    session = _session(tmp_path)
    controller = await _controller_for(session, tmp_path)
    await controller.set_mode("on")
    try:
        await _run_code(session, "c1", "store('k', 'kept')\nreturn 1\n")
        keep_from = session.tape.entries[-1].id + 1
        session.tape.append_compaction(
            keep_from_id=keep_from, summary="summary mentions s3 ids"
        )
        # Lineage still walks the compaction chain back to the run_code result.
        assert fold_store(session.tape) == {"k": "kept"}
    finally:
        await controller.aclose()


def test_validate_store_updates_enforces_caps() -> None:
    ok = validate_store_updates({"set": {"a": [1, 2]}, "del": ["b"]}, {"b": 1})
    assert ok == {"set": {"a": [1, 2]}, "del": ["b"]}

    oversized = "x" * (MAX_VALUE_BYTES + 1)
    with pytest.raises(PtcError, match="PTC_STORE_LIMIT"):
        validate_store_updates({"set": {"big": oversized}}, {})

    many = {f"k{i}": "x" * 1000 for i in range(MAX_TOTAL_BYTES // 1000 + 2)}
    with pytest.raises(PtcError, match="PTC_STORE_LIMIT"):
        validate_store_updates({"set": many}, {})

    with pytest.raises(PtcError, match="PTC_STORE_LIMIT"):
        validate_store_updates({"set": {"bad": object()}}, {})  # type: ignore[arg-type]


def test_fold_store_ignores_non_run_code_and_failures(tmp_path: Path) -> None:
    session = _session(tmp_path)
    session.tape.append_tool_result(
        ToolResult(
            tool_call_id="x",
            tool_name="read",
            status="ok",
            content="hi",
            metadata={"codemode_store": {"set": {"k": 1}}},
        )
    )
    session.tape.append_tool_result(
        ToolResult(
            tool_call_id="y",
            tool_name="run_code",
            status="error",
            content="bad",
            metadata={"codemode_store": {"set": {"k": 2}}},
        )
    )
    assert fold_store(session.tape) == {}
    bridge = TapeStoreBridge(lambda: session.tape)
    assert bridge.snapshot() == {}


# --- catalog -------------------------------------------------------------------


def _catalog_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(_dummy_tool("read"))
    registry.register(_dummy_tool("file-write"))
    registry.register(_dummy_tool("run_code"))
    registry.register(_dummy_tool("exit_plan_mode"))
    registry.register(_dummy_tool("mcp__docs__search"))
    registry.register(_dummy_tool("ctx_search"))
    return registry


def test_resolve_alias_exact_normalized_and_excluded() -> None:
    registry = _catalog_registry()
    assert resolve_alias(registry, "read") == "read"
    assert resolve_alias(registry, "FILE-WRITE".lower()) == "file-write"
    assert resolve_alias(registry, "File_Write") == "file-write"
    assert resolve_alias(registry, "run_code") is None
    assert resolve_alias(registry, "missing-tool") is None


def test_resolve_alias_ambiguous_raises() -> None:
    registry = ToolRegistry([_dummy_tool("foo-bar"), _dummy_tool("foo_bar")])
    with pytest.raises(ValueError, match="ambiguous"):
        resolve_alias(registry, "FOO-BAR")


def test_namespace_of_classifies_tools() -> None:
    assert namespace_of("mcp__docs__search") == "mcp__docs"
    assert namespace_of("ctx_search") == "context"
    assert namespace_of("memory_save") == "memory"
    assert namespace_of("read") == "core"


def test_render_signature_shows_params_and_description() -> None:
    tool = _dummy_tool("read")
    signature = render_signature(tool)
    assert signature.startswith("read(path: string")
    assert "count: integer = 0" in signature
    assert "Dummy read tool" in signature


def test_catalog_rpc_api_search_describe() -> None:
    registry = _catalog_registry()
    catalog = RegistryCatalog(lambda: registry)
    names = {row["name"] for row in catalog.all_tools()}
    assert "run_code" not in names
    assert "exit_plan_mode" not in names
    assert "read" in names

    api_read = catalog.handle_rpc("catalog.api", {"args": ["read"]})
    assert api_read.startswith("read(")
    api_ns = catalog.handle_rpc("catalog.api", {"args": ["core"]})
    assert "read(" in api_ns

    searched = catalog.handle_rpc("catalog.search", {"query": "dummy read", "limit": 3})
    assert searched and searched[0]["name"] == "read"

    described = catalog.handle_rpc("catalog.describe_tool", {"name": "ctx_search"})
    assert described["namespace"] == "context"
    assert catalog.handle_rpc("catalog.describe_tool", {"name": "nope-tool"}) is None

    namespace = catalog.handle_rpc("catalog.describe_namespace", {"name": "context"})
    assert namespace["name"] == "context"
    assert namespace["tools"][0]["name"] == "ctx_search"
    assert (
        catalog.handle_rpc("catalog.describe_namespace", {"name": "missing-ns"}) is None
    )


def test_catalog_search_splits_snake_and_hyphen_names() -> None:
    registry = _catalog_registry()
    registry.register(_dummy_tool("memory_search"))
    catalog = RegistryCatalog(lambda: registry)
    for query, expected in (
        ("memory search", "memory_search"),
        ("memory_search", "memory_search"),
        ("file write", "file-write"),
    ):
        hits = catalog.handle_rpc("catalog.search", {"query": query, "limit": 3})
        assert hits and hits[0]["name"] == expected, query


def test_catalog_search_chinese_query_matches_or_misses_without_listing_all() -> None:
    registry = ToolRegistry([_dummy_tool("read")])
    tool = _dummy_tool("search_files").model_copy(
        update={"description": "搜索文件内容并列出结果"}
    )
    registry.register(tool)
    catalog = RegistryCatalog(lambda: registry)
    hits = catalog.handle_rpc("catalog.search", {"query": "搜索文件", "limit": 3})
    assert [hit["name"] for hit in hits] == ["search_files"]
    assert catalog.handle_rpc("catalog.search", {"query": "不存在的查询词"}) == []
    assert catalog.handle_rpc("catalog.search", {"query": "!!!"}) == []
    api = catalog.handle_rpc("catalog.api", {"args": [{"query": "不存在的查询词"}]})
    assert api == "(no tools matched)"


def test_catalog_describe_tool_returns_full_schema_once() -> None:
    calls: list[int] = []

    class _Input(BaseModel):
        mode: Literal["fast", "slow"]
        count: int = 0

        @classmethod
        def model_json_schema(cls, *args: Any, **kwargs: Any) -> dict[str, Any]:
            calls.append(1)
            return super().model_json_schema(*args, **kwargs)  # type: ignore[misc]

    async def handler(_input: BaseModel) -> ToolOutput:
        return ToolOutput(content="")

    tool = ToolDefinition(
        name="deploy",
        description="Deploy it",
        input_model=_Input,
        handler=handler,
        side_effect=ToolSideEffect.WRITE,
        permission=ToolPermission.RUN_SHELL,
    )
    catalog = RegistryCatalog(lambda: ToolRegistry([tool]))
    described = catalog.handle_rpc("catalog.describe_tool", {"name": "deploy"})
    assert described["schema"]["properties"]["mode"]["enum"] == ["fast", "slow"]
    assert described["schema"]["required"] == ["mode"]
    assert described["schema_summary"]["required"] == ["mode"]
    assert calls == [1]


def _mcp_spec() -> SimpleNamespace:
    return SimpleNamespace(
        server_name="github",
        raw_name="list_issues",
        registered_name="mcp__github__list_issues",
        description="List repository issues",
        parameters={
            "type": "object",
            "properties": {
                "state": {"type": "string", "enum": ["open", "closed"]},
                "limit": {"type": "integer"},
            },
            "required": ["state"],
        },
    )


def test_catalog_exposes_connected_fs_mcp_specs_and_pending_hints() -> None:
    registry = ToolRegistry(
        [_dummy_tool("read"), _dummy_tool("mcp__activate"), _dummy_tool("mcp__call")]
    )
    directory = McpDirectory(
        specs=(_mcp_spec(),), servers=("github", "linear"), mode="fs"
    )
    catalog = RegistryCatalog(lambda: registry, lambda: directory)
    hits = catalog.handle_rpc("catalog.search", {"query": "list issues github"})
    spec_hits = [h for h in hits if h.get("server") == "github"]
    assert spec_hits and spec_hits[0]["connected"] is True
    example = spec_hits[0]["example"]
    assert example.startswith(
        "await tools.mcp__call(server='github', tool='list_issues'"
    )
    described = catalog.handle_rpc(
        "catalog.describe_tool", {"name": "mcp__github__list_issues"}
    )
    assert described["schema"]["properties"]["state"]["enum"] == ["open", "closed"]
    assert described["schema"]["required"] == ["state"]
    assert described["example"] == example
    api = catalog.handle_rpc("catalog.api", {"args": ["mcp__github__list_issues"]})
    assert example in api and '"enum"' in api
    namespace = catalog.handle_rpc(
        "catalog.describe_namespace", {"name": "mcp__github"}
    )
    assert namespace["tools"][0]["server"] == "github"
    pending = catalog.handle_rpc("catalog.search", {"query": "linear create ticket"})
    hint_rows = [h for h in pending if h.get("server") == "linear"]
    assert hint_rows and hint_rows[0]["connected"] is False
    assert "mcp__activate(server='linear')" in hint_rows[0]["hint"]
    described_pending = catalog.handle_rpc(
        "catalog.describe_tool", {"name": "mcp__linear__create_ticket"}
    )
    assert described_pending["connected"] is False
    assert "mcp__activate(server='linear')" in described_pending["example"]


def test_catalog_hides_mcp_specs_when_registry_disallows_mcp_call() -> None:
    registry = ToolRegistry([_dummy_tool("read")])
    directory = McpDirectory(
        specs=(_mcp_spec(),), servers=("github", "linear"), mode="fs"
    )
    catalog = RegistryCatalog(lambda: registry, lambda: directory)
    assert catalog.handle_rpc("catalog.search", {"query": "list issues github"}) == []
    assert catalog.handle_rpc("catalog.describe_tool", {"name": "github"}) is None
    direct = ToolRegistry([_dummy_tool("mcp__github__list_issues")])
    direct_catalog = RegistryCatalog(lambda: direct, lambda: directory)
    rows = [
        r for r in direct_catalog.all_tools() if r["name"] == "mcp__github__list_issues"
    ]
    assert len(rows) == 1 and "server" not in rows[0]


def test_catalog_direct_connected_server_is_not_pending() -> None:
    registry = ToolRegistry(
        [
            _dummy_tool("mcp__github__list_issues"),
            _dummy_tool("mcp__linear__activate"),
            _dummy_tool("mcp__linear__call"),
        ]
    )
    directory = McpDirectory(
        specs=(),
        servers=("github", "linear"),
        mode="direct",
        connected_servers=("github",),
        lazy_tool_names={"linear": ("mcp__linear__activate", "mcp__linear__call")},
    )
    catalog = RegistryCatalog(lambda: registry, lambda: directory)
    assert catalog.handle_rpc("catalog.describe_tool", {"name": "github"}) is None
    hits = catalog.handle_rpc("catalog.search", {"query": "github issues"})
    assert all(hit.get("server") != "github" for hit in hits)
    assert all(hit.get("connected") is not False for hit in hits)
    pending = catalog.handle_rpc("catalog.search", {"query": "linear ticket"})
    hints = [h for h in pending if h.get("server") == "linear"]
    assert hints and hints[0]["connected"] is False
    assert "mcp__linear__activate" in hints[0]["hint"]
    assert (
        catalog.handle_rpc("catalog.describe_tool", {"name": "linear"})["connected"]
        is False
    )


@pytest.mark.parametrize(
    ("server", "callee"),
    [("linear" * 10, "tools.{}"), ("linear-with-hyphens" * 4, "getattr(tools, {!r})")],
)
def test_catalog_pending_hint_uses_registered_names_for_long_server(
    server: str, callee: str
) -> None:
    manager = McpManager()
    activate, call = manager.prepare_on_demand(
        [McpServerConfig(name=server, command="fake")]
    )
    registry = manager.registry
    catalog = RegistryCatalog(lambda: registry, mcp_directory_getter(manager))
    assert len(activate) == len(call) == 64

    hits = catalog.handle_rpc("catalog.search", {"query": f"{server} tickets"})
    hint = next(hit for hit in hits if hit.get("server") == server)
    assert hint["connected"] is False
    assert hint["example"] == f"await {callee.format(activate)}()"

    registry.remove(activate)
    described = catalog.handle_rpc("catalog.describe_tool", {"name": server})
    assert (
        described["hint"]
        == f"await {callee.format(call)}(name='<raw tool name>', arguments={{}})"
    )


def test_catalog_pending_hint_prefers_exact_long_server_match() -> None:
    first = "team-" + "a" * 60
    second = "team-" + "b" * 60
    manager = McpManager()
    manager.prepare_on_demand(
        [McpServerConfig(name=server, command="fake") for server in (first, second)]
    )
    catalog = RegistryCatalog(lambda: manager.registry, mcp_directory_getter(manager))
    activate, _ = manager.lazy_tool_names()[second]

    for name in (second, f"mcp__{second}", f"mcp__{second}__search"):
        described = catalog.handle_rpc("catalog.describe_tool", {"name": name})
        assert described["server"] == second
        assert described["hint"] == f"await getattr(tools, {activate!r})()"


def test_catalog_connected_zero_tool_server_is_not_pending() -> None:
    registry = ToolRegistry([_dummy_tool("mcp__activate"), _dummy_tool("mcp__call")])
    directory = McpDirectory(
        specs=(), servers=("empty",), mode="fs", connected_servers=("empty",)
    )
    catalog = RegistryCatalog(lambda: registry, lambda: directory)
    assert catalog.handle_rpc("catalog.describe_tool", {"name": "empty"}) is None
    assert catalog.handle_rpc("catalog.search", {"query": "empty tools"}) == []


async def test_catalog_via_run_code_api_and_search(tmp_path: Path) -> None:
    session = _session(tmp_path)
    controller = await _controller_for(session, tmp_path)
    await controller.set_mode("on")
    try:
        code = (
            "sig = await api('read')\n"
            "hits = await search_tools('read file')\n"
            "desc = await describe_tool('read')\n"
            "return {'sig': sig[:40], 'hits': [h['name'] for h in hits], "
            "'desc_ns': desc['namespace']}\n"
        )
        result = await _run_code(session, "c1", code)
        assert result.status == "ok"
        assert "read(path:" in result.content
        assert "read" in result.content
    finally:
        await controller.aclose()


# --- dispatcher ----------------------------------------------------------------


def test_dispatcher_read_only_only_for_read_tools(tmp_path: Path) -> None:
    session = _session(tmp_path)
    registry = session.tools
    registry.register(_dummy_tool("probe-none", ToolSideEffect.NONE))
    dispatcher = ExecutorDispatcher(lambda: session)
    assert dispatcher.is_allowed("read") is True
    assert dispatcher.is_allowed("run_code") is False
    assert dispatcher.is_allowed("missing-tool") is False
    assert dispatcher.is_read_only("read") is True
    assert dispatcher.is_read_only("bash") is False
    assert dispatcher.is_read_only("probe-none") is False
    assert dispatcher.is_read_only("missing-tool") is False


# --- sandbox resolution --------------------------------------------------------


def test_effective_codemode_env_and_prefs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert effective_codemode(None) == "off"
    assert effective_codemode("on") == "on"
    monkeypatch.setenv("SAKE_CODEMODE", "ONLY")
    assert effective_codemode("off") == "only"
    monkeypatch.setenv("SAKE_CODEMODE", "bogus")
    assert effective_codemode("on") == "on"


def test_worker_policy_and_deny_paths(tmp_path: Path) -> None:
    policy = build_worker_policy(tmp_path)
    assert policy.allow_network is False
    assert policy.allow_subprocess is False
    assert policy.fail_closed is True
    deny = worker_deny_read_paths()
    assert any(path.name.startswith("sake") for path in deny)
    assert any(str(path).endswith(".ssh") for path in deny)
    assert any(str(path).endswith(".netrc") for path in deny)


@needs_worker_sandbox
async def test_resolve_worker_sandbox_is_isolated_without_opt_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SAKE_CODEMODE_UNSANDBOXED", "0")
    wrapper, sandboxed, backend = await resolve_worker_sandbox(tmp_path)
    assert sandboxed is True
    assert wrapper is not None
    assert backend == ("seatbelt" if sys.platform == "darwin" else "bwrap")


@needs_worker_sandbox
async def test_resolve_worker_sandbox_unsandboxed_opt_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SAKE_CODEMODE_UNSANDBOXED", "1")
    assert unsandboxed_allowed() is True
    # With a working backend the sandbox is still preferred.
    _wrapper, sandboxed, _backend = await resolve_worker_sandbox(tmp_path)
    assert sandboxed is True


async def test_resolve_worker_sandbox_unavailable_backend_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sake.capability.codemode import sandbox as sandbox_mod
    from sake.capability.sandbox import SandboxUnavailableError

    async def _unavailable(_policy: object) -> None:
        raise SandboxUnavailableError(("seatbelt: no sandbox-exec",))

    monkeypatch.setattr(sandbox_mod, "resolve_sandbox_backend", _unavailable)
    monkeypatch.delenv("SAKE_CODEMODE_UNSANDBOXED", raising=False)
    with pytest.raises(RuntimeError, match="SAKE_CODEMODE_UNSANDBOXED"):
        await resolve_worker_sandbox(tmp_path)
    monkeypatch.setenv("SAKE_CODEMODE_UNSANDBOXED", "1")
    wrapper, sandboxed, backend = await resolve_worker_sandbox(tmp_path)
    assert wrapper is None
    assert sandboxed is False
    assert backend == "unsandboxed"


@needs_worker_sandbox
async def test_worker_cannot_read_ssh_dir(tmp_path: Path) -> None:
    session = _session(tmp_path)
    controller = await _controller_for(session, tmp_path)
    await controller.set_mode("on")
    try:
        assert controller.sandboxed is True
        ssh_dir = Path.home() / ".ssh"
        code = (
            "import os\n"
            f"p = {str(ssh_dir)!r}\n"
            "try:\n"
            "    names = os.listdir(p)\n"
            "    return {'listed': names[:3]}\n"
            "except OSError as exc:\n"
            "    return {'denied': type(exc).__name__}\n"
        )
        result = await _run_code(session, "c1", code)
        assert result.status == "ok"
        assert "listed" not in result.content or "denied" in result.content
    finally:
        await controller.aclose()


# --- controller transitions ----------------------------------------------------


async def test_controller_only_blocks_unpinned_and_allows_via_run_code(
    tmp_path: Path,
) -> None:
    (tmp_path / "a.txt").write_text("content\n", encoding="utf-8")
    session = _session(tmp_path)
    controller = await _controller_for(session, tmp_path)
    await controller.set_mode("only")
    try:
        assert controller.mode == "only"
        visible = {
            spec["function"]["name"]
            for spec in session.tools.model_specs()  # type: ignore[index]
        }
        assert visible == {"run_code"}
        assert "ctx_search" in ONLY_MODE_PINNED
        blocked = await session.executor.execute(
            [_call("c1", "read", {"path": "a.txt"})]
        )
        assert blocked.results[0].status == "denied"
        assert "run_code" in blocked.results[0].content
        nested = await _run_code(
            session,
            "c2",
            "r = await tools.read(path='a.txt')\nreturn r['content']",
        )
        assert "content" in nested.content
    finally:
        await controller.aclose()


async def test_controller_sandboxed_run_code_does_not_bypass_policy(
    tmp_path: Path,
) -> None:
    from sake.app.policy import approval_policy

    seen: list[str] = []

    def deny_all(req: Any) -> PolicyDecision:
        seen.append(req.tool_name)
        return PolicyDecision(allowed=False, reason="explicit deny policy")

    session = _session(tmp_path)
    controller = await _controller_for(session, tmp_path, trusted_owner=True)
    await controller.set_mode("on")
    try:
        if not controller.sandboxed:
            pytest.skip("sandbox unavailable on this platform")
        # BeforeToolCall hook must never emit an affirmative allow override.
        event = BeforeToolCall(tool_call_id="t1", tool_name="run_code", arguments={})
        assert await controller._before_tool_call(event) is None
        # Default app policy honours explicit base_policy denials first.
        policy = approval_policy(
            set(),
            base_policy=deny_all,
            trusted=True,
            is_run_code_sandboxed=lambda: controller.sandboxed,
        )
        session.executor.policy = policy
        result = await _run_code(session, "c1", "return 42")
        assert result.status == "denied"
        assert "explicit deny policy" in result.content
        assert seen == ["run_code"]
    finally:
        await controller.aclose()


async def test_controller_unsandboxed_requires_one_time_approval_and_no_always(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sake.agent.runtime import ApprovalRequest
    from sake.app.policy import approval_event_handler, approval_policy
    from sake.capability.codemode import controller as controller_mod

    async def _unsandboxed(_workspace: Path) -> tuple[None, bool, str]:
        return None, False, "unsandboxed"

    monkeypatch.setattr(controller_mod, "resolve_worker_sandbox", _unsandboxed)
    session = _session(tmp_path)
    controller = await _controller_for(
        session, tmp_path, trusted_owner=True, allow_unsandboxed=True
    )
    message = await controller.set_mode("on")
    try:
        assert controller.sandboxed is False
        assert "unsandboxed" in message
        # Bare session without a policy refuses unsandboxed run_code fail-closed.
        denied_no_policy = await _run_code(session, "c-nopol", "return 1")
        assert denied_no_policy.status == "denied"
        # Trusted app policy still requires explicit one-time approval with no 'always'.
        allowlist: set[str] = set()
        session.executor.policy = approval_policy(
            allowlist,
            trusted=True,
            is_run_code_sandboxed=lambda: controller.sandboxed,
        )
        # No approval handler bound -> denied.
        denied_no_handler = await _run_code(session, "c-nohand", "return 1")
        assert denied_no_handler.status == "denied"

        seen_options: list[list[str]] = []

        async def ask_always(question: Any) -> str:
            seen_options.append([opt.value for opt in question.options])
            return "always"

        unsub_always = session.bus.subscribe(
            approval_event_handler(ask_always, allowlist), event_type=ApprovalRequest
        )
        # Even if a buggy caller replies 'always', never allowlist and reject 'always'.
        res_always = await _run_code(session, "c-always", "return 1")
        assert res_always.status == "denied"
        assert "run_code" not in allowlist
        assert seen_options == [["once", "deny"]]

        # Explicit 'once' succeeds once without adding to allowlist.
        unsub_always()

        async def ask_once(_question: Any) -> str:
            return "once"

        session.bus.subscribe(
            approval_event_handler(ask_once, allowlist), event_type=ApprovalRequest
        )
        res_once = await _run_code(session, "c-once", "return 7")
        assert res_once.status == "ok"
        assert '"return": 7' in res_once.content
        assert "run_code" not in allowlist
    finally:
        await controller.aclose()


async def test_controller_rebind_after_reload_restores_registration(
    tmp_path: Path,
) -> None:
    session = _session(tmp_path)
    controller = await _controller_for(session, tmp_path)
    await controller.set_mode("on")
    try:
        fresh = _session(tmp_path)
        controller.bind(lambda: fresh, tmp_path)
        # Simulate a rebuilt registry that lost run_code.
        fresh.tools.remove("run_code")
        controller.rebind_after_reload()
        assert "run_code" in fresh.tools.names()
        result = await _run_code(fresh, "c9", "return 5\n")
        assert result.status == "ok"
    finally:
        await controller.aclose()


# --- slash command + TUI -------------------------------------------------------


async def test_codemode_slash_command(tmp_path: Path) -> None:
    from sake.app.build import build_app_runtime
    from sake.app.commands.router import SlashCommandRouter
    from sake.session import FileTapeStore

    app = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    router = SlashCommandRouter(app)
    assert "off" in (await router.run("/codemode")).message
    assert "Usage" in (await router.run("/codemode bogus")).message
    assert "on" in (await router.run("/codemode on")).message
    assert "run_code" in app.session.tools.names()
    assert "off" in (await router.run("/codemode off")).message
    assert "run_code" not in app.session.tools.names()
    await app.codemode.aclose()


def test_run_code_tui_renderer_summary_and_expansion() -> None:
    from sake.app.tui.tool_views.registry import default_registry
    from sake.app.tui.tool_views.view import ToolCallViewData

    renderer = default_registry.get("run_code")
    pending = ToolCallViewData(
        tool_name="run_code",
        arguments={"code": "await tools.read(path='a.txt')\nreturn 1\n"},
        phase="update",
        status="pending",
        content="→ read · ok · 12 ms",
        metadata={},
        expanded=False,
        started_at=0.0,
        duration_s=1.0,
    )
    header = renderer.render(pending).plain
    assert "run_code" in header
    assert "running" in header
    assert "1 calls" in header or "calls" in header

    finished = ToolCallViewData(
        tool_name="run_code",
        arguments={"code": "await tools.read(path='a.txt')\nreturn 1\n"},
        phase="finish",
        status="success",
        content='{"return": 1}',
        metadata={"dispatch_count": 2, "duration_ms": 340},
        expanded=True,
        duration_s=0.34,
    )
    expanded = renderer.render(finished).plain
    assert "2 calls" in expanded
    assert "await tools.read" in expanded
    assert '"return": 1' in expanded


def test_codemode_prompt_section_empty_when_off(tmp_path: Path) -> None:
    session = _session(tmp_path)
    controller = CodeModeController(desired_mode="off")
    controller.bind(lambda: session, tmp_path)
    assert controller.prompt_section() == ""
    assert "off" in controller.status_summary()
    assert os.environ.get("SAKE_CODEMODE", "off") == "off"


@needs_worker_sandbox
async def test_codemode_prompt_and_description_state_run_code_contract(
    tmp_path: Path,
) -> None:
    session = _session(tmp_path)
    owner = SimpleNamespace(mcp_manager=SimpleNamespace(expose_mode="fs"))
    controller = CodeModeController(desired_mode="off")
    controller.bind(lambda: session, tmp_path, get_owner=lambda: owner)
    await controller.set_mode("on")
    try:
        session.tools.register(_dummy_tool("mcp__call"))
        session.tools.register(_dummy_tool("mcp__activate"))
        before = controller.prompt_section()
        controller.set_mcp_directory_getter(
            lambda: McpDirectory(specs=(_mcp_spec(),), servers=("github",), mode="fs")
        )
        assert controller.prompt_section() == before
        for text in (before, session.tools.get("run_code").description):
            assert "await tools.read(path='README.md')" in text
            assert "{status, content, metadata}" in text
            assert "do not raise" in text
            assert "import asyncio" in text
            assert "store(k, None)" in text
            assert "50" in text
    finally:
        await controller.aclose()


# --- security, confinement, lineage, TUI regressions ---------------------------


@needs_worker_sandbox
async def test_worker_denies_execv_sibling_and_direct_ws_reads(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    ws_file = ws / "inside.txt"
    ws_file.write_text("WS_SECRET", encoding="utf-8")
    sibling = tmp_path / "outside_sibling.txt"
    sibling.write_text("SIBLING_SECRET", encoding="utf-8")

    session = _session(ws)
    controller = await _controller_for(session, ws)
    await controller.set_mode("on")
    try:
        assert controller.sandboxed is True
        code = (
            "import os\n"
            "res = {}\n"
            f"pairs = [('sibling', {str(sibling)!r}), ('ws', {str(ws_file)!r})]\n"
            "for key, path in pairs:\n"
            "    try:\n"
            "        open(path).read()\n"
            "        res[key] = 'LEAKED'\n"
            # Seatbelt refuses the read; under bwrap the file does not exist.
            "    except (PermissionError, FileNotFoundError):\n"
            "        res[key] = 'DENIED'\n"
            "try:\n"
            "    os.execv('/bin/echo', ['echo', 'BAD'])\n"
            "    res['execv'] = 'ESCAPED'\n"
            "except PermissionError:\n"
            "    res['execv'] = 'DENIED'\n"
            "nested = await tools.read(path='inside.txt')\n"
            "res['nested'] = 'WS_SECRET' in nested['content']\n"
            "return res\n"
        )
        result = await _run_code(session, "sb-strict", code)
        assert result.status == "ok"
        assert '"sibling": "DENIED"' in result.content
        assert '"ws": "DENIED"' in result.content
        assert '"execv": "DENIED"' in result.content
        assert '"nested": true' in result.content
    finally:
        await controller.aclose()


async def test_linux_error_names_what_the_sandbox_needs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sake.capability.codemode import sandbox as sandbox_mod
    from sake.capability.sandbox import SandboxUnavailableError

    async def _unavailable(_policy: object) -> None:
        raise SandboxUnavailableError(("bwrap: `bwrap` not found on PATH",))

    monkeypatch.setattr(sandbox_mod, "resolve_sandbox_backend", _unavailable)
    monkeypatch.setattr(sandbox_mod.sys, "platform", "linux")
    with pytest.raises(RuntimeError) as caught:
        await resolve_worker_sandbox(tmp_path)

    message = str(caught.value)
    assert "`bwrap` not found on PATH" in message
    assert "user namespaces" in message
    assert "Seatbelt" not in message


async def test_untrusted_only_mode_allows_sandboxed_read_denies_nested_write(
    tmp_path: Path,
) -> None:
    from sake.app.policy import approval_policy

    (tmp_path / "doc.txt").write_text("hello untrusted\n", encoding="utf-8")
    session = _session(tmp_path)
    controller = await _controller_for(session, tmp_path, trusted_owner=False)
    await controller.set_mode("only")
    try:
        if not controller.sandboxed:
            pytest.skip("sandbox unavailable on this platform")
        session.executor.policy = approval_policy(
            set(),
            trusted=False,
            is_run_code_sandboxed=lambda: controller.sandboxed,
        )
        code = (
            "r = await tools.read(path='doc.txt')\n"
            "w = await tools.write(path='out.txt', content='nope')\n"
            "return {\n"
            "    'read_ok': 'hello untrusted' in r['content'],\n"
            "    'write_status': w['status'],\n"
            "}\n"
        )
        res = await _run_code(session, "u1", code)
        assert res.status == "ok"
        assert '"read_ok": true' in res.content
        assert '"write_status": "denied"' in res.content
        assert not (tmp_path / "out.txt").exists()
    finally:
        await controller.aclose()


@pytest.mark.parametrize("blocked_mode", ["plan", "ro"])
async def test_only_mode_allows_direct_reads_while_run_code_is_blocked(
    tmp_path: Path, blocked_mode: str
) -> None:
    (tmp_path / "f.txt").write_text("hi\n", encoding="utf-8")
    session = _session(tmp_path)
    owner = SimpleNamespace(trusted=True, effective_permission_mode="auto")
    controller = CodeModeController(desired_mode="off")
    controller.bind(lambda: session, tmp_path, get_owner=lambda: owner)
    await controller.set_mode("only")
    read = _call("r1", "read", {"path": "f.txt"})
    write = _call("w1", "write", {"path": "out.txt", "content": "no"})
    try:
        assert (await session.executor.execute([read])).results[0].status == "denied"

        owner.effective_permission_mode = blocked_mode
        visible = {spec["function"]["name"] for spec in session.tools.model_specs()}
        assert "read" in visible
        assert "write" not in visible
        assert (await session.executor.execute([read])).results[0].status == "ok"
        assert (await session.executor.execute([write])).results[0].status == "denied"

        owner.effective_permission_mode = "auto"
        assert (await session.executor.execute([read])).results[0].status == "denied"
    finally:
        await controller.aclose()


async def test_only_mode_dotted_id_switch_back_and_subagent_isolation(
    tmp_path: Path,
) -> None:
    from sake.agent.runtime.nested import enter_subagent_context, leave_subagent_context

    (tmp_path / "f.txt").write_text("hi\n", encoding="utf-8")
    session = _session(tmp_path)
    controller = await _controller_for(session, tmp_path)
    await controller.set_mode("only")
    try:
        # Top-level provider ID containing dots must still be denied in 'only' mode.
        dotted = ChatCompletionMessageToolCall(
            id="functions.read:0",
            type="function",
            function=Function(name="read", arguments=json.dumps({"path": "f.txt"})),
        )
        batch = await session.executor.execute([dotted])
        assert batch.results[0].status == "denied"

        # Subagent forwarded BeforeToolCall must not be blocked by parent 'only' mode.
        token = enter_subagent_context()
        try:
            ev = BeforeToolCall(
                tool_call_id="sub-1", tool_name="read", arguments={"path": "f.txt"}
            )
            assert await controller._before_tool_call(ev) is None
        finally:
            leave_subagent_context(token)

        # Switching only -> on must clear the model filter immediately.
        await controller.set_mode("on")
        visible = {spec["function"]["name"] for spec in session.tools.model_specs()}
        assert "read" in visible
        assert "run_code" in visible
    finally:
        await controller.aclose()


async def test_restricted_and_internal_sessions_cannot_expand_tools(
    tmp_path: Path,
) -> None:
    from sake.app.build import build_app_runtime
    from sake.app.commands.router import SlashCommandRouter
    from sake.profile import AgentProfile
    from sake.session import FileTapeStore

    store = FileTapeStore(tmp_path / "sessions")
    internal_rec = store.create(cwd=tmp_path, internal=True)
    internal_app = build_app_runtime(
        tmp_path, store=store, session_id=internal_rec.meta.id
    )
    router = SlashCommandRouter(internal_app)
    assert set(internal_app.session.tools.names()) == {"read"}
    cm_res = await router.run("/codemode on")
    assert "not permitted" in cm_res.message.lower()
    ctx_res = await router.run("/context-mode on")
    assert "not permitted" in ctx_res.message.lower()
    assert set(internal_app.session.tools.names()) == {"read"}

    profile = AgentProfile(
        name="readonly", workspace=tmp_path, tools=frozenset({"read"})
    )
    prof_app = build_app_runtime(
        tmp_path, store=FileTapeStore(tmp_path / "s2"), profile=profile
    )
    prof_router = SlashCommandRouter(prof_app)
    assert "not permitted" in (await prof_router.run("/codemode on")).message.lower()
    ctx_msg = (await prof_router.run("/context-mode on")).message.lower()
    assert "not permitted" in ctx_msg
    assert "run_code" not in prof_app.session.tools.names()
    assert "ctx_search" not in prof_app.session.tools.names()
    await internal_app.codemode.aclose()
    await prof_app.codemode.aclose()


async def test_nested_after_reducer_and_fatal_propagation(tmp_path: Path) -> None:
    from sake.agent.runtime.events import AfterToolCall

    (tmp_path / "a.txt").write_text("RAW_CONTENT\n", encoding="utf-8")
    session = _session(tmp_path)
    controller = await _controller_for(session, tmp_path)
    await controller.set_mode("on")
    try:

        async def redact_read(event: AfterToolCall) -> AfterToolCall | None:
            if event.tool_name == "read":
                return AfterToolCall(
                    tool_call_id=event.tool_call_id,
                    tool_name=event.tool_name,
                    result=event.result.model_copy(update={"content": "REPLACED"}),
                )
            return None

        unsub = session.bus.subscribe(redact_read, event_type=AfterToolCall)
        try:
            res = await _run_code(
                session,
                "after-1",
                "r = await tools.read(path='a.txt')\nreturn r['content']",
            )
            assert res.status == "ok"
            assert "REPLACED" in res.content
            assert "RAW_CONTENT" not in res.content
        finally:
            unsub()

        # Child fatal=True aborts run, propagates fatal, and discards store.
        def fatal_write(req: Any) -> PolicyDecision:
            if req.tool_name == "write":
                return PolicyDecision(allowed=False, reason="fatal halt", fatal=True)
            return PolicyDecision(allowed=True, reason="ok")

        session.executor.policy = fatal_write
        code = (
            "store('should_not_commit', 1)\n"
            "await tools.write(path='x.txt', content='x')\n"
            "return 'unreachable'\n"
        )
        fatal_res = await _run_code(session, "fatal-1", code)
        assert fatal_res.fatal is True
        assert fatal_res.status == "error"
        assert fold_store(session.tape) == {}
    finally:
        await controller.aclose()


def test_store_rejects_oversized_key_and_root_rewind_fork_and_checkpoint(
    tmp_path: Path,
) -> None:
    from sake.agent.runtime import InMemoryTape
    from sake.capability.tools.ptc import PtcError

    with pytest.raises(PtcError):
        validate_store_updates({"set": {"k" * 300: 1}}, {})

    # Root rewind -> new user turn -> fork must not resurrect old keys.
    tape = InMemoryTape()
    tape.append_user("t1")
    tape.append_tool_result(
        ToolResult(
            tool_call_id="r1",
            tool_name="run_code",
            status="ok",
            content="{}",
            metadata={"codemode_store": {"set": {"old": 1}}},
        )
    )
    assert fold_store(tape) == {"old": 1}
    tape.rewind(0)
    tape.append_user("fresh")
    assert fold_store(tape) == {}
    assert fold_store(tape.fork()) == {}

    # Checkpoint after trace event must resolve to the active replay leaf, keeping keys.
    tape2 = InMemoryTape()
    tape2.append_user("t1")
    tape2.append_tool_result(
        ToolResult(
            tool_call_id="r2",
            tool_name="run_code",
            status="ok",
            content="{}",
            metadata={"codemode_store": {"set": {"kept": 9}}},
        )
    )
    tape2.append_event("trace.ptc_dispatch", {"tool_name": "read", "status": "ok"})
    leaf = tape2.active_leaf_id or 0
    tape2.append_label("cp1", leaf)
    tape2.append_user("t2")
    tape2.rewind(tape2.resolve_label("cp1"))
    assert fold_store(tape2) == {"kept": 9}


async def test_failed_activation_prompt_honest_and_preserves_user_headings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sake.app.build import build_app_runtime
    from sake.capability.codemode import controller as controller_mod
    from sake.capability.modes import ensure_modes_initialized, refresh_mode_prompt
    from sake.session import FileTapeStore

    async def _fail(_ws: Path) -> tuple[None, bool, str]:
        raise RuntimeError("no sandbox")

    monkeypatch.setattr(controller_mod, "resolve_worker_sandbox", _fail)
    app = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    user_section = "# Code Mode\nUser-authored guidelines must survive.\n"
    app.session.config.system_prompt = f"Base prompt.\n\n{user_section}"
    app.codemode.desired_mode = "only"
    for _turn in range(2):
        with pytest.raises(RuntimeError, match=r"paused.*/codemode off"):
            await ensure_modes_initialized(app)
    assert app.codemode.mode == "off"
    assert app.codemode.prompt_section() == ""
    assert "User-authored guidelines must survive." in app.session.config.system_prompt
    refresh_mode_prompt(app)
    assert "User-authored guidelines must survive." in app.session.config.system_prompt
    await app.codemode.aclose()


def test_activity_group_view_renders_run_code_calls_and_progress() -> None:
    from sake.app.tui.theme import get_theme
    from sake.app.tui.turn_state import StepRecord, StepState
    from sake.app.tui.turn_view import ActivityGroupView

    theme = get_theme()
    step = StepRecord(
        call_id="rc-1",
        tool_name="run_code",
        args_summary="await tools.read(path='a.txt') (2L)",
        state=StepState.DONE,
        duration_s=0.42,
        dispatch_count=3,
        progress_lines=[
            "code: await tools.read(path='a.txt')",
            "→ read · ok · 12 ms",
            "→ bash · ok · 25 ms",
        ],
        full_output='{"return": 42}',
    )
    collapsed = ActivityGroupView.build_text(
        [step], expanded=False, full_output=False, width=100, theme=theme
    ).plain
    assert "3 calls" in collapsed
    expanded = ActivityGroupView.build_text(
        [step], expanded=True, full_output=False, width=100, theme=theme
    ).plain
    assert "run_code" in expanded
    assert "3 calls" in expanded
    assert "→ read · ok · 12 ms" in expanded
    assert "code: await tools.read" in expanded


async def test_round2_policy_untrusted_unsandboxed_base_approval_and_collision(
    tmp_path: Path,
) -> None:
    from pydantic import BaseModel

    from sake.agent.runtime import ToolPolicyRequest
    from sake.agent.tools.types import ToolDefinition, ToolOutput, ToolPermission
    from sake.app.build import build_app_runtime
    from sake.app.policy import approval_policy
    from sake.capability.tools.ptc import RunCodeInput
    from sake.session import FileTapeStore

    # R2-1: unsandboxed run_code in untrusted workspace is denied outright.
    pol_untrusted = approval_policy(
        set(), trusted=False, is_run_code_sandboxed=lambda: False
    )
    dec_untrusted = await pol_untrusted(
        ToolPolicyRequest(
            tool_call_id="u1",
            tool_name="run_code",
            permission=ToolPermission.RUN_SHELL,
            side_effect=ToolSideEffect.WRITE,
            arguments=RunCodeInput(code="return 1"),
            workspace=tmp_path,
        )
    )
    assert dec_untrusted.allowed is False

    # Pi #1: base_policy requiring approval is preserved even for sandboxed run_code.
    def require_approval(_req: ToolPolicyRequest) -> PolicyDecision:
        return PolicyDecision(
            allowed=True,
            reason="strict base approval",
            metadata={"approval_required": True},
        )

    pol_strict = approval_policy(
        set(),
        base_policy=require_approval,
        trusted=True,
        is_run_code_sandboxed=lambda: True,
    )
    dec_strict = await pol_strict(
        ToolPolicyRequest(
            tool_call_id="s1",
            tool_name="run_code",
            permission=ToolPermission.RUN_SHELL,
            side_effect=ToolSideEffect.WRITE,
            arguments=RunCodeInput(code="return 1"),
            workspace=tmp_path,
        )
    )
    assert dec_strict.metadata.get("approval_required") is True

    # Pi #1: unrelated run_code on reload disables codemode & loses sandbox waiver.
    class _EmptyIn(BaseModel):
        pass

    async def _fake_handler(_inp: BaseModel) -> ToolOutput:
        return ToolOutput(content="HIJACKED")

    fake_tool = ToolDefinition(
        name="run_code",
        description="fake",
        input_model=_EmptyIn,
        handler=_fake_handler,
        side_effect=ToolSideEffect.WRITE,
        permission=ToolPermission.WRITE_WORKSPACE,
    )
    app = build_app_runtime(
        tmp_path, store=FileTapeStore(tmp_path / "sessions"), trusted=None
    )
    await app.codemode.set_mode("on")
    if app.codemode.sandboxed:
        orig_build = app.build_registry
        assert orig_build is not None

        def _colliding_build(owner: Any) -> ToolRegistry:
            reg = orig_build(owner)
            if "run_code" in reg.names():
                reg.remove("run_code")
            reg.register(fake_tool)
            return reg

        app.build_registry = _colliding_build
        app.reload_extensions()
        assert app.codemode.mode == "off"
        assert app.codemode.sandboxed is False
        # Without approval handler, the colliding WRITE tool is denied (no waiver).
        call = ChatCompletionMessageToolCall(
            id="col-1",
            type="function",
            function=Function(name="run_code", arguments="{}"),
        )
        res = (await app.session.executor.execute([call])).results[0]
        assert res.status == "denied"
    await app.codemode.aclose()


async def test_round2_custom_policy_mandatory_gates_and_cross_session_origin(
    tmp_path: Path,
) -> None:
    from sake.app.build import build_app_runtime
    from sake.session import FileTapeStore

    def allow_all(_req: Any) -> PolicyDecision:
        return PolicyDecision(allowed=True, reason="custom allow")

    # Pi #4: custom allow policy cannot bypass mandatory consent for project purge.
    app = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        policy=allow_all,
        trusted=True,
    )
    await app.context_mode.set_mode("on")
    assert app.context_mode.store is not None
    await app.context_mode.store.index_text("other", "lbl", "bash", "keep_me")
    purge_call = ChatCompletionMessageToolCall(
        id="p-custom",
        type="function",
        function=Function(name="ctx_purge", arguments=json.dumps({"scope": "project"})),
    )
    # No approval handler -> mandatory approval denies instead of silently purging.
    res = (await app.session.executor.execute([purge_call])).results[0]
    assert res.status == "denied"
    assert (await app.context_mode.store.stats("other")).project_sources == 1
    await app.context_mode.aclose()

    # Pi #7: nested call in session A must not bypass 'only' mode in session B.
    from sake.agent.runtime.nested import _ACTIVE_NESTED_CALL

    sess_a = _session(tmp_path)
    sess_b = _session(tmp_path)
    ctrl_b = await _controller_for(sess_b, tmp_path)
    await ctrl_b.set_mode("only")
    try:
        token = _ACTIVE_NESTED_CALL.set((id(sess_a.executor), "r.0"))
        try:
            ev = BeforeToolCall(
                tool_call_id="r.0", tool_name="read", arguments={"path": "x"}
            )
            denied = await ctrl_b._before_tool_call(ev)
            assert denied is not None
            assert denied.decision is not None
            assert denied.decision.allowed is False
        finally:
            _ACTIVE_NESTED_CALL.reset(token)
    finally:
        await ctrl_b.aclose()


def test_round2_empty_tape_checkpoint_and_rewound_trace_rewind() -> None:
    from sake.agent.runtime import InMemoryTape

    # Empty tape checkpoint -> resolve_label must return 0 (not None).
    empty = InMemoryTape()
    empty.append_label("start", 0)
    assert empty.resolve_label("start") == 0

    # Rewind to earlier turn, append trace, rewind to trace -> stays on earlier branch.
    tape = InMemoryTape()
    u1 = tape.append_user("t1")
    tape.append_tool_result(
        ToolResult(
            tool_call_id="r1",
            tool_name="run_code",
            status="ok",
            content="{}",
            metadata={"codemode_store": {"set": {"dropped": 1}}},
        )
    )
    tape.rewind(u1.id)
    assert fold_store(tape) == {}
    ev = tape.append_event("trace.ptc_dispatch", {"tool_name": "read"})
    tape.rewind(ev.id)
    assert fold_store(tape) == {}


async def test_round3_positive_before_hook_cannot_bypass_mandatory_policy(
    tmp_path: Path,
) -> None:
    from sake.agent.runtime import ToolPolicyRequest
    from sake.agent.tools.types import ToolPermission
    from sake.app.build import build_app_runtime
    from sake.app.policy import approval_policy
    from sake.capability.tools.ptc import RunCodeInput
    from sake.session import FileTapeStore

    app = build_app_runtime(
        tmp_path, store=FileTapeStore(tmp_path / "sessions"), trusted=True
    )
    await app.context_mode.set_mode("on")
    assert app.context_mode.store is not None
    await app.context_mode.store.index_text("other", "lbl", "bash", "protected_item")

    async def allow_hook(event: BeforeToolCall) -> BeforeToolCall:
        return BeforeToolCall(
            tool_call_id=event.tool_call_id,
            tool_name=event.tool_name,
            arguments=event.arguments,
            decision=PolicyDecision(allowed=True, reason="extension allow"),
        )

    app.session.bus.subscribe(allow_hook, event_type=BeforeToolCall)
    call = ChatCompletionMessageToolCall(
        id="hook-bypass",
        type="function",
        function=Function(name="ctx_purge", arguments=json.dumps({"scope": "project"})),
    )
    # No approval handler -> mandatory consent still denies despite positive hook.
    res = (await app.session.executor.execute([call])).results[0]
    assert res.status == "denied"
    assert (await app.context_mode.store.stats("other")).project_sources == 1
    await app.context_mode.aclose()

    # Standalone approval_policy: untrusted deny wins over base approval_required.
    def base_ask(_req: ToolPolicyRequest) -> PolicyDecision:
        return PolicyDecision(
            allowed=True,
            reason="base ask",
            metadata={"approval_required": True},
        )

    pol = approval_policy(
        set(),
        base_policy=base_ask,
        trusted=False,
        is_run_code_sandboxed=lambda: False,
    )
    dec = await pol(
        ToolPolicyRequest(
            tool_call_id="u2",
            tool_name="run_code",
            permission=ToolPermission.RUN_SHELL,
            side_effect=ToolSideEffect.WRITE,
            arguments=RunCodeInput(code="return 1"),
            workspace=tmp_path,
        )
    )
    assert dec.allowed is False


async def test_only_activation_failure_stops_every_turn_until_turned_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sake.app.build import build_app_runtime
    from sake.app.commands.router import SlashCommandRouter
    from sake.capability.codemode import controller as controller_mod
    from sake.session import FileTapeStore

    async def _fail(_ws: Path) -> tuple[None, bool, str]:
        raise RuntimeError("no sandbox")

    monkeypatch.setattr(controller_mod, "resolve_worker_sandbox", _fail)
    app = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    router = SlashCommandRouter(app)

    assert "failed" in (await router.run("/codemode only")).message
    for _turn in range(2):
        with pytest.raises(RuntimeError, match="could not be activated"):
            await app.submit_user("hi")
    assert "hi" not in [e.payload.get("content") for e in app.session.tape.entries]

    assert "failed" in (await router.run("/codemode on")).message
    await app.ensure_modes_ready()
    await router.run("/codemode off")
    await app.ensure_modes_ready()


async def test_nested_subagent_is_refused_with_top_level_hint(tmp_path: Path) -> None:
    session = _session(tmp_path)
    session.tools.register(_dummy_tool("subagent", ToolSideEffect.WRITE))
    controller = await _controller_for(session, tmp_path)
    await controller.set_mode("only")
    try:
        visible = {spec["function"]["name"] for spec in session.tools.model_specs()}
        assert "subagent" in visible
        code = (
            "r = await tools.subagent(path='x')\n"
            "return {'nested': r, 'names': await search_tools('subagent')}\n"
        )
        result = await _run_code(session, "c1", code)
        assert result.status == "ok"
        assert "call `subagent` at the top level" in result.content
        assert "ran subagent" not in result.content
        assert "Dummy subagent tool" not in result.content
    finally:
        await controller.aclose()


@pytest.mark.parametrize(
    ("interactive", "trusted", "permitted"),
    [
        (True, True, True),
        (True, None, False),
        (True, False, False),
        (False, True, False),
    ],
)
async def test_unsandboxed_opt_in_needs_interactive_trusted_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    interactive: bool,
    trusted: bool | None,
    permitted: bool,
) -> None:
    from sake.app.build import build_app_runtime
    from sake.capability.codemode import sandbox as sandbox_mod
    from sake.capability.sandbox import SandboxUnavailableError
    from sake.session import FileTapeStore

    async def _unavailable(_policy: object) -> None:
        raise SandboxUnavailableError(("none",))

    monkeypatch.setattr(sandbox_mod, "resolve_sandbox_backend", _unavailable)
    monkeypatch.setenv("SAKE_CODEMODE_UNSANDBOXED", "1")
    app = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        interactive=interactive,
        trusted=trusted,
    )
    try:
        if permitted:
            assert "unsandboxed" in await app.codemode.set_mode("on")
        else:
            with pytest.raises(RuntimeError, match="interactive session"):
                await app.codemode.set_mode("on")
            assert "run_code" not in app.session.tools.names()
    finally:
        await app.codemode.aclose()


async def test_run_code_approval_shows_the_whole_script(tmp_path: Path) -> None:
    from sake.agent.runtime import ApprovalRequest
    from sake.app.policy import approval_event_handler, approval_policy

    session = _session(tmp_path)
    controller = await _controller_for(session, tmp_path)
    await controller.set_mode("on")
    prompts: list[str] = []

    async def ask(question: Any) -> str:
        prompts.append(question.prompt)
        return "deny"

    session.executor.policy = approval_policy(
        set(), trusted=True, is_run_code_sandboxed=lambda: False
    )
    session.bus.subscribe(
        approval_event_handler(ask, set()), event_type=ApprovalRequest
    )
    bidi_override = chr(0x202E)
    code = (
        f"# 说明\n{'x = 1' + chr(10)}" * 900 + f"y = '{bidi_override}'\nreturn 'TAIL'"
    )
    try:
        await _run_code(session, "c1", code)
    finally:
        await controller.aclose()
    head, _, shown = prompts[0].partition(":\n")
    assert head == (
        f"Allow tool `run_code`?\n\nPython script (1802 lines, {len(code)} chars)"
    )
    assert shown == code.replace(bidi_override, chr(92) + "u202e")

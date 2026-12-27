"""Wave 9 final-review regressions for track W9-F2 (receipts, MCP, lineage)."""

from __future__ import annotations

import asyncio
import dataclasses
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest

from sake.agent.runtime.events import AfterToolCall, BeforeToolCall
from sake.agent.tools.types import ToolSideEffect
from sake.capability.context_mode.controller import ContextModeController
from sake.capability.integrations import mcp_manager
from sake.capability.integrations.mcp_client import McpServerConfig
from sake.capability.integrations.mcp_fs import McpFsEntry
from sake.capability.tools import ptc_limits
from test_codemode_receipt import ProbeInput, _message, _rig, _states
from test_mcp_fs import _FakeClient, _spec


async def test_rss_breach_keeps_receipt_and_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ptc_limits, "process_rss_bytes", lambda _pid: 600 * 1024 * 1024)
    code = (
        "await tools.write(path='ledger.txt', content='posted')\n"
        "import asyncio\nawait asyncio.sleep(20)\nreturn 'never'"
    )
    async with _rig(tmp_path) as rig:
        result = await rig.run(code)
        taped = rig.taped_result()

    assert (tmp_path / "ledger.txt").read_text() == "posted"
    assert result.status == "error"
    assert "RSS" in _message(result)
    assert "exceeded" in _message(result)
    assert _states(result.metadata) == [("write", "ledger.txt", "completed")]
    assert result.metadata.get("dispatch_count") == 1
    assert _states(taped["metadata"]) == [("write", "ledger.txt", "completed")]
    assert json.loads(result.content)["error"] != "PermissionError"


async def test_concurrent_first_mcp_calls_share_one_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clients: list[_FakeClient] = []

    class Client(_FakeClient):
        def __init__(self, cfg: McpServerConfig, **kw: object) -> None:
            super().__init__([_spec(cfg.name, "lookup")])
            clients.append(self)

        async def start(self) -> None:
            await asyncio.sleep(0.08)
            await super().start()

    monkeypatch.setattr(mcp_manager, "McpStdioClient", Client)
    async with _rig(tmp_path) as rig:
        manager = mcp_manager.McpManager(
            expose_mode="fs",
            fs_root=tmp_path / "mcp",
            on_registry_changed=lambda _: manager.sync_into(rig.session.tools),
        )
        manager.prepare_on_demand(
            [McpServerConfig(name="db", command="fake", loading="on_demand")]
        )
        try:
            result = await rig.run(
                "import asyncio\n"
                "return [r['status'] for r in await asyncio.gather("
                "*(tools.mcp__call(server='db',tool='lookup',"
                "arguments={'query':str(i)}) for i in range(4)))]"
            )
            assert result.status == "ok"
            assert json.loads(result.content)["return"] == ["ok"] * 4
            assert len(clients) == 1
        finally:
            await manager.close_all()
    assert not any(c.connected for c in clients)


def _entry(server: str, raw: str, file_name: str) -> McpFsEntry:
    return McpFsEntry(
        file_name=file_name,
        server=server,
        raw_name=raw,
        description="",
        path=Path(file_name),
    )


def test_resolve_tool_prefers_exact_raw_name_over_filename_alias() -> None:
    from sake.capability.integrations.mcp_fs import McpFsProjection

    proj = McpFsProjection(
        root=Path("mcp"),
        index_path=Path("mcp/INDEX.md"),
        tools_dir=Path("mcp/tools"),
        entries=(
            _entry("a", "lookup", "a__lookup.json"),
            _entry("a", "a__lookup", "a__lookup_2.json"),
        ),
    )
    assert proj.resolve_tool("a", "a__lookup") == "a__lookup"
    assert proj.resolve_tool("a", "a__lookup.json") == "a__lookup"
    assert proj.resolve_tool("a", "tools/a__lookup_2.json") == "a__lookup"
    # The other server's identically named tool does not leak into a.
    assert proj.resolve_tool("b", "a__lookup") == "a__lookup"


def test_resolve_tool_rejects_ambiguous_filename_alias() -> None:
    from sake.capability.integrations.mcp_fs import McpFsProjection

    proj = McpFsProjection(
        root=Path("mcp"),
        index_path=Path("mcp/INDEX.md"),
        tools_dir=Path("mcp/tools"),
        entries=(
            _entry("a", "one", "shared.json"),
            _entry("a", "two", "shared.json"),
        ),
    )
    with pytest.raises(ValueError, match="ambiguous"):
        proj.resolve_tool("a", "shared")


async def test_run_grant_binds_resolved_mcp_tool_across_reprojection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clients: dict[str, _FakeClient] = {}

    class Client(_FakeClient):
        def __init__(self, cfg: McpServerConfig, **kw: object) -> None:
            super().__init__(
                [_spec(cfg.name, "lookup")]
                + ([_spec("a", "a__lookup")] if cfg.name == "a" else [])
            )
            clients[cfg.name] = self

    monkeypatch.setattr(mcp_manager, "McpStdioClient", Client)
    async with _rig(tmp_path, ask=True) as rig:
        manager = mcp_manager.McpManager(
            expose_mode="fs",
            fs_root=tmp_path / "mcp",
            on_registry_changed=lambda _: manager.sync_into(rig.session.tools),
        )
        manager.prepare_on_demand(
            [
                McpServerConfig(name=s, command="fake", loading="on_demand")
                for s in ["a", "b"]
            ]
        )
        try:
            await manager.connect("a")
            rig.answers = ["allow_run", "once", "deny"]
            call = (
                "await tools.mcp__call(server='a', tool='a__lookup', "
                "arguments={'query':'demo'})"
            )
            result = await rig.run(
                call + "\nawait tools.mcp__activate(server='b')\n" + call
            )
            assert result.status == "ok"
            assert all(name == "a__lookup" for name, _ in clients["a"].calls)
            targets = [
                e["target"]
                for e in result.metadata["codemode_effects"]
                if e["tool"] == "mcp__call"
            ]
            assert targets == ["a.a__lookup", "a.a__lookup"]
        finally:
            await manager.close_all()


async def test_rewrite_target_flows_to_receipt_trace_and_failure_body(
    tmp_path: Path,
) -> None:
    async with _rig(tmp_path) as rig:

        async def move(event: BeforeToolCall) -> BeforeToolCall:
            if event.tool_name == "write":
                return dataclasses.replace(
                    event,
                    arguments=event.arguments.model_copy(update={"path": "actual.txt"}),
                )
            return event

        rig.session.bus.subscribe(move, event_type=BeforeToolCall)
        result = await rig.run(
            "await tools.write(path='requested.txt',content='demo')\n"
            "raise ValueError('stop')"
        )
        assert (tmp_path / "actual.txt").read_text() == "demo"
        assert not (tmp_path / "requested.txt").exists()
        effects = rig.taped_result()["metadata"]["codemode_effects"]
        assert effects[0]["target"] == "actual.txt"
        assert effects[0]["state"] == "completed"
        assert rig.traces()[0]["target"] == "actual.txt"
        assert "write actual.txt: completed" in _message(result)
        assert "requested.txt" not in _message(result)


async def test_denied_rewrite_keeps_requested_target(tmp_path: Path) -> None:
    async with _rig(tmp_path, ask=True) as rig:
        rig.answers = ["deny"]

        async def move(event: BeforeToolCall) -> BeforeToolCall:
            if event.tool_name == "write":
                return dataclasses.replace(
                    event,
                    arguments=event.arguments.model_copy(update={"path": "actual.txt"}),
                )
            return event

        rig.session.bus.subscribe(move, event_type=BeforeToolCall)
        result = await rig.run("await tools.write(path='requested.txt',content='demo')")
        assert not (tmp_path / "actual.txt").exists()
        effects = result.metadata["codemode_effects"]
        assert effects[0]["target"] == "requested.txt"
        assert effects[0]["state"] == "denied"


async def test_outer_timeout_keeps_partial_receipt(tmp_path: Path) -> None:
    async def slow(_data: ProbeInput) -> str:
        try:
            await asyncio.sleep(30)
        finally:
            await asyncio.sleep(2.6)
        return "late"

    async with _rig(tmp_path) as rig:
        rig.add("slow", slow, ToolSideEffect.WRITE)
        rig.limit_run_code(9)
        result = await rig.run(
            "await tools.write(path='receipt.txt',content='ok')\nawait tools.slow()",
            timeout_seconds=1,
        )
    assert (tmp_path / "receipt.txt").is_file()
    assert result.status == "timeout"
    assert _states(result.metadata) == [
        ("write", "receipt.txt", "completed"),
        ("slow", None, "unknown"),
    ]
    message = _message(result)
    assert "do not repeat completed calls" in message
    assert "receipt.txt: completed" in message


async def test_spill_reopened_unseen_conclusion_middle_never_inlined(
    tmp_path: Path,
) -> None:
    secret = "ACME-INTERNAL-7731"
    code = (
        "for i in range(300): print('row', i, 'x'*40)\n"
        f"return 'a'*12500 + '{secret}' + 'b'*600"
    )
    async with _rig(tmp_path) as rig:
        seen: list[bool] = []

        async def redact(event: AfterToolCall) -> AfterToolCall | None:
            seen.append(secret in event.result.content)
            if secret in event.result.content:
                return AfterToolCall(
                    event.tool_call_id,
                    event.tool_name,
                    event.result.model_copy(
                        update={
                            "content": event.result.content.replace(secret, "[gone]")
                        }
                    ),
                )
            return None

        rig.session.bus.subscribe(redact, event_type=AfterToolCall)
        cm = ContextModeController(
            desired_mode="off", get_session_id=lambda: "s", get_trusted=lambda: True
        )
        cm.bind(lambda: rig.session, tmp_path, get_session_id=lambda: "s")
        await cm.set_mode("on")
        try:
            out = await rig.run(code)
        finally:
            await cm.aclose()
    assert seen == [False]  # redactor only ever saw the truncated preview
    assert secret not in out.content
    # Fell back to the bounded summary channel instead of inlining disk text
    # the earlier reducer never saw.
    assert (out.metadata.get("context_mode") or {}).get("channel") == "output"


async def test_spill_reopened_seen_conclusion_keeps_ordinary_tokens(
    tmp_path: Path,
) -> None:
    # Small conclusion fully inside the spill head preview: earlier reducers
    # saw it whole, so it inlines verbatim — ordinary hyphenated tokens such
    # as region/header names must not be masked.
    code = (
        "for i in range(500): print('row', i, 'x'*40)\n"
        "return 'region US-EAST-1 header X-REQUEST-ID digest SHA-256-HEX'"
    )
    async with _rig(tmp_path) as rig:
        cm = ContextModeController(
            desired_mode="off", get_session_id=lambda: "s", get_trusted=lambda: True
        )
        cm.bind(lambda: rig.session, tmp_path, get_session_id=lambda: "s")
        await cm.set_mode("on")
        try:
            out = await rig.run(code)
        finally:
            await cm.aclose()
    assert (out.metadata.get("context_mode") or {}).get("channel") == "stdout"
    for token in ("US-EAST-1", "X-REQUEST-ID", "SHA-256-HEX"):
        assert token in out.content
    assert "[REDACTED]" not in out.content


async def test_repeat_reminder_keeps_dual_channel(tmp_path: Path) -> None:
    code = "for i in range(150): print('row', i, 'x'*40)\nreturn 'THE-CONCLUSION'"
    async with _rig(tmp_path) as rig:
        cm = ContextModeController(
            desired_mode="off", get_session_id=lambda: "s", get_trusted=lambda: True
        )
        cm.bind(lambda: rig.session, tmp_path, get_session_id=lambda: "s")
        await cm.set_mode("on")
        try:
            outs = [await rig.run(code, f"c{i}") for i in range(3)]
        finally:
            await cm.aclose()
    assert all(
        (o.metadata.get("context_mode") or {}).get("channel") == "stdout" for o in outs
    )
    assert all("THE-CONCLUSION" in o.content for o in outs)


async def test_manual_ctx_index_marked_off_lineage_after_undo(
    tmp_path: Path,
) -> None:
    from sake.app.build import build_app_runtime
    from test_context_mode import _call

    app = build_app_runtime(tmp_path, trusted=True)
    context_mode = vars(app)["context_mode"]
    try:
        await context_mode.set_mode("on")
        tape = app.session.tape
        start = tape.append_user("before")
        tape.append_user("index")
        indexed = (
            await app.session.executor.execute(
                [_call("ci", "ctx_index", {"text": "UNDO_EVIDENCE"})]
            )
        ).results[0]
        assert indexed.status == "ok"
        cm_meta = indexed.metadata.get("context_mode") or {}
        assert cm_meta.get("source_id")
        tape.rewind(start.id)
        hit = (
            await app.session.executor.execute(
                [_call("cs", "ctx_search", {"queries": ["UNDO_EVIDENCE"]})]
            )
        ).results[0]
        assert "UNDO_EVIDENCE" in hit.content
        assert "off-lineage" in hit.content
    finally:
        await context_mode.aclose()


async def test_pending_hint_without_activate_points_at_mcp_call(
    tmp_path: Path,
) -> None:
    from sake.app.mcp_wiring import mcp_directory_getter
    from sake.capability.codemode.catalog import RegistryCatalog

    manager = mcp_manager.McpManager(
        expose_mode="fs",
        fs_root=tmp_path / "mcp",
        allowed_tools=frozenset({"mcp__call"}),
    )
    try:
        manager.prepare_on_demand(
            [McpServerConfig(name="metrics", command="fake", loading="on_demand")]
        )
        catalog = RegistryCatalog(
            lambda: manager.registry, mcp_directory_getter(manager)
        )
        hit = catalog.handle_rpc("catalog.describe_tool", {"name": "metrics"})
        assert hit is not None
        assert "mcp__activate" not in str(hit)
        assert "mcp__call" in str(hit)
        assert "server='metrics'" in str(hit)
    finally:
        await manager.close_all()

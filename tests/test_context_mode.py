"""Tests for Context Mode: chunker, FTS5 store/search, interceptor, tools."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

import pytest

from sake.agent.runtime import RuntimeConfig, RuntimeSession
from sake.agent.runtime.events import AfterToolCall
from sake.agent.tools.types import ToolResult, ToolSideEffect
from sake.capability.context_mode.chunker import chunk_text
from sake.capability.context_mode.controller import (
    ContextModeController,
    effective_context_mode,
)
from sake.capability.context_mode.interceptor import (
    DEFAULT_TRIGGER_BYTES,
    SKIP_TOOLS,
    ContextInterceptor,
)
from sake.capability.context_mode.search import (
    build_fts_query,
    clip_snippet,
    extract_short_tokens,
    fuse_rrf,
)
from sake.capability.context_mode.store import (
    ContextStore,
    context_db_path,
    probe_fts5,
)
from sake.capability.context_mode.tools import (
    CtxIndexInput,
    CtxPurgeInput,
    CtxSearchInput,
    CtxStatsInput,
    make_context_tools,
)
from sake.capability.tools.local import LocalOperations
from sake.provider.types import ChatCompletionMessageToolCall, Function


@pytest.fixture(autouse=True)
def _sake_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "sake-home"))
    monkeypatch.delenv("SAKE_CONTEXT_MODE", raising=False)
    monkeypatch.delenv("SAKE_CODEMODE", raising=False)


async def _make_store(tmp_path: Path) -> ContextStore:
    store = ContextStore(tmp_path)
    await store.init()
    return store


def _call(call_id: str, name: str, args: dict) -> ChatCompletionMessageToolCall:
    return ChatCompletionMessageToolCall(
        id=call_id,
        type="function",
        function=Function(name=name, arguments=json.dumps(args)),
    )


# --- chunker -------------------------------------------------------------------


def test_chunker_splits_on_markdown_headings() -> None:
    text = "# Alpha\nbody one\n## Beta\nbody two\n"
    chunks = chunk_text(text)
    headings = [chunk.heading for chunk in chunks]
    assert "# Alpha" in headings
    assert "# Beta" in headings or any("Beta" in h for h in headings)
    assert chunks[0].index == 0


def test_chunker_preserves_fenced_block_when_it_fits() -> None:
    fence = "```python\n" + "".join(f"line {i}\n" for i in range(20)) + "```\n"
    text = f"# Code\nbefore\n{fence}after\n"
    chunks = chunk_text(text, max_bytes=4096)
    joined = "".join(chunk.content for chunk in chunks)
    assert fence.strip() in joined
    assert "line 19" in joined


def test_chunker_splits_oversized_at_utf8_boundaries() -> None:
    text = "错误处" * 500
    chunks = chunk_text(text, max_bytes=100)
    assert chunks
    assert all(len(chunk.content.encode("utf-8")) <= 100 for chunk in chunks)
    assert "".join(chunk.content for chunk in chunks) == text


def test_chunker_empty_and_small_text() -> None:
    assert chunk_text("") == []
    chunks = chunk_text("hello")
    assert len(chunks) == 1
    assert chunks[0].content == "hello"


# --- search helpers ------------------------------------------------------------


def test_build_fts_query_quotes_and_escapes() -> None:
    query = build_fts_query('  src/sake/agent/runner.py  "weird token ')
    # Internal quotes are FTS-escaped by doubling inside the quoted token.
    assert query == '"src/sake/agent/runner.py" OR """weird" OR "token"'
    assert build_fts_query("") == ""
    assert "\x00" not in build_fts_query("a\x00b c")


def test_extract_short_tokens_finds_two_char_tokens() -> None:
    assert extract_short_tokens("错误 a hello 错误") == ["错误", "a"]
    assert extract_short_tokens("hello world") == []


def test_clip_snippet_caps_bytes_and_centers_match() -> None:
    content = "x" * 5000 + " needleword " + "y" * 5000
    snippet = clip_snippet(content, "needleword", max_bytes=800)
    assert len(snippet.encode("utf-8")) <= 800
    assert "needleword" in snippet
    assert "错误" in clip_snippet("错误" * 1000, "错误", max_bytes=100)


def test_fuse_rrf_orders_by_fused_score() -> None:
    fused = fuse_rrf([[1, 2], [2, 3]])
    assert fused[0][0] == 2
    assert [chunk_id for chunk_id, _score in fused] == [2, 1, 3]


def test_effective_context_mode_env_wins_over_prefs() -> None:
    assert effective_context_mode(None) == "off"
    assert effective_context_mode("on") == "on"
    os.environ["SAKE_CONTEXT_MODE"] = "OFF"
    assert effective_context_mode("on") == "off"
    os.environ["SAKE_CONTEXT_MODE"] = "bogus"
    assert effective_context_mode("on") == "on"


# --- store ---------------------------------------------------------------------


async def test_store_indexes_and_searches_punctuation_paths(tmp_path: Path) -> None:
    store = await _make_store(tmp_path)
    try:
        text = (
            "# Report\nerrors in src/sake/agent/runner.py and foo-bar baz\n"
            + "filler line\n" * 40
        )
        await store.index_text("s1", "bash", "bash", text)
        for query in ("src/sake/agent/runner.py", "foo-bar", "runner.py"):
            hits = (await store.search([query], session_id="s1"))[query]
            assert hits, query
            assert hits[0].public_id == "s1"
            assert len(hits[0].snippet.encode("utf-8")) <= 800
    finally:
        await store.aclose()


async def test_store_cjk_trigram_and_instr_fallback(tmp_path: Path) -> None:
    store = await _make_store(tmp_path)
    try:
        await store.index_text("s1", "log", "bash", "# 日志\n错误处发生了故障\n")
        trigram_hits = (await store.search(["错误处"], session_id="s1"))["错误处"]
        assert trigram_hits
        instr_hits = (await store.search(["错误"], session_id="s1"))["错误"]
        assert instr_hits
    finally:
        await store.aclose()


async def test_store_session_scope_isolates_project_scope_shares(
    tmp_path: Path,
) -> None:
    store = await _make_store(tmp_path)
    try:
        await store.index_text("sess-a", "doc", "bash", "# Doc\nuniquezebras\n")
        own = (await store.search(["uniquezebras"], session_id="sess-a"))[
            "uniquezebras"
        ]
        other_session = (await store.search(["uniquezebras"], session_id="sess-b"))[
            "uniquezebras"
        ]
        project = (
            await store.search(["uniquezebras"], session_id="sess-b", scope="project")
        )["uniquezebras"]
        assert own
        assert other_session == []
        assert project
    finally:
        await store.aclose()


async def test_store_redacts_secrets_before_storage(tmp_path: Path) -> None:
    store = await _make_store(tmp_path)
    try:
        await store.index_text(
            "s1", "bash", "bash", "# Env\npassword=hunter2secretvalue here\n"
        )
        hits = (await store.search(["hunter2secretvalue"], session_id="s1"))[
            "hunter2secretvalue"
        ]
        assert hits == []
        nearby = (await store.search(["password"], session_id="s1"))["password"]
        assert nearby
        assert "hunter2secretvalue" not in nearby[0].snippet
    finally:
        await store.aclose()


async def test_store_purge_and_stats(tmp_path: Path) -> None:
    store = await _make_store(tmp_path)
    try:
        big = "# Big\n" + ("payload line\n" * 400)
        first = await store.index_text("s1", "a", "bash", big, is_auto=True)
        second = await store.index_text("s1", "b", "bash", "# Small\n")
        await store.set_returned_bytes(first.public_id, 100)
        stats = await store.stats("s1")
        assert stats.session_sources == 2
        assert stats.project_sources == 2
        assert stats.auto_raw_bytes == first.raw_bytes
        assert stats.returned_bytes == 100
        assert stats.saved_bytes == first.raw_bytes - 100
        assert stats.saved_fraction > 0.9

        removed = await store.purge("s1", scope="source", source=first.public_id)
        assert removed == 1
        assert (await store.stats("s1")).session_sources == 1
        assert second.public_id.startswith("s")

        assert await store.purge("s1", scope="session") == 1
        assert (await store.stats("s1")).project_sources == 0
    finally:
        await store.aclose()


async def test_store_concurrent_indexing_is_safe(tmp_path: Path) -> None:
    store = await _make_store(tmp_path)
    try:
        results = await asyncio.gather(
            *(
                store.index_text("s1", f"doc{i}", "bash", f"# Doc {i}\ncontent {i}\n")
                for i in range(6)
            )
        )
        assert len({item.public_id for item in results}) == 6
        stats = await store.stats("s1")
        assert stats.session_chunks >= 6
    finally:
        await store.aclose()


def test_context_db_path_resists_workspace_hash_collisions(tmp_path: Path) -> None:
    left = tmp_path / "a-b" / "c"
    right = tmp_path / "a" / "b-c"
    left.mkdir(parents=True)
    right.mkdir(parents=True)
    left_db = context_db_path(left)
    right_db = context_db_path(right)
    assert left_db != right_db
    assert left_db.parent.name != right_db.parent.name
    if sys.platform != "win32":
        assert left_db.stat().st_mode & 0o777 == 0o600


def test_probe_fts5_reports_dual_tokenizer_support() -> None:
    ok, reason = probe_fts5()
    assert ok is True
    assert reason is None


# --- interceptor ---------------------------------------------------------------


def _result(
    content: str, *, tool_name: str = "bash", metadata: dict | None = None
) -> ToolResult:
    return ToolResult(
        tool_call_id="call-1",
        tool_name=tool_name,
        status="ok",
        content=content,
        metadata=metadata or {},
    )


async def test_interceptor_skips_small_and_excluded_outputs(tmp_path: Path) -> None:
    store = await _make_store(tmp_path)
    try:
        interceptor = ContextInterceptor(
            store, workspace=tmp_path, get_session_id=lambda: "s1"
        )
        big = "# Big\n" + ("line\n" * 2000)
        assert (
            await interceptor.handle(AfterToolCall("call-1", "bash", _result("small")))
            is None
        )
        for tool_name in ("read", "edit", "write", "memory_search", "ctx_search"):
            outcome = await interceptor.handle(
                AfterToolCall("call-1", tool_name, _result(big))
            )
            assert outcome is None, tool_name
        assert "read" in SKIP_TOOLS
        from sake.agent.runtime.nested import _ACTIVE_NESTED_CALL

        token = _ACTIVE_NESTED_CALL.set((0, "nested-active-1"))
        try:
            nested = await interceptor.handle(
                AfterToolCall("nested-active-1", "bash", _result(big))
            )
            assert nested is None
        finally:
            _ACTIVE_NESTED_CALL.reset(token)
        # A top-level provider ID containing dots must still be indexed.
        dotted = await interceptor.handle(
            AfterToolCall("functions.bash:0", "bash", _result(big))
        )
        assert dotted is not None
        assert "[context-mode indexed s1:" in dotted.result.content
        failed = _result(big)
        failed = failed.model_copy(update={"status": "error"})
        assert await interceptor.handle(AfterToolCall("call-1", "bash", failed)) is None
    finally:
        await store.aclose()


async def test_interceptor_replaces_oversized_output_with_pointer(
    tmp_path: Path,
) -> None:
    store = await _make_store(tmp_path)
    try:
        interceptor = ContextInterceptor(
            store, workspace=tmp_path, get_session_id=lambda: "s1"
        )
        big = "# Finding\n" + ("filler\n" * 900) + "NEEDLE99\n"
        assert len(big.encode()) > DEFAULT_TRIGGER_BYTES
        outcome = await interceptor.handle(
            AfterToolCall("call-1", "bash", _result(big))
        )
        assert outcome is not None
        content = outcome.result.content
        assert "[context-mode indexed s1:" in content
        assert "ctx_search" in content
        assert 'source="s1"' in content
        assert len(content.encode()) < len(big.encode())
        hits = (await store.search(["NEEDLE99"], session_id="s1"))["NEEDLE99"]
        assert hits
        stats = await store.stats("s1")
        assert stats.returned_bytes == len(content.encode())
    finally:
        await store.aclose()


async def test_interceptor_indexes_full_spilled_artifact(tmp_path: Path) -> None:
    from sake.agent.runtime.spill import SpillStore

    store = await _make_store(tmp_path)
    try:
        full = "# Spilled\n" + ("filler line\n" * 600) + "SPILLNEEDLE\n"
        preview, ref = await SpillStore().spill(
            tmp_path, "call-9", full, session_id="s1", max_bytes=200
        )
        assert ref is not None
        result = _result(preview, metadata={"spill_ref": ref.model_dump()})
        interceptor = ContextInterceptor(
            store, workspace=tmp_path, get_session_id=lambda: "s1"
        )
        outcome = await interceptor.handle(AfterToolCall("call-9", "bash", result))
        assert outcome is not None
        hits = (await store.search(["SPILLNEEDLE"], session_id="s1"))["SPILLNEEDLE"]
        assert hits
    finally:
        await store.aclose()


async def test_interceptor_indexes_spilled_artifact_in_external_artifact_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sake.agent.runtime.spill import SpillStore

    artifact_dir = tmp_path / "external-artifacts"
    monkeypatch.setenv("SAKE_ARTIFACT_DIR", str(artifact_dir))
    store = await _make_store(tmp_path)
    try:
        full = "# Spilled\n" + ("filler line\n" * 600) + "EXTSPILLNEEDLE\n"
        preview, ref = await SpillStore().spill(
            tmp_path, "call-10", full, session_id="s1", max_bytes=200
        )
        assert ref is not None
        assert Path(ref.artifact_path).is_relative_to(artifact_dir)
        result = _result(preview, metadata={"spill_ref": ref.model_dump()})
        interceptor = ContextInterceptor(
            store, workspace=tmp_path, get_session_id=lambda: "s1"
        )
        outcome = await interceptor.handle(AfterToolCall("call-10", "bash", result))
        assert outcome is not None
        hits = (await store.search(["EXTSPILLNEEDLE"], session_id="s1"))[
            "EXTSPILLNEEDLE"
        ]
        assert hits
    finally:
        await store.aclose()


async def test_interceptor_falls_back_when_store_fails(tmp_path: Path) -> None:
    class _BrokenStore:
        async def index_text(self, *_args: object, **_kwargs: object) -> None:
            raise RuntimeError("db on fire")

    interceptor = ContextInterceptor(
        _BrokenStore(),  # type: ignore[arg-type]
        workspace=tmp_path,
        get_session_id=lambda: "s1",
    )
    big = "# Big\n" + ("line\n" * 2000)
    outcome = await interceptor.handle(AfterToolCall("call-1", "bash", _result(big)))
    assert outcome is None


# --- tools + controller --------------------------------------------------------


async def test_ctx_tools_direct_handlers(tmp_path: Path) -> None:
    store = await _make_store(tmp_path)
    try:
        (tmp_path / "doc.md").write_text("# Doc\nsearchablequokka\n", encoding="utf-8")
        tools = {
            tool.name: tool
            for tool in make_context_tools(
                store,
                workspace=tmp_path,
                get_session_id=lambda: "s1",
                operations=LocalOperations(tmp_path),
            )
        }
        indexed = await tools["ctx_index"].handler(CtxIndexInput(path="doc.md"))
        assert "Indexed s1:" in indexed.content
        found = await tools["ctx_search"].handler(
            CtxSearchInput(queries=["searchablequokka"])
        )
        assert "searchablequokka" in found.content
        stats = await tools["ctx_stats"].handler(CtxStatsInput())
        assert "Context Mode stats" in stats.content
        assert tools["ctx_purge"].side_effect is ToolSideEffect.WRITE
        purged = await tools["ctx_purge"].handler(CtxPurgeInput(scope="session"))
        assert "Purged 1" in purged.content
    finally:
        await store.aclose()


async def test_ctx_index_requires_exactly_one_input(tmp_path: Path) -> None:
    store = await _make_store(tmp_path)
    try:
        tools = {
            tool.name: tool
            for tool in make_context_tools(
                store, workspace=tmp_path, get_session_id=lambda: "s1"
            )
        }
        with pytest.raises(Exception, match="exactly one"):
            await tools["ctx_index"].handler(CtxIndexInput())
        with pytest.raises(Exception, match="exactly one"):
            await tools["ctx_index"].handler(CtxIndexInput(path="a", text="b"))
    finally:
        await store.aclose()


async def test_ctx_index_workspace_escape_denied_by_pipeline(tmp_path: Path) -> None:
    from sake.capability.tools.registry import create_core_registry

    store = await _make_store(tmp_path)
    try:
        registry = create_core_registry(tmp_path, operations=LocalOperations(tmp_path))
        for tool_def in make_context_tools(
            store, workspace=tmp_path, get_session_id=lambda: "s1"
        ):
            registry.register(tool_def)
        session = RuntimeSession(RuntimeConfig(workspace=tmp_path), registry)
        batch = await session.executor.execute(
            [_call("e1", "ctx_index", {"path": "../outside.txt"})]
        )
        result = batch.results[0]
        assert result.status == "denied"
        assert "escapes_workspace" in result.content
    finally:
        await store.aclose()


async def test_context_mode_controller_on_off_cycle(tmp_path: Path) -> None:
    from sake.capability.tools.registry import create_core_registry

    registry = create_core_registry(tmp_path, operations=LocalOperations(tmp_path))
    session = RuntimeSession(RuntimeConfig(workspace=tmp_path), registry)
    controller = ContextModeController(
        desired_mode="off", get_session_id=lambda: "sess-x"
    )
    controller.bind(lambda: session, tmp_path, get_session_id=lambda: "sess-x")
    assert controller.prompt_section() == ""
    message = await controller.set_mode("on")
    assert "on" in message
    assert set(controller.store is not None for _ in [0]) == {True}
    names = session.tools.names()
    for name in ("ctx_index", "ctx_search", "ctx_stats", "ctx_purge"):
        assert name in names
    assert "# Context Mode" in controller.prompt_section()
    (tmp_path / "note.txt").write_text("# Note\nindexedviactx\n", encoding="utf-8")
    batch = await session.executor.execute(
        [_call("i1", "ctx_index", {"path": "note.txt"})]
    )
    assert batch.results[0].status == "ok"
    search = await session.executor.execute(
        [_call("s1", "ctx_search", {"queries": ["indexedviactx"]})]
    )
    assert "indexedviactx" in search.results[0].content
    assert "off" in await controller.set_mode("off")
    assert "ctx_search" not in session.tools.names()
    assert controller.store is None
    await controller.aclose()


async def test_context_mode_slash_command(tmp_path: Path) -> None:
    from sake.app.build import build_app_runtime
    from sake.app.commands.router import SlashCommandRouter
    from sake.session import FileTapeStore

    app = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    router = SlashCommandRouter(app)
    assert "off" in (await router.run("/context-mode")).message
    assert "on" in (await router.run("/context-mode on")).message
    assert "ctx_search" in app.session.tools.names()
    assert "Context Mode: on" in (await router.run("/context-mode stats")).message
    assert "off" in (await router.run("/context-mode off")).message
    assert "not available" not in (await router.run("/context-mode")).message
    await app.context_mode.aclose()


# --- security, chunker, observation & redaction regressions --------------------


async def test_interceptor_never_resurrects_suppressed_spill_and_bounds_headings(
    tmp_path: Path,
) -> None:
    from sake.agent.runtime.spill import SpillStore

    store = await _make_store(tmp_path)
    try:
        secret_body = "# Secret\n" + ("line\n" * 600) + "SUPPRESSED_TAIL_TOKEN\n"
        _preview, ref = await SpillStore().spill(
            tmp_path, "sup-1", secret_body, session_id="s1", max_bytes=200
        )
        assert ref is not None
        # Earlier reducer replaced content with a short notice, keeping spill_ref.
        suppressed = _result(
            "[removed by policy]", metadata={"spill_ref": ref.model_dump()}
        )
        interceptor = ContextInterceptor(
            store, workspace=tmp_path, get_session_id=lambda: "s1"
        )
        assert (
            await interceptor.handle(AfterToolCall("sup-1", "bash", suppressed)) is None
        )
        assert (await store.search(["SUPPRESSED_TAIL_TOKEN"], session_id="s1"))[
            "SUPPRESSED_TAIL_TOKEN"
        ] == []

        # Oversized heading with an API key must be redacted and summary <= 1200 B.
        huge_heading = (
            "# Key sk-proj-ABCDEFGHIJKLMNOPQRSTUVWXYZ123456 "
            + ("H" * 6000)
            + "\nbody\n"
        )
        outcome = await interceptor.handle(
            AfterToolCall("h1", "bash", _result(huge_heading))
        )
        assert outcome is not None
        summary = outcome.result.content
        assert "sk-proj-" not in summary
        assert len(summary.encode("utf-8")) <= 1200
    finally:
        await store.aclose()


async def test_ctx_index_full_over_20kb_and_no_edit_observation_leak(
    tmp_path: Path,
) -> None:
    from sake.agent.runtime import RuntimeConfig, RuntimeSession
    from sake.capability.tools import LocalOperations, create_core_registry

    big_file = tmp_path / "large.txt"
    big_file.write_text(("A" * 25_000) + "\nTAIL_MARKER_25K\n", encoding="utf-8")
    ops = LocalOperations(tmp_path)
    store = await _make_store(tmp_path)
    try:
        reg = create_core_registry(tmp_path, operations=ops)
        for td in make_context_tools(
            store, workspace=tmp_path, get_session_id=lambda: "s1", operations=ops
        ):
            reg.register(td)
        cfg = RuntimeConfig(workspace=tmp_path, enable_fs_observation_guard=True)
        session = RuntimeSession(cfg, reg)
        idx = await session.executor.execute(
            [_call("c1", "ctx_index", {"path": "large.txt"})]
        )
        assert idx.results[0].status == "ok"
        hits = (await store.search(["TAIL_MARKER_25K"], session_id="s1"))[
            "TAIL_MARKER_25K"
        ]
        assert hits
        # Indexing must not satisfy FileObservationGuard for edit.
        edit_res = await session.executor.execute(
            [
                _call(
                    "c2",
                    "edit",
                    {
                        "path": "large.txt",
                        "old": "TAIL_MARKER_25K",
                        "new": "CHANGED",
                    },
                )
            ]
        )
        assert edit_res.results[0].status == "denied"
    finally:
        await store.aclose()


async def test_untrusted_blocks_ctx_index_and_project_search_and_purge_approval(
    tmp_path: Path,
) -> None:
    from sake.agent.tools.registry import ToolRegistry
    from sake.app.policy import approval_policy

    store = await _make_store(tmp_path)
    try:
        await store.index_text("other-session", "secret", "bash", "CROSS_SESSION_DATA")
        tools = {
            td.name: td
            for td in make_context_tools(
                store,
                workspace=tmp_path,
                get_session_id=lambda: "my-session",
                get_trusted=lambda: False,
            )
        }
        reg = ToolRegistry(list(tools.values()))
        pol = approval_policy(set(), trusted=False)
        session = RuntimeSession(RuntimeConfig(workspace=tmp_path), reg, policy=pol)
        r_idx = await session.executor.execute(
            [_call("i1", "ctx_index", {"text": "blocked"})]
        )
        assert r_idx.results[0].status == "denied"
        r_proj = await session.executor.execute(
            [
                _call(
                    "s1",
                    "ctx_search",
                    {"queries": ["CROSS_SESSION_DATA"], "scope": "project"},
                )
            ]
        )
        assert r_proj.results[0].status == "denied"
        # Trusted workspace still demands explicit one-time approval for project purge.
        trusted_pol = approval_policy(set(), trusted=True)
        from sake.agent.runtime import ToolPolicyRequest
        from sake.agent.tools.types import ToolPermission, ToolSideEffect
        from sake.capability.context_mode.tools import CtxPurgeInput

        decision = await trusted_pol(
            ToolPolicyRequest(
                tool_call_id="p1",
                tool_name="ctx_purge",
                permission=ToolPermission.WRITE_WORKSPACE,
                side_effect=ToolSideEffect.WRITE,
                arguments=CtxPurgeInput(scope="project"),
                workspace=tmp_path,
            )
        )
        assert decision.allowed is True
        assert decision.metadata.get("approval_required") is True
        assert decision.metadata.get("allow_always") is False
    finally:
        await store.aclose()


def test_chunker_keeps_fitting_fenced_block_intact_across_boundary() -> None:
    prose = ("a" * 4089) + "\n"
    fence = "```python\ndef f():\n    return 1\n```\n"
    chunks = chunk_text(prose + fence, max_bytes=4096)
    assert len(chunks) == 2
    assert chunks[1].content.startswith("```python\n")
    assert chunks[1].content.rstrip().endswith("```")


async def test_controller_failed_init_does_not_leak_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typing import Any

    from sake.agent.tools.registry import ToolRegistry
    from sake.capability.context_mode import controller as cm_mod

    async def boom(self: Any) -> None:
        raise RuntimeError("sqlite init boom")

    monkeypatch.setattr(cm_mod.ContextStore, "init", boom)
    session = RuntimeSession(RuntimeConfig(workspace=tmp_path), ToolRegistry())
    controller = ContextModeController(desired_mode="on")
    controller.bind(lambda: session, tmp_path, get_session_id=lambda: "s1")
    with pytest.raises(RuntimeError, match="sqlite init boom"):
        await controller.set_mode("on")
    assert controller.store is None
    assert controller.mode == "off"
    assert controller.prompt_section() == ""


async def test_store_failed_insert_rolls_back_on_same_thread(
    tmp_path: Path,
) -> None:
    store = await _make_store(tmp_path)
    try:
        # Force a constraint failure mid-transaction via a trigger, then drop it.
        def add_fail_trigger() -> None:
            conn = store._require()
            conn.execute(
                "CREATE TRIGGER fail_chunk BEFORE INSERT ON chunks "
                "WHEN NEW.content LIKE '%BOOM_FAIL%' "
                "BEGIN SELECT RAISE(ABORT, 'injected'); END;"
            )
            conn.commit()

        await store._run(add_fail_trigger)
        with pytest.raises(Exception, match="injected"):
            await store.index_text("s1", "bad", "bash", "BOOM_FAIL")
        # Next write must commit cleanly without committing the failed source row.
        ok = await store.index_text("s1", "good", "bash", "CLEAN_OK_DATA")
        assert ok.public_id.startswith("s")
        stats = await store.stats("s1")
        assert stats.session_sources == 1
    finally:
        await store.aclose()


async def test_round2_partial_redaction_never_reopens_spill_and_untrusted_blocks_auto(
    tmp_path: Path,
) -> None:
    from sake.agent.runtime.spill import SpillStore
    from sake.app.build import build_app_runtime
    from sake.session import FileTapeStore

    # Pi #6: even a single-token redaction in spill preview must prevent reopening disk.
    store = await _make_store(tmp_path)
    try:
        full = (
            "SECRET_TOKEN_999\n"
            + ("filler\n" * 400)
            + "MIDDLE_ONLY_TOKEN\n"
            + ("filler\n" * 400)
            + "TAIL_END\n"
        )
        preview, ref = await SpillStore().spill(
            tmp_path, "part-1", full, session_id="s1", max_bytes=200
        )
        assert ref is not None
        assert "MIDDLE_ONLY_TOKEN" not in preview
        redacted_preview = preview.replace("SECRET_TOKEN_999", "[REDACTED]")
        assert "[output truncated to " in redacted_preview
        res = _result(redacted_preview, metadata={"spill_ref": ref.model_dump()})
        interceptor = ContextInterceptor(
            store, workspace=tmp_path, get_session_id=lambda: "s1", trigger_bytes=50
        )
        outcome = await interceptor.handle(AfterToolCall("part-1", "bash", res))
        if outcome is not None:
            assert "SECRET_TOKEN_999" not in outcome.result.content
        hits = await store.search(
            ["SECRET_TOKEN_999", "MIDDLE_ONLY_TOKEN"], session_id="s1"
        )
        assert hits["SECRET_TOKEN_999"] == []
        assert hits["MIDDLE_ONLY_TOKEN"] == []
    finally:
        await store.aclose()

    # Pi #2: build_app_runtime(trusted=False) disables automatic indexing too.
    ws2 = tmp_path / "ws2"
    ws2.mkdir()
    app = build_app_runtime(ws2, store=FileTapeStore(ws2 / "sessions"), trusted=False)
    await app.context_mode.set_mode("on")
    assert app.context_mode.store is not None
    big_res = _result("# Big\n" + ("x" * 6000))
    ev = await app.session.bus.emit(AfterToolCall("auto-1", "bash", big_res))
    assert isinstance(ev, AfterToolCall)
    assert "[context-mode indexed" not in ev.result.content
    assert (await app.context_mode.store.stats(app.record.meta.id)).project_sources == 0
    await app.context_mode.aclose()


async def test_round2_reload_rebinds_ctx_index_operations(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from sake.agent.tools.types import ToolOutput
    from sake.app.build import build_app_runtime
    from sake.session import FileTapeStore

    class _CustomOps:
        async def read(self, _inp: object) -> ToolOutput:
            return ToolOutput(content="VIRTUAL_RELOADED_CONTENT_777")

    app = build_app_runtime(
        tmp_path, store=FileTapeStore(tmp_path / "sessions"), trusted=True
    )
    await app.context_mode.set_mode("on")
    app.extension_manager = SimpleNamespace(  # type: ignore[assignment]
        operations=_CustomOps(),
        reload=lambda: None,
        tools=[],
        event_handlers=[],
        commands={},
    )
    app.reload_extensions()
    idx = await app.session.executor.execute(
        [_call("r1", "ctx_index", {"path": "virtual.txt"})]
    )
    assert idx.results[0].status == "ok"
    assert app.context_mode.store is not None
    hits = (
        await app.context_mode.store.search(
            ["VIRTUAL_RELOADED_CONTENT_777"], session_id=app.record.meta.id
        )
    )["VIRTUAL_RELOADED_CONTENT_777"]
    assert hits
    await app.context_mode.aclose()


async def test_round3_spill_unique_artifacts_and_reload_clearing_operations(
    tmp_path: Path,
) -> None:
    from types import SimpleNamespace

    from sake.agent.runtime.spill import SpillStore
    from sake.agent.tools.types import ToolOutput
    from sake.app.build import build_app_runtime
    from sake.session import FileTapeStore

    # Pi #6: concurrent sessions with identical call_id get distinct spill files
    # and full_sha256 integrity checks prevent cross-session spill contamination.
    spill = SpillStore()
    out_a = "# A\n" + ("alpha\n" * 800) + "MARKER_SESSION_A\n"
    out_b = "# B\n" + ("beta\n" * 800) + "MARKER_SESSION_B\n"
    prev_a, ref_a = await spill.spill(tmp_path, "dup-1", out_a, max_bytes=150)
    _prev_b, ref_b = await spill.spill(tmp_path, "dup-1", out_b, max_bytes=150)
    assert ref_a is not None and ref_b is not None
    assert ref_a.artifact_path != ref_b.artifact_path
    store = await _make_store(tmp_path)
    try:
        interceptor = ContextInterceptor(
            store, workspace=tmp_path, get_session_id=lambda: "sess-a"
        )
        res_a = _result(prev_a, metadata={"spill_ref": ref_a.model_dump()})
        ev = await interceptor.handle(AfterToolCall("dup-1", "bash", res_a))
        assert ev is not None
        assert (await store.search(["MARKER_SESSION_A"], session_id="sess-a"))[
            "MARKER_SESSION_A"
        ]
        assert (await store.search(["MARKER_SESSION_B"], session_id="sess-a"))[
            "MARKER_SESSION_B"
        ] == []
    finally:
        await store.aclose()

    # Pi #11: removing custom operations on reload reverts ctx_index to local files.
    ws = tmp_path / "ws_clear"
    ws.mkdir()
    (ws / "target.txt").write_text("LOCAL_FILE_REAL_999\n", encoding="utf-8")

    class _VirtualOps:
        async def read(self, _inp: object) -> ToolOutput:
            return ToolOutput(content="STALE_VIRTUAL_OPS_111")

    app = build_app_runtime(ws, store=FileTapeStore(ws / "sessions"), trusted=True)
    app.extension_manager = SimpleNamespace(  # type: ignore[assignment]
        operations=_VirtualOps(),
        reload=lambda: None,
        tools=[],
        event_handlers=[],
        commands={},
    )
    await app.context_mode.set_mode("on")
    # Simulate reload where extension removes its operations override (None).
    app.extension_manager = SimpleNamespace(  # type: ignore[assignment]
        operations=None,
        reload=lambda: None,
        tools=[],
        event_handlers=[],
        commands={},
    )
    app.reload_extensions()
    idx = await app.session.executor.execute(
        [_call("c-local", "ctx_index", {"path": "target.txt"})]
    )
    assert idx.results[0].status == "ok"
    assert app.context_mode.store is not None
    hits = await app.context_mode.store.search(
        ["LOCAL_FILE_REAL_999", "STALE_VIRTUAL_OPS_111"],
        session_id=app.record.meta.id,
    )
    assert hits["LOCAL_FILE_REAL_999"]
    assert hits["STALE_VIRTUAL_OPS_111"] == []
    await app.context_mode.aclose()


async def test_store_atomic_returned_failure_leaves_no_source(tmp_path: Path) -> None:
    store = await _make_store(tmp_path)
    try:

        def _boom(_public_id: str) -> int:
            raise ValueError("summary failed")

        with pytest.raises(ValueError, match="summary failed"):
            await store.index_text(
                "s1",
                "a",
                "bash",
                "# Big\n" + ("payload\n" * 100),
                is_auto=True,
                returned_bytes_fn=_boom,
            )
        stats = await store.stats("s1")
        assert stats.session_sources == 0
        assert stats.auto_raw_bytes == 0
        assert stats.returned_bytes == 0
    finally:
        await store.aclose()


async def test_controller_interceptor_requires_owned_ctx_search(
    tmp_path: Path,
) -> None:
    from sake.capability.tools.registry import create_core_registry

    registry = create_core_registry(tmp_path, operations=LocalOperations(tmp_path))
    session = RuntimeSession(RuntimeConfig(workspace=tmp_path), registry)
    controller = ContextModeController(
        desired_mode="off",
        get_session_id=lambda: "sess-y",
        allowed_tools=frozenset({"ctx_index", "ctx_stats", "ctx_purge"}),
    )
    controller.bind(lambda: session, tmp_path, get_session_id=lambda: "sess-y")
    assert "on" in await controller.set_mode("on")
    assert "ctx_search" not in session.tools.names()
    assert controller._interceptor is not None
    assert controller._interceptor.enabled is False
    await controller.aclose()


async def test_rebind_after_reload_disables_interceptor_on_name_collision(
    tmp_path: Path,
) -> None:
    from sake.capability.tools.registry import create_core_registry

    registry = create_core_registry(tmp_path, operations=LocalOperations(tmp_path))
    session = RuntimeSession(RuntimeConfig(workspace=tmp_path), registry)
    controller = ContextModeController(
        desired_mode="off", get_session_id=lambda: "sess-z"
    )
    controller.bind(lambda: session, tmp_path, get_session_id=lambda: "sess-z")
    assert "on" in await controller.set_mode("on")
    assert controller._interceptor is not None
    assert controller._interceptor.enabled is True

    session.tools.remove("ctx_search")
    controller.rebind_after_reload()
    assert controller._interceptor.enabled is True

    owned = session.tools.get("ctx_search")
    session.tools.remove("ctx_search")
    session.tools.register(owned.model_copy(update={"description": "foreign"}))
    controller.rebind_after_reload()
    assert controller._interceptor.enabled is False
    await controller.aclose()


# --- dual-channel run_code + lineage (Wave 9 Stage 3) -------------------------


def _envelope(
    value: object, stdout: str, texts: list | None = None
) -> tuple[str, dict]:
    from sake.capability.tools.ptc_envelope import CHANNELS_KEY, build_envelope

    result: dict = {"value": value, "stdout": stdout}
    if texts:
        result["texts"] = texts
    text, channels = build_envelope(result, [])
    return text, {CHANNELS_KEY: channels}


def _run_code_result(content: str, metadata: dict) -> ToolResult:
    return ToolResult(
        tool_call_id="rc-1",
        tool_name="run_code",
        status="ok",
        content=content,
        metadata=metadata,
    )


async def test_dual_channel_conclusion_inline_stdout_indexed_by_line(
    tmp_path: Path,
) -> None:
    import hashlib

    store = await _make_store(tmp_path)
    try:
        conclusion = {"answer": "CONCLUSION_TOKEN_42", "blob": "x" * 6000}
        stdout = "".join(
            f"stdoutline{i} password=hunter2secretvalue\n" for i in range(300)
        )
        assert len(stdout.encode()) > 4096
        text, metadata = _envelope(conclusion, stdout)
        result = _run_code_result(text, metadata)
        interceptor = ContextInterceptor(
            store, workspace=tmp_path, get_session_id=lambda: "sess-dual"
        )
        outcome = await interceptor.handle(AfterToolCall("rc-1", "run_code", result))
        assert outcome is not None
        envelope = json.loads(outcome.result.content)
        assert envelope["return"] == conclusion
        assert "CONCLUSION_TOKEN_42" in outcome.result.content
        pointer = envelope["stdout"]
        assert "ctx_search" in pointer
        assert 'source="s1"' in pointer
        assert "hunter2secretvalue" not in outcome.result.content
        assert len(outcome.result.content.encode()) < len(text.encode())
        context_mode = outcome.result.metadata["context_mode"]
        assert context_mode["source_id"] == "s1"
        assert context_mode["session_id"] == "sess-dual"
        assert context_mode["channel"] == "stdout"
        assert (
            context_mode["summary_sha256"]
            == hashlib.sha256(outcome.result.content.encode()).hexdigest()
        )
        hits = await store.search(
            ["stdoutline250", "hunter2secretvalue"], session_id="sess-dual"
        )
        assert hits["stdoutline250"]
        assert hits["hunter2secretvalue"] == []
    finally:
        await store.aclose()


async def test_dual_channel_small_stdout_protects_large_conclusion(
    tmp_path: Path,
) -> None:
    store = await _make_store(tmp_path)
    try:
        conclusion = {"blob": "y" * 6000}
        text, metadata = _envelope(conclusion, "tiny output\n")
        assert DEFAULT_TRIGGER_BYTES < len(text.encode()) <= 16 * 1024
        interceptor = ContextInterceptor(
            store, workspace=tmp_path, get_session_id=lambda: "sess-dual"
        )
        outcome = await interceptor.handle(
            AfterToolCall("rc-1", "run_code", _run_code_result(text, metadata))
        )
        assert outcome is None
        assert (await store.stats("sess-dual")).project_sources == 0
    finally:
        await store.aclose()


async def test_dual_channel_redacted_envelope_never_resurrects_stdout(
    tmp_path: Path,
) -> None:
    store = await _make_store(tmp_path)
    try:
        stdout = "".join("SUPPRESSED_STDOUT_TOKEN line\n" for _ in range(300))
        text, metadata = _envelope({"ok": True}, stdout)
        mutated = text.replace("SUPPRESSED_STDOUT_TOKEN", "[REDACTED]")
        assert mutated != text
        interceptor = ContextInterceptor(
            store, workspace=tmp_path, get_session_id=lambda: "sess-dual"
        )
        outcome = await interceptor.handle(
            AfterToolCall("rc-1", "run_code", _run_code_result(mutated, metadata))
        )
        if outcome is not None:
            assert "SUPPRESSED_STDOUT_TOKEN" not in outcome.result.content
        hits = (
            await store.search(["SUPPRESSED_STDOUT_TOKEN"], session_id="sess-dual")
        )["SUPPRESSED_STDOUT_TOKEN"]
        assert hits == []
    finally:
        await store.aclose()


async def test_dual_channel_spilled_envelope_falls_back_when_conclusion_unseen(
    tmp_path: Path,
) -> None:
    # The spill preview truncates the conclusion, so no earlier reducer saw
    # it whole: the disk text must not be inlined. Bounded summary instead,
    # with the full text still searchable in the store.
    from sake.agent.runtime.spill import SpillStore

    store = await _make_store(tmp_path)
    try:
        conclusion = {"blob": "z" * 2000}
        stdout = "".join(f"spillline{i}\n" for i in range(400)) + "SPILL_STDOUT_TAIL\n"
        text, metadata = _envelope(conclusion, stdout)
        preview, ref = await SpillStore().spill(
            tmp_path, "rc-9", text, session_id="sess-dual", max_bytes=300
        )
        assert ref is not None
        assert preview != text and len(preview.encode()) < len(text.encode())
        meta = dict(metadata)
        meta["spill_ref"] = ref.model_dump()
        result = _run_code_result(preview, meta)
        result = result.model_copy(update={"tool_call_id": "rc-9"})
        interceptor = ContextInterceptor(
            store, workspace=tmp_path, get_session_id=lambda: "sess-dual"
        )
        outcome = await interceptor.handle(AfterToolCall("rc-9", "run_code", result))
        assert outcome is not None
        context_mode = outcome.result.metadata.get("context_mode") or {}
        assert context_mode.get("channel") == "output"
        assert "ctx_search" in outcome.result.content
        assert "z" * 2000 not in outcome.result.content
        hits = (await store.search(["SPILL_STDOUT_TAIL"], session_id="sess-dual"))[
            "SPILL_STDOUT_TAIL"
        ]
        assert hits
    finally:
        await store.aclose()


async def test_dual_channel_index_failure_keeps_original_result(
    tmp_path: Path,
) -> None:
    class _BrokenStore:
        async def index_text(self, *_args: object, **_kwargs: object) -> None:
            raise RuntimeError("db on fire")

    conclusion = {"blob": "x" * 6000}
    stdout = "".join(f"line{i}\n" for i in range(300))
    text, metadata = _envelope(conclusion, stdout)
    interceptor = ContextInterceptor(
        _BrokenStore(),  # type: ignore[arg-type]
        workspace=tmp_path,
        get_session_id=lambda: "sess-dual",
    )
    outcome = await interceptor.handle(
        AfterToolCall("rc-1", "run_code", _run_code_result(text, metadata))
    )
    assert outcome is None


async def test_dual_channel_session_switch_aborts_indexing(tmp_path: Path) -> None:
    store = await _make_store(tmp_path)
    try:
        calls = {"n": 0}

        def _session_id() -> str:
            calls["n"] += 1
            return "sess-old" if calls["n"] == 1 else "sess-new"

        stdout = "".join(f"line{i}\n" for i in range(300))
        text, metadata = _envelope({"blob": "x" * 100}, stdout)
        interceptor = ContextInterceptor(
            store, workspace=tmp_path, get_session_id=_session_id
        )
        outcome = await interceptor.handle(
            AfterToolCall("rc-1", "run_code", _run_code_result(text, metadata))
        )
        assert outcome is None
        stats = await store.stats("sess-new")
        assert stats.project_sources == 0
    finally:
        await store.aclose()


async def test_ctx_index_session_switch_aborts_indexing(tmp_path: Path) -> None:
    from sake.agent.tools.types import ToolExecutionError, ToolOutput

    store = await _make_store(tmp_path)
    try:
        state = {"session": "sess-old"}

        class _FlipOps:
            async def read(self, _inp: object) -> ToolOutput:
                state["session"] = "sess-new"
                return ToolOutput(content="FLIPPED_SESSION_CONTENT")

        tools = {
            td.name: td
            for td in make_context_tools(
                store,
                workspace=tmp_path,
                get_session_id=lambda: state["session"],
                operations=_FlipOps(),  # type: ignore[arg-type]
            )
        }
        with pytest.raises(ToolExecutionError, match="session changed"):
            await tools["ctx_index"].handler(CtxIndexInput(path="virtual.txt"))
        assert (await store.stats("sess-new")).project_sources == 0
        assert (await store.stats("sess-old")).project_sources == 0
    finally:
        await store.aclose()


def _tape_with_source(source_id: str, origin: str) -> object:
    from sake.agent.runtime.tape import InMemoryTape

    tape = InMemoryTape()
    tape.append_user("start")
    tape.append_tool_result(
        ToolResult(
            tool_call_id="t-source",
            tool_name="run_code",
            status="ok",
            content="[context-mode stdout indexed as s1]",
            metadata={
                "context_mode": {
                    "source_id": source_id,
                    "session_id": origin,
                    "channel": "stdout",
                }
            },
        )
    )
    return tape


async def test_lineage_fork_parent_source_diagnosed_not_misread(tmp_path: Path) -> None:
    store = await _make_store(tmp_path)
    try:
        indexed = await store.index_text(
            "parent-sess", "run_code stdout", "run_code", "PARENT_TOKEN_LINE\n"
        )
        assert indexed.public_id == "s1"
        tape = _tape_with_source("s1", "parent-sess")
        tools = {
            td.name: td
            for td in make_context_tools(
                store,
                workspace=tmp_path,
                get_session_id=lambda: "child-sess",
                get_tape=lambda: tape,
            )
        }
        found = await tools["ctx_search"].handler(
            CtxSearchInput(queries=["PARENT_TOKEN_LINE"], source="s1", scope="session")
        )
        assert "(no hits)" in found.content
        assert "parent session" in found.content
        assert "parent-sess" in found.content
        assert 'scope="project"' in found.content
        project = await tools["ctx_search"].handler(
            CtxSearchInput(queries=["PARENT_TOKEN_LINE"], source="s1", scope="project")
        )
        assert "PARENT_TOKEN_LINE" in project.content
    finally:
        await store.aclose()


async def test_lineage_purged_and_unknown_sources_diagnosed(tmp_path: Path) -> None:
    store = await _make_store(tmp_path)
    try:
        await store.index_text(
            "sess-cur", "run_code stdout", "run_code", "PURGE_TOKEN_LINE\n"
        )
        tape = _tape_with_source("s1", "sess-cur")
        tools = {
            td.name: td
            for td in make_context_tools(
                store,
                workspace=tmp_path,
                get_session_id=lambda: "sess-cur",
                get_tape=lambda: tape,
            )
        }
        await tools["ctx_purge"].handler(CtxPurgeInput(scope="source", source="s1"))
        purged = await tools["ctx_search"].handler(
            CtxSearchInput(queries=["PURGE_TOKEN_LINE"], source="s1")
        )
        assert "purged" in purged.content
        unknown = await tools["ctx_search"].handler(
            CtxSearchInput(queries=["whatever"], source="s999")
        )
        assert "cannot be confirmed" in unknown.content
        assert "purged" not in unknown.content
    finally:
        await store.aclose()


async def test_lineage_undo_hit_carries_off_lineage_marker(tmp_path: Path) -> None:
    store = await _make_store(tmp_path)
    try:
        await store.index_text(
            "sess-cur", "run_code stdout", "run_code", "UNDO_TOKEN_LINE\n"
        )
        tape = _tape_with_source("s1", "sess-cur")
        assert tape is not None
        first_id = tape.entries[0].id  # type: ignore[attr-defined]
        tape.rewind(first_id)  # type: ignore[attr-defined]
        tools = {
            td.name: td
            for td in make_context_tools(
                store,
                workspace=tmp_path,
                get_session_id=lambda: "sess-cur",
                get_tape=lambda: tape,
            )
        }
        found = await tools["ctx_search"].handler(
            CtxSearchInput(queries=["UNDO_TOKEN_LINE"], source="s1")
        )
        assert "UNDO_TOKEN_LINE" in found.content
        assert "[off-lineage: superseded by /undo]" in found.content
    finally:
        await store.aclose()


async def test_controller_wired_ctx_search_diagnoses_parent_source(
    tmp_path: Path,
) -> None:
    from sake.capability.tools.registry import create_core_registry

    registry = create_core_registry(tmp_path, operations=LocalOperations(tmp_path))
    session = RuntimeSession(RuntimeConfig(workspace=tmp_path), registry)
    controller = ContextModeController(
        desired_mode="off", get_session_id=lambda: "child-1"
    )
    controller.bind(lambda: session, tmp_path, get_session_id=lambda: "child-1")
    assert "on" in await controller.set_mode("on")
    session.tape.append_user("start")
    session.tape.append_tool_result(
        ToolResult(
            tool_call_id="t-parent",
            tool_name="run_code",
            status="ok",
            content="[pointer]",
            metadata={
                "context_mode": {
                    "source_id": "s77",
                    "session_id": "parent-9",
                    "channel": "stdout",
                }
            },
        )
    )
    batch = await session.executor.execute(
        [_call("ls1", "ctx_search", {"queries": ["anything"], "source": "s77"})]
    )
    assert batch.results[0].status == "ok"
    assert "parent session" in batch.results[0].content
    assert "parent-9" in batch.results[0].content
    await controller.aclose()


async def test_dual_channel_oversized_conclusion_falls_back_to_bounded_summary(
    tmp_path: Path,
) -> None:
    store = await _make_store(tmp_path)
    try:
        conclusion = {"blob": ("x" * 20_000) + "CONCLUSION_TAIL_TOKEN"}
        stdout = "".join(f"line{i}\n" for i in range(300))
        text, metadata = _envelope(conclusion, stdout)
        assert metadata["codemode_channels"]["conclusion_bytes"] > 16 * 1024
        interceptor = ContextInterceptor(
            store, workspace=tmp_path, get_session_id=lambda: "sess-dual"
        )
        outcome = await interceptor.handle(
            AfterToolCall("rc-1", "run_code", _run_code_result(text, metadata))
        )
        assert outcome is not None
        assert outcome.result.metadata["context_mode"]["channel"] == "output"
        assert len(outcome.result.content.encode()) <= 1200
        assert "CONCLUSION_TAIL_TOKEN" not in outcome.result.content
    finally:
        await store.aclose()


async def test_lineage_manual_ctx_index_source_current_session_no_false_diagnosis(
    tmp_path: Path,
) -> None:
    tape = _tape_with_source("s-other", "sess-cur")
    store = await _make_store(tmp_path)
    try:
        tools = {
            td.name: td
            for td in make_context_tools(
                store,
                workspace=tmp_path,
                get_session_id=lambda: "sess-cur",
                get_tape=lambda: tape,
            )
        }
        indexed = await tools["ctx_index"].handler(
            CtxIndexInput(text="MANUAL_TOKEN_LINE\n")
        )
        assert "Indexed s" in indexed.content
        source_id = indexed.metadata["public_id"]
        found = await tools["ctx_search"].handler(
            CtxSearchInput(queries=["NOMATCHZZZ"], source=source_id)
        )
        assert "(no hits)" in found.content
        assert "cannot be confirmed" not in found.content
        assert "purged" not in found.content
        assert "parent session" not in found.content
    finally:
        await store.aclose()

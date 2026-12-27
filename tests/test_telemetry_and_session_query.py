"""Tests for structured TelemetryObserver, SessionIndex, and SessionQuery."""

from __future__ import annotations

import ast
import gc
import json
import time
import weakref
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from sake.agent.runtime.engine import RuntimeSession
from sake.agent.runtime.events import RuntimeEvent
from sake.agent.runtime.tape import InMemoryTape, TapeEntryKind
from sake.agent.runtime.telemetry import (
    REDACTED,
    attach_telemetry,
    estimate_call_cost,
    redact_secrets,
)
from sake.agent.runtime.tool_events import ToolEvent
from sake.agent.runtime.types import RuntimeConfig
from sake.agent.tools import (
    ToolDefinition,
    ToolOutput,
    ToolPermission,
    ToolResult,
    ToolSideEffect,
)
from sake.capability.runtime_factory import CodingRuntimeSpec, build_coding_runtime
from sake.provider.types import (
    ChatCompletionMessageToolCall,
    Choice,
    CompletionResponse,
    CompletionUsage,
    FinishReason,
    Function,
    Message,
    PromptTokensDetails,
    Role,
    StreamEvent,
)
from sake.provider.types.provider_config import ProviderConfig
from sake.session import FileTapeStore
from sake.session.query import SessionQuery


class _Args(BaseModel):
    value: str = ""


class _ScriptedProvider:
    def __init__(self, responses: list[CompletionResponse | Exception]) -> None:
        self._responses = list(responses)
        self.config = ProviderConfig()

    async def create_chat_completion(
        self, messages: list[Any], *, model: str | None = None, **kwargs: Any
    ) -> CompletionResponse:
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    async def stream_chat_completion(
        self, messages: list[Any], *, model: str | None = None, **kwargs: Any
    ):
        resp = await self.create_chat_completion(messages, model=model, **kwargs)
        yield StreamEvent(type="done", response=resp)

    def request_options(self, **_kwargs: Any) -> dict[str, Any]:
        return {}


def _resp(
    content: str = "done",
    *,
    tool_calls: list[ChatCompletionMessageToolCall] | None = None,
    prompt_tokens: int = 120,
    cached_tokens: int = 20,
    cache_write_tokens: int = 15,
    completion_tokens: int = 30,
    cost: float | None = 0.0025,
) -> CompletionResponse:
    finish = FinishReason.TOOL_CALLS if tool_calls else FinishReason.STOP
    return CompletionResponse(
        choices=[
            Choice(
                finish_reason=finish,
                message=Message(
                    role=Role.ASSISTANT,
                    content=content,
                    tool_calls=tool_calls,
                ),
            )
        ],
        usage=CompletionUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            prompt_tokens_details=PromptTokensDetails(
                cached_tokens=cached_tokens,
                cache_write_tokens=cache_write_tokens,
            ),
            cost=cost,
        ),
    )


def _call(cid: str, name: str, value: str) -> ChatCompletionMessageToolCall:
    return ChatCompletionMessageToolCall(
        id=cid,
        type="function",
        function=Function(name=name, arguments=json.dumps({"value": value})),
    )


def test_redact_secrets_and_cost_estimation() -> None:
    sample = {
        "api_key": "raw-secret-key",
        "nested": [
            "Authorization: Bearer tok12345678",
            "x-api-key: key98765",
            "sk-abcdef1234567890",
            "url=https://x?api_key=abc&token=xyz123",
        ],
    }
    redacted = redact_secrets(sample)
    serialized = json.dumps(redacted)
    for leaked in ("raw-secret-key", "tok12345678", "key98765", "sk-abcdef", "xyz123"):
        assert leaked not in serialized
    assert REDACTED in serialized

    assert estimate_call_cost("gpt-4o", 1000, 200, 100, explicit_cost=0.42) == 0.42
    assert estimate_call_cost("unknown-model-xyz", 100, 0, 50) == 0.0
    assert estimate_call_cost("gpt-4o", 1000, 200, 100) >= 0.0


@pytest.mark.asyncio
async def test_telemetry_emits_all_five_trace_events_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    store = FileTapeStore(tmp_path / "sessions")

    async def echo_handler(args: _Args) -> ToolOutput:
        return ToolOutput(content=f"echo:{args.value} api_key=secret-tool-val")

    echo_tool = ToolDefinition(
        name="echo_tool",
        description="Echo value",
        input_model=_Args,
        handler=echo_handler,
        side_effect=ToolSideEffect.NONE,
        permission=ToolPermission.READ_WORKSPACE,
    )
    provider = _ScriptedProvider(
        [
            _resp("", tool_calls=[_call("c1", "echo_tool", "hello")]),
            _resp("all set"),
        ]
    )
    app = build_coding_runtime(
        CodingRuntimeSpec(
            workspace=tmp_path,
            store=store,
            provider=provider,
            model="gpt-4o",
            extra_tools=[echo_tool],
        )
    )
    assert attach_telemetry(app.session) is attach_telemetry(app.session)

    result = await app.submit_user("run echo")
    assert result.status.value == "completed"

    app.session.tape.mark_pruned(app.session.tape.entries[1].id + 1)
    app.session.tape.append_event("compaction.prefix_fallback", {"reason": "test"})
    app.session.tape.append_event("context.overflow", {"attempt": 1})
    app.session.tape.append_compaction(
        keep_from_id=app.session.tape.entries[-1].id,
        summary="summary text",
    )

    events = [e for e in app.session.tape.entries if e.kind == TapeEntryKind.EVENT]
    by_type: dict[str, list[dict[str, Any]]] = {}
    for entry in events:
        etype = str(entry.payload.get("type"))
        by_type.setdefault(etype, []).append(entry.payload.get("data", {}))

    assert len(by_type["trace.llm_call"]) == 2
    assert by_type["trace.llm_call"][0]["prompt_tokens"] == 120
    assert by_type["trace.llm_call"][0]["cached_tokens"] == 20
    assert by_type["trace.llm_call"][0]["cache_write_tokens"] == 15
    assert by_type["trace.llm_call"][0]["cost_usd"] == 0.0025

    assert len(by_type["trace.tool_call"]) == 1
    tc = by_type["trace.tool_call"][0]
    assert tc["tool_name"] == "echo_tool"
    assert tc["status"] == "ok"
    assert tc["is_error"] is False
    assert tc["args_hash"]

    assert len(by_type["trace.prune"]) == 1
    assert len(by_type["trace.compaction"]) == 1
    assert by_type["trace.compaction"][0]["prefix_reused"] is False
    assert by_type["trace.compaction"][0]["overflow_triggered"] is True

    assert len(by_type["trace.turn_outcome"]) == 1
    assert by_type["trace.turn_outcome"][0]["outcome"] == "completed"
    assert by_type["trace.turn_outcome"][0]["steps"] == 2
    assert by_type["trace.turn_outcome"][0]["cached_tokens"] == 40
    assert by_type["trace.turn_outcome"][0]["cache_write_tokens"] == 30


@pytest.mark.asyncio
async def test_telemetry_failure_branches_and_detach(tmp_path: Path) -> None:
    session = RuntimeSession.create(tmp_path)
    obs = attach_telemetry(
        session, model_getter=lambda: "gpt-4o", provider_getter=lambda: "p"
    )

    await session.bus.emit(RuntimeEvent(type="loop.start", data={}))
    await session.bus.emit(RuntimeEvent(type="loop.turn.start", data={"turn": 1}))
    await session.bus.emit(RuntimeEvent(type="runtime.context.build", data={}))
    await session.bus.emit(
        RuntimeEvent(
            type="loop.provider_retry",
            data={"attempt": 1, "error_type": "RateLimitError"},
        )
    )
    await session.bus.emit(
        RuntimeEvent(
            type="loop.error",
            data={"status": "provider_error", "error_type": "RateLimitError"},
        )
    )
    await session.bus.emit(
        ToolEvent(
            phase="finish",
            tool_call_id="t1",
            tool_name="bash",
            result=ToolResult(
                tool_call_id="t1",
                tool_name="bash",
                status="denied",
                content='{"reason": "sandbox_denied"}',
                metadata={"sandbox_denied": True, "duration_ms": 12},
            ),
        )
    )
    await session.bus.emit(
        ToolEvent(
            phase="finish",
            tool_call_id="t2",
            tool_name="write",
            result=ToolResult(
                tool_call_id="t2",
                tool_name="write",
                status="denied",
                content="user denied tool call",
                metadata={"approval_blocked": True},
            ),
        )
    )
    await session.bus.emit(
        ToolEvent(
            phase="finish",
            tool_call_id="t3",
            tool_name="read",
            result=ToolResult(
                tool_call_id="t3",
                tool_name="read",
                status="error",
                content='{"error": "cancelled"}',
            ),
        )
    )
    await session.bus.emit(RuntimeEvent(type="loop.gate.tripped", data={"turn": 1}))
    await session.bus.emit(
        RuntimeEvent(type="goal.verdict", data={"ok": False, "capped": True})
    )
    await session.bus.emit(
        RuntimeEvent(
            type="loop.finish",
            data={"status": "tool_error", "stop_reason": "verification_failed"},
        )
    )

    obs.detach()
    trace_events = [
        e.payload
        for e in session.tape.entries
        if e.kind == TapeEntryKind.EVENT
        and str(e.payload.get("type", "")).startswith("trace.")
    ]
    llm_errs = [e["data"] for e in trace_events if e["type"] == "trace.llm_call"]
    assert len(llm_errs) == 2
    assert llm_errs[0]["retries_exhausted"] is False
    assert llm_errs[1]["retries_exhausted"] is True

    tools = {
        e["data"]["call_id"]: e["data"]
        for e in trace_events
        if e["type"] == "trace.tool_call"
    }
    assert tools["t1"]["sandbox_denied"] is True
    assert tools["t1"]["error_code"] == "sandbox_denied"
    assert tools["t2"]["approval_blocked"] is True
    assert tools["t3"]["status"] == "interrupted"

    outcome = next(e["data"] for e in trace_events if e["type"] == "trace.turn_outcome")
    assert outcome["loop_gate"] is True
    assert outcome["goal_round_limit"] is True
    assert outcome["judge_rejected"] is True
    assert outcome["verification_failed"] is True


@pytest.mark.asyncio
async def test_telemetry_reattach_same_tape_detaches_old_and_frees_sessions(
    tmp_path: Path,
) -> None:
    tape = InMemoryTape()
    refs: list[weakref.ReferenceType[RuntimeSession]] = []
    for _ in range(3):
        session = RuntimeSession(RuntimeConfig(workspace=tmp_path), tape=tape)
        observer = attach_telemetry(session)
        refs.append(weakref.ref(session))
        del session, observer
    gc.collect()

    assert [ref() is None for ref in refs] == [True, True, False]

    tape.mark_pruned(1)
    traces = [
        entry
        for entry in tape.entries
        if entry.kind == TapeEntryKind.EVENT
        and entry.payload.get("type") == "trace.prune"
    ]
    assert len(traces) == 1


@pytest.mark.asyncio
async def test_telemetry_dropping_last_session_and_tape_frees_it(
    tmp_path: Path,
) -> None:
    session = RuntimeSession(RuntimeConfig(workspace=tmp_path))
    ref = weakref.ref(session)
    tape = session.tape
    attach_telemetry(session)
    del session
    del tape
    gc.collect()
    gc.collect()
    assert ref() is None


@pytest.mark.asyncio
async def test_rebuild_50_sessions_under_2s_and_incremental_sync(
    tmp_path: Path,
) -> None:
    store = FileTapeStore(tmp_path / "sessions")
    for idx in range(50):
        rec = store.create(
            cwd=tmp_path,
            profile="openai",
            model="gpt-4o",
            title=f"Session {idx}",
            session_id=f"20261208-120000-{idx:04d}",
        )
        tape = rec.tape
        tape.append_user(f"task alpha_{idx} api_key=leak{idx}")
        tape.append_event(
            "trace.llm_call",
            {
                "step": 1,
                "model": "gpt-4o",
                "provider": "openai",
                "prompt_tokens": 100,
                "cached_tokens": 10,
                "cache_write_tokens": 5,
                "completion_tokens": 25,
                "cost_usd": 0.001,
                "latency_ms": 50.0,
                "finish_reason": "stop",
                "is_error": False,
                "error_code": None,
                "retry_attempt": 0,
                "retries_exhausted": False,
            },
        )
        tape.append_event(
            "trace.tool_call",
            {
                "step": 1,
                "call_id": f"call-{idx}",
                "tool_name": "read" if idx % 2 == 0 else "bash",
                "status": "error" if idx % 5 == 0 else "ok",
                "is_error": idx % 5 == 0,
                "error_code": "exit_1" if idx % 5 == 0 else None,
                "latency_ms": 15.0,
                "spilled": False,
                "sandbox_denied": False,
                "approval_blocked": False,
                "loop_gate": False,
                "args_hash": "deadbeef",
            },
        )
        tape.append_event(
            "trace.turn_outcome",
            {
                "outcome": "completed",
                "stop_reason": "assistant_completed",
                "steps": 1,
                "prompt_tokens": 100,
                "completion_tokens": 25,
                "total_cost_usd": 0.001,
                "latency_ms": 65.0,
                "loop_gate": False,
                "goal_round_limit": False,
                "judge_rejected": False,
                "verification_failed": False,
            },
        )

    query = SessionQuery(store.sessions_dir)
    await query.rebuild()
    before_stats = await query.stats()
    assert before_stats.session_count == 50
    assert before_stats.llm_calls == 50
    assert before_stats.tool_calls == 50
    assert before_stats.tool_errors == 10
    assert before_stats.cached_tokens == 500
    assert before_stats.cache_write_tokens == 250

    db_file = store.sessions_dir / "index.sqlite"
    assert db_file.exists()
    db_file.unlink()

    t0 = time.perf_counter()
    rebuilt = await query.rebuild()
    elapsed = time.perf_counter() - t0
    assert rebuilt == 50
    assert elapsed < 2.0, f"50-session rebuild took {elapsed:.3f}s (>= 2.0s)"

    after_stats = await query.stats()
    assert after_stats.model_dump(mode="json") == before_stats.model_dump(mode="json")

    hits = await query.search("alpha_17")
    assert hits.total == 1
    assert hits.hits[0].session_id == "20261208-120000-0017"
    assert "leak17" not in hits.hits[0].snippet

    # Incremental sync skips unchanged, detects additions and deletions.
    assert await query.sync() == 0
    extra = store.create(cwd=tmp_path, title="Extra", session_id="20261208-120000-9999")
    extra.tape.append_user("unique_sync_token")
    assert await query.sync() == 1
    assert (await query.search("unique_sync_token")).total == 1
    extra.path.unlink()
    assert await query.sync() == 1
    assert (await query.search("unique_sync_token")).total == 0
    assert (await query.search("bad:query-with/symbols?")).total == 0


def test_session_index_adds_cache_write_column_to_legacy_db(tmp_path: Path) -> None:
    """An older index.sqlite gets the new column; historical rows read as 0."""
    import sqlite3

    from sake.session.index import SessionIndex

    db = tmp_path / "index.sqlite"
    conn = sqlite3.connect(str(db))
    conn.execute(
        "CREATE TABLE session_llm_calls ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL, "
        "entry_id INTEGER NOT NULL, created_at TEXT NOT NULL, "
        "step INTEGER NOT NULL, model TEXT, provider TEXT, "
        "prompt_tokens INTEGER NOT NULL, cached_tokens INTEGER NOT NULL, "
        "completion_tokens INTEGER NOT NULL, cost_usd REAL NOT NULL, "
        "latency_ms REAL NOT NULL, finish_reason TEXT, is_error INTEGER NOT NULL, "
        "error_code TEXT, retry_attempt INTEGER NOT NULL, "
        "retries_exhausted INTEGER NOT NULL)"
    )
    conn.execute(
        "INSERT INTO session_llm_calls VALUES"
        " (NULL,'old',1,'2026-01-01T00:00:00+00:00',1,'m','p',100,10,5,0.5,1.0,"
        " 'stop',0,NULL,0,0)"
    )
    conn.commit()
    conn.close()

    index = SessionIndex(tmp_path / "sessions", db_path=db)
    conn2 = index._connect()
    try:
        cols = {
            r["name"] for r in conn2.execute("PRAGMA table_info(session_llm_calls)")
        }
        assert "cache_write_tokens" in cols
        # ALTER appends the column last, unlike the new CREATE order; the
        # named-column INSERT must still land every value in its own column.
        from sake.session.index import _EVENT_SPEC, _build_row

        sql, spec = _EVENT_SPEC["trace.llm_call"]
        row = _build_row(
            "s1",
            7,
            "2026-01-01T00:00:00+00:00",
            {
                "step": 1,
                "model": "m",
                "prompt_tokens": 1000,
                "cached_tokens": 400,
                "cache_write_tokens": 50,
                "completion_tokens": 25,
                "cost_usd": 1.5,
            },
            spec,
        )
        conn2.execute(sql, row)
        conn2.commit()
        got = conn2.execute(
            "SELECT prompt_tokens, cached_tokens, cache_write_tokens,"
            " completion_tokens, cost_usd FROM session_llm_calls"
            " WHERE session_id='s1'"
        ).fetchone()
        historical = conn2.execute(
            "SELECT cache_write_tokens, completion_tokens FROM session_llm_calls"
            " WHERE session_id='old'"
        ).fetchone()
    finally:
        conn2.close()
    assert tuple(got) == (1000, 400, 50, 25, 1.5)
    assert tuple(historical) == (0, 5)


@pytest.mark.asyncio
async def test_trace_event_penetrates_prune_and_compaction_and_trace_session(
    tmp_path: Path,
) -> None:
    store = FileTapeStore(tmp_path / "sessions")
    root = store.create(cwd=tmp_path, title="Root", session_id="sess-root")
    child = store.create(
        cwd=tmp_path,
        title="Worker",
        session_id="sess-child",
        owner_session_id="sess-root",
        swarm_id="swarm-1",
    )
    grand = store.create(
        cwd=tmp_path,
        title="Sub",
        session_id="sess-grand",
        owner_session_id="sess-child",
        swarm_id="swarm-1",
    )
    assert child and grand

    tape = root.tape
    u1 = tape.append_user("inspect auth module")
    tr1 = tape.append_tool_result(
        ToolResult(
            tool_call_id="tc1",
            tool_name="read",
            status="ok",
            content="ORIGINAL_SECRET_TOOL_OUTPUT_BEFORE_PRUNE",
        )
    )
    tape.mark_pruned(tr1.id + 1)
    prune_entry = tape.entries[-1]
    u2 = tape.append_user("continue with config")
    comp1 = tape.append_compaction(keep_from_id=u2.id, summary="First summary")
    u3 = tape.append_user("final verify")
    comp2 = tape.append_compaction(
        keep_from_id=u3.id,
        summary="Second summary",
        source_entry_ids=[comp1.id, u2.id],
    )

    query = SessionQuery(store.sessions_dir)

    raw_node = await query.trace_event("sess-root", tr1.id)
    assert raw_node.replaced_by == prune_entry.id
    assert prune_entry.id in raw_node.derived_entry_ids
    assert "ORIGINAL_SECRET_TOOL_OUTPUT_BEFORE_PRUNE" in raw_node.summary

    comp1_node = await query.trace_event("sess-root", comp1.id)
    assert comp1_node.replaced_by == comp2.id

    comp2_node = await query.trace_event("sess-root", comp2.id)
    assert comp2_node.surface_op == "replace"
    assert comp1.id in comp2_node.source_entry_ids
    assert u1.id in comp2_node.source_entry_ids
    assert tr1.id in comp2_node.source_entry_ids
    assert u2.id in comp2_node.source_entry_ids
    assert "ORIGINAL_SECRET_TOOL_OUTPUT_BEFORE_PRUNE" in comp2_node.summary

    # Verify JSON-pure DTO serialization (no Rich/ANSI/Textual)
    payload = comp2_node.model_dump(mode="json")
    assert "\x1b[" not in json.dumps(payload)

    lineage = await query.trace_session("sess-grand")
    assert [n.session_id for n in lineage] == ["sess-root", "sess-child", "sess-grand"]
    assert lineage[0].children == ["sess-child"]
    assert lineage[1].children == ["sess-grand"]

    with pytest.raises(FileNotFoundError):
        await query.trace_event("missing-session", 1)
    with pytest.raises(KeyError):
        await query.trace_event("sess-root", 99999)


def test_session_query_and_index_have_no_ui_coupling() -> None:
    for rel in ("src/sake/session/index.py", "src/sake/session/query.py"):
        tree = ast.parse(Path(rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                mods = [node.module]
            else:
                continue
            for mod in mods:
                assert not mod.startswith(
                    ("rich", "textual", "sake.app", "sake.server")
                )

"""Tests for immutable tape, surface projection, pairing, KV reuse, and flush."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

import sake.session.store as session_store
from sake.agent.harness.compaction_flow import find_compact_cut_point
from sake.agent.loop import LoopConfig, LoopStatus
from sake.agent.runtime.compaction.llm import LLMCompactor
from sake.agent.runtime.engine import RuntimeSession
from sake.agent.runtime.surface import (
    PRUNE_PLACEHOLDER,
    find_balanced_cut_index,
    hydrate_prune_state,
    is_tool_pairing_balanced,
    project_provider_entries,
    project_provider_messages,
    resolve_compaction_source_ids,
)
from sake.agent.runtime.tape import InMemoryTape, TapeEntry, TapeEntryKind
from sake.agent.tools import (
    ToolDefinition,
    ToolOutput,
    ToolPermission,
    ToolRegistry,
    ToolResult,
    ToolSideEffect,
)
from sake.app.build import build_app_runtime
from sake.provider.exceptions import ContextLengthError
from sake.provider.types import (
    ChatCompletionMessageToolCall,
    Choice,
    CompletionResponse,
    FinishReason,
    Function,
    Message,
    MessageInput,
    Role,
    StreamEvent,
)
from sake.provider.types.provider_config import ProviderConfig
from sake.session import FileTapeStore


def _tool_call(
    call_id: str, name: str, arguments: str
) -> ChatCompletionMessageToolCall:
    return ChatCompletionMessageToolCall(
        id=call_id,
        type="function",
        function=Function(name=name, arguments=arguments),
    )


def _assistant_response(
    content: str = "",
    *,
    tool_calls: list[ChatCompletionMessageToolCall] | None = None,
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
        ]
    )


def _tool_result(call_id: str, name: str, content: str) -> ToolResult:
    return ToolResult(
        tool_call_id=call_id,
        tool_name=name,
        status="ok",
        content=content,
    )


class _FakeProvider:
    def __init__(self, responses: list[CompletionResponse | Exception]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []
        self.config = ProviderConfig()

    async def create_chat_completion(
        self,
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> CompletionResponse:
        self.calls.append(
            {"messages": list(messages), "model": model, "kwargs": kwargs}
        )
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    async def stream_chat_completion(
        self,
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamEvent]:
        self.calls.append(
            {"messages": list(messages), "model": model, "kwargs": kwargs}
        )
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        yield StreamEvent(type="done", response=item)

    def request_options(self, **_kwargs: Any) -> dict[str, Any]:
        return {}


def test_mark_pruned_persists_prune_entry_and_survives_reload(tmp_path: Path) -> None:
    store = FileTapeStore(tmp_path)
    record = store.create(cwd=tmp_path, session_id="prune-reload")
    record.tape.append_user("start")
    skill_entry = record.tape.append_tool_result(
        _tool_result("tc-skill", "skill", "skill body")
    )
    bash_entry = record.tape.append_tool_result(
        _tool_result("tc-bash", "bash", "long bash output")
    )
    record.tape.append_user("later")
    kept_bash = record.tape.append_tool_result(
        _tool_result("tc-new", "bash", "fresh output")
    )

    record.tape.mark_pruned(kept_bash.id, protect=["skill"])
    prune_entries = [
        entry for entry in record.tape.entries if entry.kind == TapeEntryKind.PRUNE
    ]
    assert len(prune_entries) == 1
    assert prune_entries[0].payload["surface_op"] == "replace"
    assert prune_entries[0].payload["before_id"] == kept_bash.id
    assert prune_entries[0].payload["protected_tools"] == ["skill"]
    assert prune_entries[0].payload["source_entry_ids"] == [bash_entry.id]

    record.tape.mark_pruned(bash_entry.id, protect=["skill"])
    assert len([e for e in record.tape.entries if e.kind == TapeEntryKind.PRUNE]) == 1

    reloaded = store.load(record.meta.id)
    assert reloaded.tape.pruned_before_id == kept_bash.id
    by_id = {entry.id: entry for entry in reloaded.tape.provider_entries()}
    assert by_id[skill_entry.id].payload["content"] == "skill body"
    assert by_id[bash_entry.id].payload["content"] == PRUNE_PLACEHOLDER
    assert by_id[kept_bash.id].payload["content"] == "fresh output"

    forked = reloaded.tape.fork()
    assert forked.pruned_before_id == kept_bash.id
    assert (
        next(e for e in forked.provider_entries() if e.id == bash_entry.id).payload[
            "content"
        ]
        == PRUNE_PLACEHOLDER
    )


def test_file_tape_update_meta_is_append_only_and_reflected_in_load_and_list(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = FileTapeStore(tmp_path)
    record = store.create(
        cwd=tmp_path,
        session_id="meta-append",
        profile="default",
        model="model-1",
        title="Initial",
    )
    record.tape.append_user("hello")
    prefix_before = record.path.read_text(encoding="utf-8")

    def forbid_rewrite() -> None:
        raise AssertionError("rewrite() should not be called by update_meta")

    monkeypatch.setattr(record.tape, "rewrite", forbid_rewrite)
    meta_entry = record.tape.update_meta(
        title="Renamed",
        profile="alt",
        model="model-2",
    )

    assert meta_entry.kind == TapeEntryKind.META_UPDATE
    assert meta_entry.payload["surface_op"] == "meta"
    assert record.meta.title == "Renamed"
    assert record.meta.profile == "alt"
    assert record.meta.model == "model-2"
    assert record.path.read_text(encoding="utf-8").startswith(prefix_before)

    listed = store.list()
    assert listed[0].title == "Renamed"
    assert listed[0].profile == "alt"
    assert listed[0].model == "model-2"

    loaded = store.load("meta-append")
    assert loaded.meta.title == "Renamed"
    assert loaded.meta.profile == "alt"
    assert loaded.meta.model == "model-2"
    assert [m.content for m in loaded.tape.provider_messages()] == ["hello"]


def test_provider_switch_uses_meta_update_without_rewrite(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    store = FileTapeStore(tmp_path / "sessions")
    provider_a = _FakeProvider([])
    provider_b = _FakeProvider([])
    runtime = build_app_runtime(tmp_path, store=store, provider=provider_a)
    runtime.session.tape.append_user("hi")
    before = runtime.record.path.read_text(encoding="utf-8")

    monkeypatch.setattr(
        runtime.record.tape,
        "rewrite",
        lambda: (_ for _ in ()).throw(AssertionError("rewrite called")),
    )
    runtime.switch_provider(provider_b, profile="other", model="switched-model")

    assert runtime.record.path.read_text(encoding="utf-8").startswith(before)
    loaded = store.load(runtime.record.meta.id)
    assert loaded.meta.profile == "other"
    assert loaded.meta.model == "switched-model"


def test_legacy_jsonl_without_surface_fields_loads_and_projects_cleanly(
    tmp_path: Path,
) -> None:
    store = FileTapeStore(tmp_path)
    path = tmp_path / "legacy-compaction.jsonl"
    lines = [
        json.dumps(
            {
                "kind": "SESSION_META",
                "meta": {
                    "id": "legacy-compaction",
                    "title": "Legacy",
                    "cwd": str(tmp_path),
                },
            }
        ),
        json.dumps(
            {
                "kind": "TAPE_ENTRY",
                "entry": {
                    "id": 1,
                    "kind": "user",
                    "payload": {"content": "old 1"},
                },
            }
        ),
        json.dumps(
            {
                "kind": "TAPE_ENTRY",
                "entry": {
                    "id": 2,
                    "kind": "user",
                    "payload": {"content": "kept 2"},
                },
            }
        ),
        json.dumps(
            {
                "kind": "TAPE_ENTRY",
                "entry": {
                    "id": 3,
                    "kind": "compaction",
                    "payload": {
                        "content": "legacy summary",
                        "keep_from_id": 2,
                        "compacted": 1,
                    },
                },
            }
        ),
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    loaded = store.load("legacy-compaction")
    assert [msg.content for msg in loaded.tape.provider_messages()] == [
        "legacy summary",
        "kept 2",
    ]
    compaction = loaded.tape.entries[-1]
    assert resolve_compaction_source_ids(compaction, loaded.tape.entries) == [1]


def test_surface_pure_functions_and_pairing_invariants() -> None:
    prune_entries = [
        TapeEntry(
            id=1,
            kind=TapeEntryKind.PRUNE,
            payload={"before_id": True, "protected_tools": ["read"]},
        ),
        TapeEntry(
            id=2,
            kind=TapeEntryKind.PRUNE,
            payload={"before_id": 10, "protected_tools": ["memory"]},
        ),
    ]
    before_id, protected = hydrate_prune_state(prune_entries)
    assert before_id == 10
    assert protected == frozenset({"read", "memory"})

    call = _tool_call("c1", "bash", '{"command": "ls"}')
    entries = [
        TapeEntry(id=1, kind=TapeEntryKind.USER, payload={"content": "u1"}),
        TapeEntry(
            id=2,
            kind=TapeEntryKind.ASSISTANT,
            parent_id=1,
            payload={
                "message": Message(
                    role=Role.ASSISTANT, content="", tool_calls=[call]
                ).model_dump(mode="json", exclude_none=True)
            },
        ),
        TapeEntry(
            id=3,
            kind=TapeEntryKind.TOOL_RESULT,
            parent_id=2,
            payload={"tool_call_id": "c1", "tool_name": "bash", "content": "ok"},
        ),
        TapeEntry(
            id=4, kind=TapeEntryKind.USER, parent_id=3, payload={"content": "u2"}
        ),
        TapeEntry(
            id=5,
            kind=TapeEntryKind.COMPACTION,
            parent_id=4,
            payload={
                "surface_op": "replace",
                "content": "summary",
                "keep_from_id": 3,
                "compacted": 2,
                "source_entry_ids": [1, 2],
            },
        ),
    ]
    projected = project_provider_entries(entries, 5)
    assert [entry.kind for entry in projected] == [
        TapeEntryKind.COMPACTION,
        TapeEntryKind.USER,
    ]
    messages = project_provider_messages(entries, 5)
    assert [m.content for m in messages] == ["summary", "u2"]


def test_tool_pairing_balance_and_balanced_cut_index() -> None:
    call_1 = _tool_call("c1", "read", '{"path": "a.py"}')
    call_2 = _tool_call("c2", "read", '{"path": "b.py"}')
    tape = InMemoryTape()
    u1 = tape.append_user("turn 1")
    a1 = tape.append_assistant_response(
        _assistant_response(tool_calls=[call_1, call_2])
    )
    t1 = tape.append_tool_result(_tool_result("c1", "read", "A"))
    t2 = tape.append_tool_result(_tool_result("c2", "read", "B"))
    u2 = tape.append_user("turn 2")

    raw = tape.entries
    assert is_tool_pairing_balanced(raw) is True
    assert is_tool_pairing_balanced([u1, a1, t1]) is False
    assert is_tool_pairing_balanced([t1, u2]) is False
    assert is_tool_pairing_balanced([u1, a1, u2, t1, t2]) is False

    idx_t1 = raw.index(t1)
    idx_t2 = raw.index(t2)
    idx_a1 = raw.index(a1)
    idx_u2 = raw.index(u2)
    assert find_balanced_cut_index(raw, idx_t1) == idx_a1
    assert find_balanced_cut_index(raw, idx_t2) == idx_a1
    assert find_balanced_cut_index(raw, idx_u2) == idx_u2

    single_call = _tool_call("c_single", "read", '{"path": "a.py"}')
    single_assistant = TapeEntry(
        id=10,
        kind=TapeEntryKind.ASSISTANT,
        payload={
            "message": Message(
                role=Role.ASSISTANT, content="", tool_calls=[single_call]
            ).model_dump(mode="json", exclude_none=True)
        },
    )
    single_result = TapeEntry(
        id=11,
        kind=TapeEntryKind.TOOL_RESULT,
        parent_id=10,
        payload={"tool_call_id": "c_single", "tool_name": "read", "content": "ok"},
    )
    pair_only = [single_assistant, single_result, u2]
    assert find_balanced_cut_index(pair_only, 1) == 2
    assert find_balanced_cut_index([single_assistant, single_result], 1) is None


def test_find_compact_cut_point_keeps_tool_pair_intact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=_FakeProvider([]),
    )
    tape = runtime.session.tape
    tape.append_user("u0")
    call = _tool_call("c1", "read", '{"path": "x"}')
    assistant = tape.append_assistant_response(_assistant_response(tool_calls=[call]))
    steer = tape.append_user("mid-pair steer")
    tape.append_tool_result(_tool_result("c1", "read", "x"))
    tape.append_user("u2")

    assert steer.id > assistant.id
    cut_id = find_compact_cut_point(runtime, keep_recent=2)
    assert cut_id == assistant.id


@pytest.mark.asyncio
async def test_llm_compactor_reuses_prefix_and_falls_back_on_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    provider_ok = _FakeProvider([_assistant_response("PREFIX SUMMARY")])
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=provider_ok,
    )
    runtime.session.config.system_prompt = "BASE SYSTEM PROMPT"
    u0 = runtime.session.tape.append_user("first question")
    u1 = runtime.session.tape.append_user("second question")
    runtime.session.tape.append_user("third question")

    result = await runtime.compact(keep_recent=1)
    assert "Compacted 2 entries" in result
    sent = provider_ok.calls[0]["messages"]
    assert sent[0].role == Role.SYSTEM
    assert "BASE SYSTEM PROMPT" in str(sent[0].content)
    assert sent[1].content == "first question"
    assert sent[2].content == "second question"
    assert sent[-1].role == Role.USER
    assert "compress prior conversation" in str(sent[-1].content)

    compaction = next(
        e for e in runtime.session.tape.entries if e.kind == TapeEntryKind.COMPACTION
    )
    assert compaction.payload["surface_op"] == "replace"
    assert compaction.payload["source_entry_ids"] == [u0.id, u1.id]

    provider_fallback = _FakeProvider(
        [
            ContextLengthError("prefix too long", status_code=413),
            _assistant_response("FALLBACK SUMMARY"),
        ]
    )
    runtime.provider = provider_fallback
    runtime.session.tape.append_user("fourth question")
    runtime.session.tape.append_user("fifth question")

    result2 = await runtime.compact(keep_recent=1, force=True)
    assert "Compacted" in result2
    assert len(provider_fallback.calls) == 2
    assert "compress prior conversation" in str(
        provider_fallback.calls[1]["messages"][0].content
    )
    events = [
        e.payload["type"]
        for e in runtime.session.tape.entries
        if e.kind == TapeEntryKind.EVENT
    ]
    assert "compaction.prefix_fallback" in events

    standalone = LLMCompactor(_FakeProvider([_assistant_response("S")]), "m", "sys")
    out = await standalone.summarize([u0], previous_summary=None)
    assert out == "S"


class _PathInput(BaseModel):
    value: str


@pytest.mark.asyncio
async def test_flush_checkpoints_run_before_llm_side_effects_and_turn_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fsync_calls: list[int] = []
    monkeypatch.setattr(session_store.os, "fsync", lambda fd: fsync_calls.append(fd))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))

    async def write_handler(args: _PathInput) -> ToolOutput:
        return ToolOutput(content=args.value)

    async def read_handler(args: _PathInput) -> ToolOutput:
        return ToolOutput(content=args.value)

    registry = ToolRegistry(
        [
            ToolDefinition(
                name="write_probe",
                description="Write probe",
                input_model=_PathInput,
                handler=write_handler,
                side_effect=ToolSideEffect.WRITE,
                permission=ToolPermission.WRITE_WORKSPACE,
            ),
            ToolDefinition(
                name="read_probe",
                description="Read probe",
                input_model=_PathInput,
                handler=read_handler,
                side_effect=ToolSideEffect.READ,
                permission=ToolPermission.READ_WORKSPACE,
            ),
        ]
    )
    store = FileTapeStore(tmp_path / "sessions")
    provider = _FakeProvider(
        [
            _assistant_response(
                tool_calls=[_tool_call("c1", "write_probe", '{"value": "w"}')]
            ),
            _assistant_response("all done"),
        ]
    )
    runtime = build_app_runtime(tmp_path, store=store, provider=provider)
    runtime.loop_config = LoopConfig(stream=False)
    runtime.session = RuntimeSession(
        runtime.session.config,
        registry,
        tape=runtime.record.tape,
    )

    flush_events: list[str] = []
    original_flush = runtime.record.tape.flush

    async def spy_flush() -> None:
        flush_events.append("flush")
        await original_flush()

    monkeypatch.setattr(runtime.record.tape, "flush", spy_flush)

    result = await runtime.submit_user("run write probe")
    assert result.status == LoopStatus.COMPLETED
    assert len(flush_events) >= 4
    assert len(fsync_calls) == len(flush_events)

    read_only_before = len(flush_events)
    await runtime.session.execute_tool_calls(
        [_tool_call("c2", "read_probe", '{"value": "r"}')]
    )
    assert len(flush_events) == read_only_before

    mem = InMemoryTape()
    await mem.flush()
    assert asyncio.iscoroutinefunction(mem.flush)

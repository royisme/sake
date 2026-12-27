"""Tests for explicit /handoff phase anchors and ContextBuilder re-anchoring."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from sake.agent.harness import AgentSession
from sake.agent.harness.compaction_flow import _few_users_behind_compaction
from sake.agent.runtime.context import ContextBuilder
from sake.agent.runtime.context_projection import (
    RuntimeContextProjection,
    RuntimeContextState,
)
from sake.agent.runtime.engine import RuntimeSession
from sake.agent.runtime.tape import InMemoryTape, TapeEntryKind
from sake.agent.runtime.types import RuntimeConfig
from sake.agent.tools import ToolRegistry
from sake.app.commands import COMMANDS, SlashCommandRouter
from sake.provider.types import (
    Choice,
    CompletionResponse,
    Message,
    ProviderConfig,
    Role,
)
from sake.session.store import FileTapeStore


class _SummaryProvider:
    def __init__(self, reply: str = "Summarized phase state.") -> None:
        self.reply = reply
        self.calls: list[list[Any]] = []
        self.config = ProviderConfig()

    async def create_chat_completion(
        self, messages: list[Any], model: str | None = None, **_kwargs: Any
    ) -> CompletionResponse:
        self.calls.append(list(messages))
        return CompletionResponse(
            id="cmp-1",
            model=model or "fake-model",
            choices=[
                Choice(
                    index=0,
                    message=Message(role=Role.ASSISTANT, content=self.reply),
                    finish_reason="stop",
                )
            ],
        )

    stream_chat_completion = create_chat_completion

    def request_options(self, **_kwargs: Any) -> dict[str, Any]:
        return {}


def _build_session(
    tmp_path: Path, provider: Any = None
) -> tuple[FileTapeStore, AgentSession, SlashCommandRouter]:
    store = FileTapeStore(tmp_path / "sessions")
    record = store.create(cwd=str(tmp_path))
    session = RuntimeSession(RuntimeConfig(workspace=tmp_path), tape=record.tape)
    runtime = AgentSession(
        session=session,
        workspace=tmp_path,
        store=store,
        record=record,
        provider=provider,
        model="fake-model",
    )
    return store, runtime, SlashCommandRouter(runtime)


@pytest.mark.asyncio
async def test_handoff_manual_summary_projects_rewinds_and_persists(
    tmp_path: Path,
) -> None:
    store, runtime, router = _build_session(tmp_path)
    tape = runtime.session.tape
    u1 = tape.append_user("Investigate the cache bug")
    tape.append(
        TapeEntryKind.ASSISTANT,
        {"message": {"role": "assistant", "content": "Found root cause in cache.py"}},
    )
    prior_leaf = tape.active_leaf_id
    assert prior_leaf is not None

    res = await router.run("/handoff impl Root cause confirmed; edit cache.py next.")
    assert "Handoff 'impl' recorded" in res.message

    visible = tape.provider_entries()
    assert len(visible) == 1
    anchor = visible[0]
    assert anchor.kind == TapeEntryKind.COMPACTION
    assert anchor.payload["origin"] == "handoff"
    assert anchor.payload["label"] == "impl"
    assert "Root cause confirmed; edit cache.py next." in anchor.payload["content"]
    assert any(e.id == u1.id for e in tape.entries)
    assert any(
        e.kind == TapeEntryKind.EVENT
        and e.payload.get("type") == "compaction"
        and e.payload.get("data", {}).get("origin") == "handoff"
        for e in tape.entries
    )

    listed = await router.run("/handoff list")
    assert "impl" in listed.message
    assert f"before: #{prior_leaf}" in listed.message
    assert "Root cause confirmed" in listed.message

    # Rewind before handoff restores prior visible history losslessly.
    tape.rewind(prior_leaf)
    restored = tape.provider_entries()
    assert [e.id for e in restored[:1]] == [u1.id]

    # Rewind to the named label restores the handoff boundary.
    target = tape.resolve_label("impl")
    assert target == anchor.id
    tape.rewind(target)
    assert [e.id for e in tape.provider_entries()] == [anchor.id]

    # Reloading from disk preserves projection and handoff listing.
    reloaded = store.load(runtime.record.meta.id)
    reloaded_visible = reloaded.tape.provider_entries()
    assert len(reloaded_visible) == 1
    assert reloaded_visible[0].id == anchor.id
    assert reloaded_visible[0].payload["origin"] == "handoff"


@pytest.mark.asyncio
async def test_handoff_without_summary_reuses_compaction_and_handles_empty(
    tmp_path: Path,
) -> None:
    provider = _SummaryProvider("Phase 1 findings distilled.")
    _store, runtime, router = _build_session(tmp_path, provider=provider)

    empty = await router.run("/handoff phase1")
    assert "Nothing to handoff yet" in empty.message

    tape = runtime.session.tape
    tape.append_user("Explore architecture")
    tape.append(
        TapeEntryKind.ASSISTANT,
        {"message": {"role": "assistant", "content": "Architecture notes."}},
    )

    res = await router.run("/handoff phase2")
    assert "Handoff 'phase2' recorded" in res.message
    assert len(provider.calls) == 1
    visible = tape.provider_entries()
    assert len(visible) == 1
    assert visible[0].payload["origin"] == "handoff"
    assert visible[0].payload["label"] == "phase2"
    assert "Phase 1 findings distilled." in visible[0].payload["content"]
    assert "Explore architecture" not in visible[0].payload["content"]
    assert tape.resolve_label("phase2") == visible[0].id


def test_few_users_behind_compaction_ignores_handoff_origin() -> None:
    tape = InMemoryTape()
    tape.append_user("early")
    next_id = max(e.id for e in tape.entries) + 1
    tape.append_compaction(
        keep_from_id=next_id,
        summary="[Handoff: p1]\nsummary",
        bare_summary="summary",
        origin="handoff",
        label="p1",
    )
    assert _few_users_behind_compaction(tape.provider_entries()) is False

    regular = InMemoryTape()
    regular.append_user("early")
    regular.append_compaction(
        keep_from_id=max(e.id for e in regular.entries) + 1,
        summary="[Summary]\nregular",
    )
    assert _few_users_behind_compaction(regular.provider_entries()) is True


@pytest.mark.asyncio
async def test_context_builder_reanchors_reminders_when_single_message_replaced(
    tmp_path: Path,
) -> None:
    tape = InMemoryTape()
    tape.append_user("only one visible user message")
    projection = RuntimeContextProjection()
    state = RuntimeContextState(plan_mode=True)
    builder = ContextBuilder(
        RuntimeConfig(workspace=tmp_path),
        tape,
        ToolRegistry(),
        context_projection=projection,
        runtime_state=state,
    )

    first = await builder.build()
    rev_before = projection.revision
    assert any("plan_mode" in str(m.content) for m in first.messages)

    # Replace the single visible message with a single COMPACTION/handoff entry:
    # visible message count stays 1, so only compaction-id tracking detects it.
    next_id = max(e.id for e in tape.entries) + 1
    tape.append_compaction(
        keep_from_id=next_id,
        summary="[Handoff: next]\nclean slate",
        bare_summary="clean slate",
        origin="handoff",
        label="next",
    )

    second = await builder.build()
    assert projection.revision > rev_before
    assert any("plan_mode" in str(m.content) for m in second.messages)

    # Rewinding back before the handoff changes compaction_id from X to None
    # and must re-anchor again even though visible message count stays 1.
    rev_after_handoff = projection.revision
    tape.rewind(1)
    third = await builder.build()
    assert projection.revision > rev_after_handoff
    assert any("plan_mode" in str(m.content) for m in third.messages)


@pytest.mark.asyncio
async def test_handoff_rejects_busy_session_and_numeric_name(tmp_path: Path) -> None:
    import asyncio

    from sake.host import AgentHost

    store, runtime, _router = _build_session(tmp_path)
    host = AgentHost(
        workspace=tmp_path, store=store, session_factory=lambda _record: runtime
    )
    sid = host.adopt(runtime)
    router = SlashCommandRouter(runtime, host=host, active_session_id=sid)

    numeric = await router.run("/handoff 42 summary")
    assert "numeric" in numeric.message.lower()
    assert runtime.session.tape.entries == []

    gate = asyncio.Event()
    started = asyncio.Event()

    async def hold() -> None:
        started.set()
        await gate.wait()

    task = asyncio.create_task(hold())
    host._tasks[sid] = task
    try:
        await started.wait()
        busy = await router.run("/handoff phase1 mid-turn summary")
        assert "Finish or cancel" in busy.message
        assert runtime.session.tape.entries == []
    finally:
        gate.set()
        await task
        host._tasks.pop(sid, None)
        await host.stop()


def test_handoff_registered_in_commands() -> None:
    entry: Any = COMMANDS["handoff"]
    assert entry.method == "_cmd_handoff"
    assert "list" in entry.subcommands

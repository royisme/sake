"""End-to-end tests for /memory review and /memory dream via SlashCommandRouter."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest

from sake import config
from sake.agent.memory import CandidateStore, FileMemoryStore
from sake.agent.memory.dream import load_pending_dream
from sake.app.build import build_app_runtime
from sake.app.commands import SlashCommandRouter
from sake.provider.client import ProviderClient
from sake.provider.types import (
    Choice,
    CompletionResponse,
    FinishReason,
    Message,
    MessageInput,
    ReasoningLevel,
    Role,
    StreamEvent,
)
from sake.session import FileTapeStore


class _DreamStubProvider(ProviderClient):
    """Deterministic provider answering fast-slot dream consolidation queries."""

    def __init__(self, responses: list[str] | None = None) -> None:
        super().__init__({"provider": "openai", "model": "main-model"})
        self.responses = list(responses or [])
        self.fast_prompts: list[str] = []

    def _reasoning_kwargs(self, reasoning: ReasoningLevel) -> dict[str, Any]:
        return {}

    async def create_chat_completion(
        self, messages: list[MessageInput], model: str | None = None, **kw: Any
    ) -> CompletionResponse:
        if model == "fast-model":
            first = messages[0]
            prompt = (
                first.content
                if isinstance(first, Message)
                else first.get("content", "")
            )
            self.fast_prompts.append(str(prompt))
            text = self.responses.pop(0) if self.responses else '{"operations": []}'
            return CompletionResponse(
                choices=[
                    Choice(
                        message=Message(role=Role.ASSISTANT, content=text),
                        finish_reason=FinishReason.STOP,
                    )
                ]
            )
        raise AssertionError(f"unexpected non-fast model call: {model!r}")

    async def stream_chat_completion(
        self, messages: list[MessageInput], model: str | None = None, **kw: Any
    ) -> AsyncIterator[StreamEvent]:
        if False:
            yield None


def _build_router(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    provider: ProviderClient | None = None,
    roles: dict[str, str] | None = None,
) -> tuple[SlashCommandRouter, Any]:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    workspace = tmp_path / "repo"
    workspace.mkdir(parents=True, exist_ok=True)
    config.record_trust(workspace, trusted=True)
    config.save_prefs(config.Prefs(role_models=roles or {}, prompt_suggestions=False))
    runtime = build_app_runtime(
        workspace,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=provider,
        trusted=True,
    )
    return SlashCommandRouter(runtime), runtime


@pytest.mark.asyncio
async def test_memory_review_list_adopt_conflict_overwrite_and_discard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    router, runtime = _build_router(tmp_path, monkeypatch)
    assert runtime.memory_store is not None
    assert runtime.memory_provider is not None

    # Empty list
    empty = await router.run("/memory review")
    assert empty.message == "No pending memory candidates."

    # Stage candidate and list
    cand_store = CandidateStore(runtime.memory_store.root)
    p1, _ = await cand_store.stage(
        "use-uv-test",
        "how to run tests",
        "Run pytest via uv run pytest.",
        ["testing", "uv"],
        source_session="sess-1",
        source_entry_id=4,
    )
    cid1 = p1.stem

    listed = await router.run("/memory review")
    assert cid1 in listed.message
    assert "use-uv-test" in listed.message
    assert "how to run tests" in listed.message
    assert "testing, uv" in listed.message
    assert "sess-1:4" in listed.message
    assert "/memory review adopt" in listed.message
    assert "/memory review discard" in listed.message

    # Adopt into project lessons/ (source: auto) and make searchable/recallable
    adopted = await router.run(f"/memory review adopt {cid1}")
    assert "Adopted" in adopted.message
    assert "use-uv-test" in adopted.message
    assert not p1.exists()

    lesson_file = runtime.memory_store.lessons_dir / "use-uv-test.md"
    assert lesson_file.exists()
    assert "source: auto\n" in lesson_file.read_text(encoding="utf-8")

    search_out = await router.run("/memory search pytest")
    assert "Run pytest via uv run pytest." in search_out.message
    recalled = await runtime.memory_provider.recall_refs("how to run tests pytest")
    assert [r.slug for r in recalled] == ["use-uv-test"]

    # Same-slug collision keeps candidate and hints --overwrite
    p2, _ = await cand_store.stage(
        "use-uv-test",
        "updated test command",
        "Run pytest via rtk uv run pytest -q.",
        ["testing"],
        source_session="sess-2",
        source_entry_id=7,
    )
    cid2 = p2.stem
    collision = await router.run(f"/memory review adopt {cid2}")
    assert "--overwrite" in collision.message
    assert p2.exists()
    existing = await runtime.memory_store.read_lesson("use-uv-test")
    assert existing is not None
    assert existing.fact == "Run pytest via uv run pytest."

    # --overwrite (both arg orders) succeeds and removes candidate
    overwrote = await router.run(f"/memory review adopt {cid2} --overwrite")
    assert "overwrote" in overwrote.message.lower()
    assert not p2.exists()
    updated = await runtime.memory_store.read_lesson("use-uv-test")
    assert updated is not None
    assert updated.fact == "Run pytest via rtk uv run pytest -q."

    p3, _ = await cand_store.stage(
        "use-uv-test",
        "third test command",
        "Run pytest via rtk uv run pytest --no-cov.",
        ["testing"],
        source_session="sess-3",
        source_entry_id=9,
    )
    cid3 = p3.stem
    overwrote_rev = await router.run(f"/memory review adopt --overwrite {cid3}")
    assert "overwrote" in overwrote_rev.message.lower()
    assert not p3.exists()
    updated3 = await runtime.memory_store.read_lesson("use-uv-test")
    assert updated3 is not None
    assert updated3.fact == "Run pytest via rtk uv run pytest --no-cov."

    # Discard deletes candidate
    p4, _ = await cand_store.stage(
        "temp-note",
        "temporary",
        "Temporary fact to discard.",
        source_session="sess-4",
        source_entry_id=1,
    )
    cid4 = p4.stem
    discarded = await router.run(f"/memory review discard {cid4}")
    assert "Discarded" in discarded.message
    assert not p4.exists()
    missing_discard = await router.run(f"/memory review discard {cid4}")
    assert "not found" in missing_discard.message.lower()

    # Global scope and malformed usages rejected
    for bad in (
        "/memory review --global",
        f"/memory review adopt --global {cid1}",
        "/memory review adopt --overwrite",
        f"/memory review discard --global {cid1}",
    ):
        res = await router.run(bad)
        assert res.message.startswith("Usage: /memory")


@pytest.mark.asyncio
async def test_memory_dream_lifecycle_signature_force_and_optimistic_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dream_op_1 = json.dumps(
        {
            "operations": [
                {
                    "action": "merge",
                    "source_slugs": ["dup-a", "dup-b"],
                    "target_slug": "merged-rule",
                    "objective": "consolidated rule",
                    "tags": ["clean"],
                    "fact": "XYZZYMERGED Always run rtk uv run pytest.",
                    "reason": "merge duplicates",
                },
                {
                    "action": "delete",
                    "target_slug": "stale-one",
                    "reason": "obsolete",
                },
            ]
        }
    )
    dream_op_2 = json.dumps(
        {
            "operations": [
                {
                    "action": "rewrite",
                    "target_slug": "merged-rule",
                    "objective": "updated objective",
                    "tags": ["clean"],
                    "fact": "XYZZYREWRITTEN Always run rtk uv run pytest.",
                    "reason": "polish wording",
                }
            ]
        }
    )
    provider = _DreamStubProvider([dream_op_1, dream_op_2, dream_op_2])

    # First check missing fast slot gracefully
    router_no_fast, rt_no_fast = _build_router(
        tmp_path / "nofast", monkeypatch, provider=provider, roles={}
    )
    assert rt_no_fast.memory_store is not None
    await rt_no_fast.memory_store.promote("alpha", "obj", "fact", ["a"])
    no_fast_res = await router_no_fast.run("/memory dream")
    assert "unavailable" in no_fast_res.message.lower()
    assert provider.fast_prompts == []

    # Full lifecycle with fast slot
    router, runtime = _build_router(
        tmp_path / "full",
        monkeypatch,
        provider=provider,
        roles={"fast": "fast-model"},
    )
    store: FileMemoryStore = runtime.memory_store

    # Empty store -> zero LLM calls
    empty = await router.run("/memory dream")
    assert "No project lessons" in empty.message
    assert provider.fast_prompts == []

    await store.promote("dup-a", "first", "First duplicate fact.", ["dup"])
    await store.promote("dup-b", "second", "Second duplicate fact.", ["dup"])
    await store.promote("stale-one", "old", "XYZZYSTALE", ["old"])

    # Preview writes .dream-pending.json and prints --apply hint
    preview = await router.run("/memory dream")
    assert "merge [dup-a, dup-b] -> merged-rule" in preview.message
    assert "delete stale-one" in preview.message
    assert "/memory dream --apply" in preview.message
    assert len(provider.fast_prompts) == 1
    assert await load_pending_dream(store) is not None

    # Apply executes plan, advances .dream.json, clears pending, reconciles index
    applied = await router.run("/memory dream --apply")
    assert "2 operation(s) applied" in applied.message
    assert "3 lesson(s) deleted" in applied.message
    assert await load_pending_dream(store) is None
    assert (store.root / ".dream.json").exists()
    assert await store.read_lesson("dup-a") is None
    assert await store.read_lesson("dup-b") is None
    assert await store.read_lesson("stale-one") is None
    assert await store.read_lesson("merged-rule") is not None

    search_merged = await router.run("/memory search XYZZYMERGED")
    assert "XYZZYMERGED" in search_merged.message
    search_stale = await router.run("/memory search XYZZYSTALE")
    assert search_stale.message == "No memory matches."

    # Unchanged signature -> zero LLM calls
    skipped = await router.run("/memory dream")
    assert "No changes since last dream" in skipped.message
    assert len(provider.fast_prompts) == 1

    # --force runs fast model again and creates pending plan
    forced = await router.run("/memory dream --force")
    assert "rewrite merged-rule" in forced.message
    assert len(provider.fast_prompts) == 2

    # Mutate a lesson after preview -> --apply must reject via optimistic lock
    await router.run("/memory add side-edit Added after preview")
    rejected = await router.run("/memory dream --apply")
    assert "changed since preview" in rejected.message
    kept = await store.read_lesson("merged-rule")
    assert kept is not None
    assert "XYZZYMERGED" in kept.fact

    # Invalid flag combinations and --global rejected
    for bad in ("/memory dream --apply --force", "/memory dream --global"):
        res = await router.run(bad)
        assert res.message.startswith("Usage: /memory")

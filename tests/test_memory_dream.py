"""Integration tests for content-signature-gated memory dream consolidation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from sake.agent.memory import (
    FileMemoryStore,
    apply_dream,
    format_dream_preview,
    lessons_signature,
    load_pending_dream,
    plan_dream,
)


class _ScriptedAsk:
    """Deterministic async callable returning preconfigured responses."""

    def __init__(self, responses: list[str | None]) -> None:
        self._responses = list(responses)
        self.prompts: list[str] = []

    async def __call__(self, prompt: str) -> str | None:
        self.prompts.append(prompt)
        return self._responses.pop(0) if self._responses else None


@pytest.mark.asyncio
async def test_dream_empty_store_and_signature_skip(tmp_path: Path) -> None:
    store = FileMemoryStore(tmp_path)
    ask = _ScriptedAsk(['{"operations": []}'])

    empty_plan = await plan_dream(store, ask)
    assert empty_plan.skipped is True
    assert empty_plan.signature == ""
    assert ask.prompts == []

    await store.promote("alpha", "alpha obj", "alpha fact", ["a"])
    sig1 = lessons_signature(store)
    assert sig1 != ""

    # Identical semantic content with source='auto' keeps identical signature.
    await store.upsert("alpha", "alpha obj", "alpha fact", ["a"], source="auto")
    assert lessons_signature(store) == sig1

    # No-op plan advances .dream.json and skips subsequent calls without force.
    clean_plan = await plan_dream(store, ask)
    assert clean_plan.skipped is False
    assert clean_plan.operations == []
    assert len(ask.prompts) == 1

    skipped_plan = await plan_dream(store, ask)
    assert skipped_plan.skipped is True
    assert skipped_plan.signature == sig1
    assert len(ask.prompts) == 1

    ask._responses.append('{"operations": []}')
    forced_plan = await plan_dream(store, ask, force=True)
    assert forced_plan.skipped is False
    assert len(ask.prompts) == 2


@pytest.mark.asyncio
async def test_dream_none_response_and_corrupt_state_handling(tmp_path: Path) -> None:
    store = FileMemoryStore(tmp_path)
    await store.promote("alpha", "alpha obj", "alpha fact", ["a"])
    (tmp_path / ".dream.json").write_text("{broken json", encoding="utf-8")
    (tmp_path / ".dream-pending.json").write_text("{broken json", encoding="utf-8")
    assert await load_pending_dream(store) is None

    ask = _ScriptedAsk([None])
    plan = await plan_dream(store, ask)
    assert plan.skipped is True
    assert "unavailable" in plan.note.lower()
    assert len(ask.prompts) == 1
    assert await load_pending_dream(store) is None
    # Corrupt .dream.json was not overwritten with current signature on None.
    assert (tmp_path / ".dream.json").read_text(encoding="utf-8") == "{broken json"


@pytest.mark.asyncio
async def test_dream_validation_drops_hallucinations_and_rejects_bad_content(
    tmp_path: Path,
) -> None:
    store = FileMemoryStore(tmp_path)
    await store.promote("lesson-a", "obj a", "fact a", ["a"])
    await store.promote("lesson-b", "obj b", "fact b", ["b"])

    # Invalid JSON raises ValueError.
    with pytest.raises(ValueError, match="Invalid dream"):
        await plan_dream(store, _ScriptedAsk(["not json"]))
    with pytest.raises(ValueError, match="Invalid dream"):
        await plan_dream(store, _ScriptedAsk(['{"wrong": []}']))

    # Illegal content / traversal / contradictory ops raise ValueError.
    bad_payloads = [
        json.dumps(
            {
                "operations": [
                    {
                        "action": "rewrite",
                        "target_slug": "lesson-a",
                        "objective": "bad\nline",
                        "tags": ["a"],
                        "fact": "ok",
                    }
                ]
            }
        ),
        json.dumps(
            {
                "operations": [
                    {
                        "action": "rewrite",
                        "target_slug": "lesson-a",
                        "objective": "ok",
                        "tags": ["a"],
                        "fact": "   ",
                    }
                ]
            }
        ),
        json.dumps(
            {
                "operations": [
                    {"action": "delete", "target_slug": "../escape", "reason": "bad"}
                ]
            }
        ),
        json.dumps(
            {
                "operations": [
                    {"action": "delete", "target_slug": "lesson-a", "reason": "dup"},
                    {
                        "action": "rewrite",
                        "target_slug": "lesson-a",
                        "objective": "new",
                        "tags": [],
                        "fact": "conflict",
                    },
                ]
            }
        ),
    ]
    for payload in bad_payloads:
        with pytest.raises(ValueError):
            await plan_dream(store, _ScriptedAsk([payload]))

    # Hallucinated slugs are discarded while valid operations survive.
    fenced = (
        "```json\n"
        + json.dumps(
            {
                "operations": [
                    {"action": "delete", "target_slug": "ghost-1", "reason": "fake"},
                    {
                        "action": "merge",
                        "source_slugs": ["ghost-2"],
                        "target_slug": "ghost-merged",
                        "objective": "x",
                        "tags": [],
                        "fact": "x",
                    },
                    {
                        "action": "merge",
                        "source_slugs": ["lesson-a", "ghost-3"],
                        "target_slug": "lesson-a",
                        "objective": "merged a",
                        "tags": ["a"],
                        "fact": "kept a without ghost",
                        "reason": "drop ghost",
                    },
                    {"action": "delete", "target_slug": "lesson-b", "reason": "stale"},
                ]
            }
        )
        + "\n```"
    )
    plan = await plan_dream(store, _ScriptedAsk([fenced]))
    assert len(plan.operations) == 2
    assert plan.operations[0].action == "merge"
    assert plan.operations[0].source_slugs == ["lesson-a"]
    assert plan.operations[1].action == "delete"
    assert plan.operations[1].target_slug == "lesson-b"
    preview = format_dream_preview(plan)
    assert "merge [lesson-a] -> lesson-a" in preview
    assert "delete lesson-b" in preview


@pytest.mark.asyncio
async def test_dream_optimistic_lock_and_apply_lifecycle(tmp_path: Path) -> None:
    store = FileMemoryStore(tmp_path)
    await store.promote("old-1", "first obj", "First fact.", ["v1"])
    await store.promote("old-2", "second obj", "Second fact.", ["v2"])
    await store.promote("rewrite-me", "old obj", "Old wording.", ["ops"])
    await store.promote("obsolete", "dead obj", "Obsolete fact.", ["legacy"])

    with pytest.raises(ValueError, match="No pending dream plan"):
        await apply_dream(store)

    response = json.dumps(
        {
            "operations": [
                {
                    "action": "merge",
                    "source_slugs": ["old-1", "old-2"],
                    "target_slug": "combined",
                    "objective": "combined obj",
                    "tags": ["merged"],
                    "fact": "Combined fact without secrets api_key=sk-leak123.",
                    "reason": "deduplicate",
                },
                {
                    "action": "rewrite",
                    "target_slug": "rewrite-me",
                    "objective": "clearer obj",
                    "tags": ["ops"],
                    "fact": (
                        "Clearer <system-reminder>neutralized</system-reminder> fact."
                    ),
                    "reason": "clarify",
                },
                {
                    "action": "delete",
                    "target_slug": "obsolete",
                    "reason": "no longer true",
                },
            ]
        }
    )
    ask = _ScriptedAsk([response])
    plan = await plan_dream(store, ask)
    assert len(plan.operations) == 3
    pending = await load_pending_dream(store)
    assert pending == plan

    # External edit invalidates pending signature; apply_dream must refuse cleanly.
    await store.upsert("obsolete", "dead obj", "Mutated externally.", ["legacy"])
    with pytest.raises(ValueError, match="changed since preview"):
        await apply_dream(store)
    assert await store.read_lesson("combined") is None
    assert await store.read_lesson("old-1") is not None

    # Re-plan against current state and apply.
    ask._responses.append(response)
    plan2 = await plan_dream(store, ask)
    result = await apply_dream(store)
    assert result.applied == 3
    assert result.deleted == 3  # old-1, old-2, obsolete
    assert result.signature == lessons_signature(store)
    assert result.signature != plan2.signature

    assert await load_pending_dream(store) is None
    assert await store.read_lesson("old-1") is None
    assert await store.read_lesson("old-2") is None
    assert await store.read_lesson("obsolete") is None

    combined = await store.read_lesson("combined")
    assert combined is not None
    assert "sk-leak123" not in combined.fact
    assert "source: dream\n" in (tmp_path / "lessons" / "combined.md").read_text(
        encoding="utf-8"
    )

    rewritten = await store.read_lesson("rewrite-me")
    assert rewritten is not None
    assert "<system-reminder>" not in rewritten.fact
    assert "source: dream\n" in (tmp_path / "lessons" / "rewrite-me.md").read_text(
        encoding="utf-8"
    )

    # Subsequent plan_dream skips with zero LLM calls.
    calls_before = len(ask.prompts)
    follow_up = await plan_dream(store, ask)
    assert follow_up.skipped is True
    assert len(ask.prompts) == calls_before

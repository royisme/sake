"""Tests for ``sake.eval.taxonomy`` covering all 10 failure classes."""

from __future__ import annotations

from datetime import UTC, datetime

from pydantic import BaseModel

from sake.agent.runtime.tape import TapeEntry, TapeEntryKind
from sake.eval.models import FailureKind
from sake.eval.taxonomy import FailureTaxonomy


class _FeedbackStub(BaseModel):
    id: str
    session_id: str
    entry_id: int | None = None
    rating: str
    note: str = ""
    created_at: datetime = datetime(2026, 12, 8, tzinfo=UTC)


def _entry(eid: int, kind: TapeEntryKind, payload: dict) -> TapeEntry:
    return TapeEntry(id=eid, kind=kind, payload=payload)


def test_taxonomy_classifies_all_ten_trace_events_accurately() -> None:
    taxonomy = FailureTaxonomy()
    events = [
        {
            "entry_id": 1,
            "type": "trace.tool_call",
            "data": {
                "tool_name": "edit",
                "status": "invalid_arguments",
                "error_code": "invalid_arguments",
            },
        },
        {
            "entry_id": 2,
            "type": "trace.tool_call",
            "data": {"tool_name": "bash", "status": "error", "is_error": True},
        },
        {
            "entry_id": 3,
            "type": "trace.tool_call",
            "data": {"tool_name": "bash", "status": "error", "is_error": True},
        },
        {
            "entry_id": 4,
            "type": "trace.tool_call",
            "data": {
                "tool_name": "bash",
                "status": "error",
                "is_error": True,
                "loop_gate": True,
            },
        },
        {
            "entry_id": 5,
            "type": "trace.tool_call",
            "data": {
                "tool_name": "bash",
                "status": "denied",
                "sandbox_denied": True,
                "error_code": "sandbox_denied",
            },
        },
        {
            "entry_id": 6,
            "type": "trace.tool_call",
            "data": {
                "tool_name": "write",
                "status": "denied",
                "approval_blocked": True,
            },
        },
        {
            "entry_id": 7,
            "type": "trace.compaction",
            "data": {"overflow_triggered": True},
        },
        {
            "entry_id": 8,
            "type": "trace.compaction",
            "data": {"overflow_triggered": True},
        },
        {
            "entry_id": 9,
            "type": "trace.llm_call",
            "data": {
                "is_error": True,
                "error_code": "RateLimitError",
                "retries_exhausted": True,
            },
        },
        {
            "entry_id": 10,
            "type": "trace.turn_outcome",
            "data": {
                "outcome": "max_steps",
                "goal_round_limit": True,
                "judge_rejected": True,
                "verification_failed": True,
            },
        },
    ]
    feedback = [
        _FeedbackStub(
            id="fb1", session_id="s1", entry_id=10, rating="bad", note="broken"
        )
    ]
    tags = taxonomy.classify_trace_events(
        events, session_id="s1", feedback_records=feedback
    )
    detected = {tag.kind for tag in tags}
    assert detected == set(FailureKind)
    assert all(tag.session_id == "s1" for tag in tags)


def test_taxonomy_classifies_legacy_tape_entries_accurately() -> None:
    taxonomy = FailureTaxonomy()
    entries = [
        _entry(
            1,
            TapeEntryKind.TOOL_RESULT,
            {
                "tool_call_id": "c1",
                "tool_name": "read",
                "status": "unknown_tool",
                "content": "unknown",
            },
        ),
        _entry(
            2,
            TapeEntryKind.TOOL_RESULT,
            {
                "tool_call_id": "c2",
                "tool_name": "bash",
                "status": "denied",
                "content": "sandbox-exec: operation not permitted",
            },
        ),
        _entry(
            3,
            TapeEntryKind.TOOL_RESULT,
            {
                "tool_call_id": "c3",
                "tool_name": "write",
                "status": "denied",
                "content": "user denied tool call",
            },
        ),
        _entry(
            4,
            TapeEntryKind.EVENT,
            {"type": "loop.gate.tripped", "data": {"tool": "bash", "count": 3}},
        ),
        _entry(
            5,
            TapeEntryKind.EVENT,
            {"type": "loop.provider_retry", "data": {"attempt": 1}},
        ),
        _entry(
            6,
            TapeEntryKind.EVENT,
            {
                "type": "loop.error",
                "data": {"error_type": "TimeoutError", "message": "timed out"},
            },
        ),
        _entry(
            7,
            TapeEntryKind.EVENT,
            {"type": "compaction.irreducible", "data": {"message": "cannot compact"}},
        ),
        _entry(
            8,
            TapeEntryKind.EVENT,
            {
                "type": "goal.verdict",
                "data": {"ok": False, "judge_failed": False, "reason": "incomplete"},
            },
        ),
        _entry(
            9,
            TapeEntryKind.EVENT,
            {
                "type": "goal.verdict",
                "data": {"ok": False, "capped": True, "reason": "reaction_budget"},
            },
        ),
        _entry(
            10,
            TapeEntryKind.EVENT,
            {"type": "verification.failed", "data": {"reason": "pytest failed"}},
        ),
        _entry(
            11,
            TapeEntryKind.EVENT,
            {"type": "feedback.recorded", "data": {"rating": "bad", "note": "wrong"}},
        ),
    ]
    tags = taxonomy.classify_tape(entries, session_id="legacy-1")
    detected = {tag.kind for tag in tags}
    assert detected == set(FailureKind)


def test_taxonomy_supports_trace_events_inside_tape_entries() -> None:
    taxonomy = FailureTaxonomy()
    entries = [
        _entry(
            1,
            TapeEntryKind.EVENT,
            {
                "type": "trace.llm_call",
                "data": {"error_code": "ContextLengthError", "is_error": True},
            },
        ),
        _entry(
            2,
            TapeEntryKind.EVENT,
            {
                "type": "trace.tool_call",
                "data": {"tool_name": "bash", "status": "ok", "is_error": False},
            },
        ),
        _entry(
            3,
            TapeEntryKind.EVENT,
            {
                "type": "trace.turn_outcome",
                "data": {"outcome": "completed", "verification_failed": False},
            },
        ),
    ]
    tags = taxonomy.classify_tape(entries)
    assert [t.kind for t in tags] == [FailureKind.CONTEXT_OVERFLOW_THRASH]


def test_taxonomy_ignores_clean_session_and_positive_feedback() -> None:
    taxonomy = FailureTaxonomy()
    entries = [
        _entry(
            1,
            TapeEntryKind.TOOL_RESULT,
            {
                "tool_call_id": "c1",
                "tool_name": "read",
                "status": "ok",
                "content": "ok",
            },
        ),
        _entry(
            2,
            TapeEntryKind.EVENT,
            {"type": "trace.compaction", "data": {"overflow_triggered": True}},
        ),
        _entry(
            3,
            TapeEntryKind.EVENT,
            {"type": "goal.verdict", "data": {"ok": True, "judge_failed": False}},
        ),
    ]
    tags = taxonomy.classify_tape(
        entries, feedback_records=[{"rating": "good", "note": "nice"}]
    )
    assert tags == []


def test_taxonomy_consecutive_tool_streak_resets_on_ok() -> None:
    taxonomy = FailureTaxonomy(repeat_threshold=3)
    entries = [
        _entry(
            1,
            TapeEntryKind.TOOL_RESULT,
            {"tool_name": "bash", "status": "error", "content": "e1"},
        ),
        _entry(
            2,
            TapeEntryKind.TOOL_RESULT,
            {"tool_name": "bash", "status": "error", "content": "e2"},
        ),
        _entry(
            3,
            TapeEntryKind.TOOL_RESULT,
            {"tool_name": "bash", "status": "ok", "content": "ok"},
        ),
        _entry(
            4,
            TapeEntryKind.TOOL_RESULT,
            {"tool_name": "bash", "status": "error", "content": "e3"},
        ),
    ]
    assert taxonomy.classify_tape(entries) == []
    entries.extend(
        [
            _entry(
                5,
                TapeEntryKind.TOOL_RESULT,
                {"tool_name": "bash", "status": "error", "content": "e4"},
            ),
            _entry(
                6,
                TapeEntryKind.TOOL_RESULT,
                {"tool_name": "bash", "status": "error", "content": "e5"},
            ),
        ]
    )
    tags = taxonomy.classify_tape(entries)
    assert [t.kind for t in tags] == [FailureKind.REPEAT_TOOL_STALL]
    assert tags[0].entry_ids == [4, 5, 6]

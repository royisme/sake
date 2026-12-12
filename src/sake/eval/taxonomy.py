"""Rule-first failure taxonomy classifier for tapes, traces, and feedback."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from sake.agent.runtime.tape import TapeEntry, TapeEntryKind
from sake.eval._taxonomy_rules import (
    SCHEMA_STATUSES,
    TRANSIENT_ERRORS,
    TaxonomyAccumulator,
    apply_legacy_event,
    apply_tool_result_entry,
)
from sake.eval.models import FailureKind, FailureTag

_FAIL_STATUSES = frozenset(
    {"error", "timeout", "denied", "invalid_arguments", "unknown_tool"}
)


def _as_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    dump = getattr(value, "model_dump", None)
    if callable(dump) and isinstance((res := dump(mode="python")), Mapping):
        return dict(res)
    return {}


class FailureTaxonomy:
    """Deterministic rule-first classifier for tapes, traces, and feedback."""

    def __init__(self, *, repeat_threshold: int = 3) -> None:
        self._repeat_threshold = repeat_threshold

    def classify_tape(
        self,
        entries: Sequence[TapeEntry],
        *,
        session_id: str | None = None,
        feedback_records: Sequence[Any] | None = None,
    ) -> list[FailureTag]:
        """Classify failure modes across a tape entry sequence."""
        acc = TaxonomyAccumulator(
            session_id=session_id, threshold=self._repeat_threshold
        )
        for entry in entries:
            if entry.kind_value == TapeEntryKind.TOOL_RESULT:
                apply_tool_result_entry(acc, entry)
            elif entry.kind_value == TapeEntryKind.EVENT:
                et = str(entry.payload.get("type") or "")
                raw_data = entry.payload.get("data")
                data = dict(raw_data) if isinstance(raw_data, Mapping) else {}
                if et.startswith("trace."):
                    self._trace_event(acc, et, data, entry.id)
                else:
                    apply_legacy_event(acc, et, data, entry.id)
        self._finalize(acc, feedback_records)
        return list(acc.tags.values())

    def classify_trace_events(
        self,
        events: Sequence[Mapping[str, Any]],
        *,
        session_id: str | None = None,
        feedback_records: Sequence[Any] | None = None,
    ) -> list[FailureTag]:
        """Classify failure modes across normalized ``trace.*`` event dicts."""
        acc = TaxonomyAccumulator(
            session_id=session_id, threshold=self._repeat_threshold
        )
        for idx, raw in enumerate(events):
            et, data, eid = self._unpack(raw, idx)
            self._trace_event(acc, et, data, eid)
        self._finalize(acc, feedback_records)
        return list(acc.tags.values())

    def _unpack(
        self, raw: Mapping[str, Any], idx: int
    ) -> tuple[str, dict[str, Any], int]:
        raw_id = raw.get("entry_id", raw.get("id"))
        eid = (
            raw_id if isinstance(raw_id, int) and not isinstance(raw_id, bool) else idx
        )
        for key in ("type", "event"):
            if key in raw and isinstance(raw.get("data"), Mapping):
                return str(raw[key]), dict(raw["data"]), eid
        return str(raw.get("event_type") or raw.get("type") or ""), dict(raw), eid

    def _trace_event(
        self,
        acc: TaxonomyAccumulator,
        et: str,
        data: Mapping[str, Any],
        eid: int | None,
    ) -> None:
        if et == "trace.llm_call":
            err = str(data.get("error_code") or "")
            if err == "ContextLengthError":
                acc.add(
                    FailureKind.CONTEXT_OVERFLOW_THRASH,
                    "trace.llm_call.context_length",
                    eid,
                    detail=err,
                    conf=0.96,
                )
            elif bool(data.get("retries_exhausted")) or (
                bool(data.get("is_error")) and err in TRANSIENT_ERRORS
            ):
                acc.add(
                    FailureKind.PROVIDER_TRANSIENT_EXHAUSTED,
                    "trace.llm_call.transient_exhausted",
                    eid,
                    detail=err or "retries_exhausted",
                    conf=0.98,
                )
        elif et == "trace.tool_call":
            self._trace_tool_call(acc, data, eid)
        elif et == "trace.compaction" and bool(data.get("overflow_triggered")):
            acc.overflows += 1
            if eid is not None:
                acc.overflow_ids.append(eid)
        elif et == "trace.turn_outcome":
            outcome = str(data.get("outcome") or "")
            reason = str(data.get("stop_reason") or outcome)
            for cond, kind, rule in (
                (
                    bool(data.get("loop_gate")),
                    FailureKind.REPEAT_TOOL_STALL,
                    "trace.turn_outcome.loop_gate",
                ),
                (
                    bool(data.get("goal_round_limit")) or outcome == "max_steps",
                    FailureKind.GOAL_ROUND_LIMIT,
                    "trace.turn_outcome.goal_round_limit",
                ),
                (
                    bool(data.get("judge_rejected")),
                    FailureKind.JUDGE_REJECTED,
                    "trace.turn_outcome.judge_rejected",
                ),
                (
                    bool(data.get("verification_failed")),
                    FailureKind.VERIFICATION_FAILED,
                    "trace.turn_outcome.verification_failed",
                ),
            ):
                if cond:
                    acc.add(kind, rule, eid, detail=reason, conf=0.98)

    def _trace_tool_call(
        self, acc: TaxonomyAccumulator, data: Mapping[str, Any], eid: int | None
    ) -> None:
        tool = str(data.get("tool_name") or "") or None
        status, err = str(data.get("status") or ""), str(data.get("error_code") or "")
        if bool(data.get("sandbox_denied")) or err == "sandbox_denied":
            acc.add(
                FailureKind.SANDBOX_DENIED,
                "trace.tool_call.sandbox_denied",
                eid,
                tool,
                err or status,
                0.99,
            )
        elif bool(data.get("approval_blocked")) or status == "denied":
            acc.add(
                FailureKind.APPROVAL_BLOCKED,
                "trace.tool_call.approval_blocked",
                eid,
                tool,
                err or status,
                0.96,
            )
        if status in SCHEMA_STATUSES or err in SCHEMA_STATUSES:
            acc.add(
                FailureKind.TOOL_SCHEMA_FIGHT,
                "trace.tool_call.schema_error",
                eid,
                tool,
                err or status,
            )
        if bool(data.get("loop_gate")):
            acc.add(
                FailureKind.REPEAT_TOOL_STALL,
                "trace.tool_call.loop_gate",
                eid,
                tool,
                "loop_gate",
                1.0,
            )
        failed = bool(data.get("is_error")) or status in _FAIL_STATUSES
        acc.step_tool(tool, failed, eid, "trace.tool_call.repeat_streak")

    def _finalize(
        self, acc: TaxonomyAccumulator, feedback: Sequence[Any] | None
    ) -> None:
        if acc.overflows >= 2:
            for eid in acc.overflow_ids:
                acc.add(
                    FailureKind.CONTEXT_OVERFLOW_THRASH,
                    "compaction.repeated_overflow",
                    eid,
                    detail=f"overflows={acc.overflows}",
                    conf=0.94,
                )
        for item in feedback or ():
            rec = _as_dict(item)
            if rec.get("rating") == "bad":
                raw_eid = rec.get("entry_id")
                eid = (
                    raw_eid
                    if isinstance(raw_eid, int) and not isinstance(raw_eid, bool)
                    else None
                )
                acc.add(
                    FailureKind.USER_NEGATIVE_FEEDBACK,
                    "feedback.negative",
                    eid,
                    detail=str(rec.get("note") or ""),
                    conf=1.0,
                )

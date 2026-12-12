"""Rule-first failure taxonomy accumulator and legacy event rules."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from sake.agent.runtime.tape import TapeEntry
from sake.eval.models import FailureKind, FailureTag

TRANSIENT_ERRORS = frozenset(
    {"RateLimitError", "TimeoutError", "APIConnectionError", "ServiceUnavailableError"}
)
SCHEMA_STATUSES = frozenset({"invalid_arguments", "unknown_tool"})
_SANDBOX_WORDS = (
    "sandbox_denied",
    "sandbox-exec",
    "seatbelt",
    "bwrap",
    "sandbox denied",
    "operation not permitted",
)
_VERIFY_EVENTS = frozenset(
    {"verification.failed", "goal.gate_failed", "eval.check_failed"}
)


def is_sandbox_denial(data: Mapping[str, Any]) -> bool:
    """Return whether tool payload or trace data indicates an OS sandbox denial."""
    if bool(data.get("sandbox_denied")) or (
        str(data.get("error_code") or "").lower() == "sandbox_denied"
    ):
        return True
    meta = data.get("metadata")
    if isinstance(meta, Mapping) and meta.get("sandbox_denied"):
        return True
    text = " ".join(
        str(data.get(k, "")) for k in ("content", "detail", "reason", "metadata")
    ).lower()
    return any(w in text for w in _SANDBOX_WORDS)


@dataclass
class TaxonomyAccumulator:
    """Mutable per-tape rule accumulator emitting deduplicated ``FailureTag``s."""

    session_id: str | None = None
    threshold: int = 3
    tags: dict[tuple[FailureKind, str | None, str], FailureTag] = field(
        default_factory=dict
    )
    streak_tool: str | None = None
    streak_ids: list[int] = field(default_factory=list)
    streak_count: int = 0
    overflows: int = 0
    overflow_ids: list[int] = field(default_factory=list)
    saw_retry: bool = False

    def add(
        self,
        kind: FailureKind,
        rule: str,
        eid: int | None = None,
        tool: str | None = None,
        detail: str = "",
        conf: float = 0.95,
    ) -> None:
        key = (kind, tool, rule)
        tag = self.tags.get(key)
        if tag is None:
            self.tags[key] = FailureTag(
                kind=kind,
                confidence=conf,
                rule=rule,
                session_id=self.session_id,
                entry_ids=[eid] if eid is not None else [],
                tool_name=tool,
                detail=detail[:200],
            )
            return
        if eid is not None and eid not in tag.entry_ids:
            tag.entry_ids.append(eid)
        tag.confidence = max(tag.confidence, conf)
        if detail and not tag.detail:
            tag.detail = detail[:200]

    def step_tool(
        self, tool: str | None, failed: bool, eid: int | None, rule: str
    ) -> None:
        if not failed or not tool:
            self.streak_tool, self.streak_ids, self.streak_count = None, [], 0
            return
        if self.streak_tool == tool:
            self.streak_count += 1
            if eid is not None:
                self.streak_ids.append(eid)
        else:
            self.streak_tool = tool
            self.streak_count = 1
            self.streak_ids = [eid] if eid is not None else []
        if self.streak_count >= self.threshold:
            msg = f"tool {tool} failed {self.streak_count}x"
            for item in self.streak_ids or [eid]:
                self.add(FailureKind.REPEAT_TOOL_STALL, rule, item, tool, msg, 0.92)


def apply_legacy_event(
    acc: TaxonomyAccumulator, et: str, data: Mapping[str, Any], eid: int
) -> None:
    """Apply legacy non-``trace.*`` tape event rules to ``acc``."""
    if et == "loop.gate.tripped":
        tool = str(data.get("tool") or "") or None
        acc.add(
            FailureKind.REPEAT_TOOL_STALL,
            "event.loop.gate.tripped",
            eid,
            tool,
            f"loop gate on {tool}",
            1.0,
        )
    elif et == "loop.max_steps":
        acc.add(
            FailureKind.GOAL_ROUND_LIMIT,
            "event.loop.max_steps",
            eid,
            detail=f"max_steps={data.get('max_steps')}",
            conf=1.0,
        )
    elif et == "loop.provider_retry":
        acc.saw_retry = True
    elif et == "loop.error":
        err, msg = str(data.get("error_type") or ""), str(data.get("message") or "")
        if err == "ContextLengthError":
            acc.add(
                FailureKind.CONTEXT_OVERFLOW_THRASH,
                "event.loop.error.context_length",
                eid,
                detail=msg,
                conf=0.96,
            )
        elif err in TRANSIENT_ERRORS or acc.saw_retry:
            acc.add(
                FailureKind.PROVIDER_TRANSIENT_EXHAUSTED,
                "event.loop.error.transient_exhausted",
                eid,
                detail=f"{err}: {msg}",
            )
    elif et in {"compaction.overflow", "compaction.irreducible"}:
        acc.overflows += 1
        acc.overflow_ids.append(eid)
        if et == "compaction.irreducible":
            acc.add(
                FailureKind.CONTEXT_OVERFLOW_THRASH,
                "event.compaction.irreducible",
                eid,
                detail=str(data.get("message") or ""),
                conf=1.0,
            )
    elif et == "goal.verdict":
        reason = str(data.get("reason") or "")
        if data.get("capped"):
            acc.add(
                FailureKind.GOAL_ROUND_LIMIT,
                "event.goal.verdict.capped",
                eid,
                detail=reason,
                conf=1.0,
            )
        elif data.get("ok") is False and not data.get("judge_failed"):
            acc.add(
                FailureKind.JUDGE_REJECTED,
                "event.goal.verdict.rejected",
                eid,
                detail=reason,
                conf=0.98,
            )
    elif et == "goal" and data.get("action") == "pause":
        reason, ev = str(data.get("reason") or ""), str(data.get("evidence") or "")
        if reason == "reaction_budget":
            acc.add(
                FailureKind.GOAL_ROUND_LIMIT,
                "event.goal.reaction_budget",
                eid,
                detail=ev,
                conf=1.0,
            )
        elif reason in {"gate_failed", "verification_failed"}:
            acc.add(
                FailureKind.VERIFICATION_FAILED,
                "event.goal.verification_failed",
                eid,
                detail=ev,
                conf=0.98,
            )
    elif et in _VERIFY_EVENTS:
        detail = str(data.get("detail") or data.get("reason") or "")
        acc.add(
            FailureKind.VERIFICATION_FAILED,
            f"event.{et}",
            eid,
            detail=detail,
            conf=0.98,
        )
    elif et == "feedback.recorded" and data.get("rating") == "bad":
        acc.add(
            FailureKind.USER_NEGATIVE_FEEDBACK,
            "event.feedback.bad",
            eid,
            detail=str(data.get("note") or ""),
            conf=1.0,
        )


def apply_tool_result_entry(acc: TaxonomyAccumulator, entry: TapeEntry) -> None:
    """Apply ``TapeEntryKind.TOOL_RESULT`` rules to ``acc``."""
    p = entry.payload
    status, content = str(p.get("status") or ""), str(p.get("content") or "")
    tool = str(p.get("tool_name") or "") or None
    if status in SCHEMA_STATUSES:
        acc.add(
            FailureKind.TOOL_SCHEMA_FIGHT,
            f"tape.tool_result.{status}",
            entry.id,
            tool,
            content,
        )
    elif status == "denied":
        sb = is_sandbox_denial(p)
        kind = FailureKind.SANDBOX_DENIED if sb else FailureKind.APPROVAL_BLOCKED
        rule = f"tape.tool_result.{'sandbox_denied' if sb else 'approval_blocked'}"
        acc.add(kind, rule, entry.id, tool, content, 0.98 if sb else 0.95)
    acc.step_tool(tool, status != "ok", entry.id, "tape.tool_result.repeat_streak")

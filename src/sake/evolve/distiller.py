"""Offline failure clustering and threshold-gated proposal drafting."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

from pydantic import BaseModel

from sake.agent.runtime.tape import TapeEntry, TapeEntryKind
from sake.eval.feedback import FeedbackRecord, FileFeedbackStore
from sake.eval.models import FailureKind, FailureTag
from sake.eval.taxonomy import FailureTaxonomy
from sake.evolve.candidates import draft_proposal
from sake.evolve.models import EvolutionProposal, FailureCluster, ProposalStatus
from sake.session.query import SessionQuery

_SAMPLE_LIMIT = 20
_BLOCKING_STATUSES = frozenset(
    {ProposalStatus.REJECTED.value, ProposalStatus.ROLLED_BACK.value}
)
_TAXONOMY_KINDS = (TapeEntryKind.TOOL_RESULT.value, TapeEntryKind.EVENT.value)


class DistillerConfig(BaseModel):
    """Thresholds that decide when a failure cluster becomes a proposal."""

    min_cluster_hits: int = 3
    min_distinct_sessions: int = 2
    cooldown_days: int = 7
    max_proposals_per_run: int = 3
    max_artifact_chars: int = 8_000


def cluster_signature(tag: FailureTag) -> str:
    """Stable ``(failure_kind, tool_name, rule)`` signature for one ``FailureTag``."""
    return f"{tag.kind.value}:{tag.tool_name or '*'}:{tag.rule}"


def cluster_id(signature: str) -> str:
    """Deterministic cluster id derived from ``signature``."""
    return hashlib.sha256(signature.encode()).hexdigest()[:16]


@dataclass
class _ClusterAccumulator:
    kind: FailureKind
    tool_name: str | None
    hit_count: int = 0
    session_ids: list[str] = field(default_factory=list)
    sample_entry_ids: list[tuple[str, int]] = field(default_factory=list)
    feedback_ids: list[str] = field(default_factory=list)


class Distiller:
    """Cluster cross-session failures and draft proposals under hard thresholds."""

    def __init__(
        self,
        config: DistillerConfig | None = None,
        *,
        taxonomy: FailureTaxonomy | None = None,
    ) -> None:
        self.config = config or DistillerConfig()
        self._taxonomy = taxonomy or FailureTaxonomy()

    async def cluster_failures(
        self,
        query: SessionQuery,
        feedback_store: FileFeedbackStore | None = None,
        *,
        since: datetime | None = None,
    ) -> list[FailureCluster]:
        """Aggregate taxonomy failures across indexed sessions by signature."""
        feedback_by_session: dict[str, list[FeedbackRecord]] = defaultdict(list)
        if feedback_store:
            for record in await feedback_store.list(rating="bad"):
                feedback_by_session[record.session_id].append(record)

        def _run(conn: sqlite3.Connection) -> tuple[list[sqlite3.Row], dict[str, Any]]:
            placeholders = ", ".join("?" * len(_TAXONOMY_KINDS))
            rows = conn.execute(
                "SELECT session_id, entry_id, kind, parent_id, created_at, "
                "payload_json FROM tape_entries "
                f"WHERE kind IN ({placeholders}) ORDER BY session_id, entry_id",
                _TAXONOMY_KINDS,
            ).fetchall()
            updated = {
                str(r["session_id"]): r["updated_at"]
                for r in conn.execute("SELECT session_id, updated_at FROM sessions")
            }
            return rows, updated

        rows, updated = await query.index.query(_run)
        entries_by_session: dict[str, list[TapeEntry]] = {
            sid: [] for sid in _in_window(updated, since)
        }
        for row in rows:
            sid = str(row["session_id"])
            if sid in entries_by_session:
                entries_by_session[sid].append(_entry(row))
        accumulators: dict[str, _ClusterAccumulator] = {}
        for sid, entries in entries_by_session.items():
            records = feedback_by_session.get(sid, [])
            tags = self._taxonomy.classify_tape(
                entries, session_id=sid, feedback_records=records
            )
            for tag in tags:
                _accumulate(accumulators, tag, sid, records)
        return [
            FailureCluster(
                cluster_id=cluster_id(signature),
                failure_kind=acc.kind,
                tool_name=acc.tool_name,
                signature=signature,
                hit_count=acc.hit_count,
                session_ids=acc.session_ids,
                sample_entry_ids=acc.sample_entry_ids[:_SAMPLE_LIMIT],
                feedback_ids=acc.feedback_ids,
            )
            for signature, acc in sorted(
                accumulators.items(), key=lambda item: (-item[1].hit_count, item[0])
            )
        ]

    async def distill(
        self,
        clusters: Sequence[FailureCluster],
        *,
        existing_ledger: Sequence[dict[str, Any]] = (),
        explicit_feedback_ids: Sequence[str] = (),
        now: datetime | None = None,
    ) -> list[EvolutionProposal]:
        """Draft proposals for clusters passing thresholds, feedback, and cooldown.

        ``existing_ledger`` rows carry ``signature``, ``status``, ``hit_count`` and
        ``recorded_at``; a rejected or rolled-back signature stays blocked until the
        cooldown expires or the cluster's hits at least double.
        """
        at = _aware(now or datetime.now(UTC))
        cooldown = _cooldown_hits(existing_ledger, at, self.config.cooldown_days)
        explicit = set(explicit_feedback_ids)
        eligible: list[FailureCluster] = []
        for cluster in clusters:
            recurring = cluster.hit_count >= self.config.min_cluster_hits and (
                len(set(cluster.session_ids)) >= self.config.min_distinct_sessions
            )
            if not (recurring or explicit & set(cluster.feedback_ids)):
                continue
            previous = cooldown.get(cluster.signature)
            if previous is not None and not (
                previous > 0 and cluster.hit_count >= 2 * previous
            ):
                continue
            eligible.append(cluster)
        return [
            draft_proposal(
                cluster, now=at, max_artifact_chars=self.config.max_artifact_chars
            )
            for cluster in eligible[: self.config.max_proposals_per_run]
        ]


def _accumulate(
    accumulators: dict[str, _ClusterAccumulator],
    tag: FailureTag,
    session_id: str,
    records: Sequence[FeedbackRecord],
) -> None:
    signature = cluster_signature(tag)
    acc = accumulators.setdefault(
        signature, _ClusterAccumulator(tag.kind, tag.tool_name)
    )
    acc.hit_count += max(1, len(tag.entry_ids))
    if session_id not in acc.session_ids:
        acc.session_ids.append(session_id)
    acc.sample_entry_ids.extend((session_id, eid) for eid in tag.entry_ids)
    if tag.kind is FailureKind.USER_NEGATIVE_FEEDBACK:
        acc.feedback_ids.extend(record.id for record in records)
        acc.hit_count = max(acc.hit_count, len(acc.feedback_ids))


def _cooldown_hits(
    ledger: Sequence[dict[str, Any]], now: datetime, cooldown_days: int
) -> dict[str, int]:
    window = now - timedelta(days=cooldown_days)
    hits: dict[str, int] = {}
    for row in ledger:
        signature, status = row.get("signature"), row.get("status")
        recorded = _parse_time(row.get("recorded_at") or row.get("created_at"))
        if not signature or status not in _BLOCKING_STATUSES:
            continue
        if recorded is None or recorded < window:
            continue
        hits[str(signature)] = max(
            hits.get(str(signature), 0), int(row.get("hit_count") or 0)
        )
    return hits


def _in_window(updated: dict[str, Any], since: datetime | None) -> list[str]:
    if since is None:
        return list(updated)
    floor = _aware(since)
    return [
        sid
        for sid, stamp in updated.items()
        if (_parse_time(stamp) or datetime.min.replace(tzinfo=UTC)) >= floor
    ]


def _parse_time(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return _aware(value)
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    return _aware(parsed)


def _aware(value: datetime) -> datetime:
    return value if value.tzinfo else value.replace(tzinfo=UTC)


def _entry(row: sqlite3.Row) -> TapeEntry:
    return TapeEntry(
        id=int(row["entry_id"]),
        kind=str(row["kind"]),
        payload=json.loads(row["payload_json"]),
        created_at=_parse_time(row["created_at"]) or datetime.now(UTC),
        parent_id=row["parent_id"],
    )

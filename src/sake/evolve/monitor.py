"""On-demand drift check for live revisions: local projections only, zero LLM calls."""

from __future__ import annotations

import json
import sqlite3
from asyncio import to_thread
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from sake.evolve.models import DriftAlert, EvolutionProposal
from sake.session.query import SessionQuery

WINDOW = 20
Action = Literal["ok", "warn_rollback", "auto_rollback"]
_LIVE = ("promoted", "trial_active")
_ROLLBACK: dict[str, Action] = {
    "promoted": "warn_rollback",
    "trial_active": "auto_rollback",
}


async def check_drift(
    query: SessionQuery,
    ledger_path: Path,
    *,
    profile: str | None,
    model: str | None,
    min_sessions: int = 5,
    max_regression_delta: float = 0.15,
) -> list[DriftAlert]:
    """Flag live revisions whose failure rate regressed past ``max_regression_delta``.

    A revision is attributed only when the current ``profile`` and ``model`` match
    the sessions it was distilled from. Baseline and current rates are the share
    of sessions with a tool error on the revision's failing tool, over the newest
    same-profile, same-model sessions before and after promotion; a current
    window shorter than ``min_sessions`` never alerts.
    """
    if profile is None or model is None:
        return []
    revisions = _live_revisions(await to_thread(_read_rows, ledger_path))
    if not revisions:
        return []
    proposals = await to_thread(
        _load_proposals, ledger_path.parent / "proposals", revisions
    )
    scope = (profile, model, min_sessions, max_regression_delta)
    return await query.index.query(lambda conn: _drift(conn, proposals, scope))


def _read_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def _live_revisions(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    live: dict[str, dict[str, Any]] = {}
    for row in rows:
        revision_id = row.get("revision_id")
        if not revision_id:
            continue
        if row.get("status") in _LIVE:
            live[str(revision_id)] = row
        else:
            live.pop(str(revision_id), None)
    return live


def _load_proposals(
    proposals_dir: Path, revisions: dict[str, dict[str, Any]]
) -> list[tuple[dict[str, Any], EvolutionProposal]]:
    pairs = []
    for row in revisions.values():
        path = proposals_dir / f"{row.get('proposal_id')}.json"
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            pairs.append((row, EvolutionProposal.model_validate(data)))
    return pairs


def _drift(
    conn: sqlite3.Connection,
    pairs: list[tuple[dict[str, Any], EvolutionProposal]],
    scope: tuple[str, str, int, float],
) -> list[DriftAlert]:
    profile, model, min_sessions, max_delta = scope
    alerts: list[DriftAlert] = []
    for row, proposal in pairs:
        promoted_at = _parse(row.get("recorded_at"))
        source = proposal.source_session_ids
        if (
            promoted_at is None
            or not source
            or not _attributed(conn, source, profile, model)
        ):
            continue
        before, after = _windows(conn, profile, model, promoted_at)
        if len(after) < min_sessions or not before:
            continue
        tool = proposal.cluster.tool_name
        baseline = _failure_rate(conn, before, tool)
        current = _failure_rate(conn, after, tool)
        if current - baseline <= max_delta:
            continue
        alerts.append(
            DriftAlert(
                revision_id=str(row["revision_id"]),
                proposal_id=proposal.id,
                profile=profile,
                model=model,
                failure_kind=proposal.cluster.failure_kind,
                sample_sessions=len(after),
                baseline_rate=baseline,
                current_rate=current,
                recommended_action=_ROLLBACK[str(row["status"])],
                detail=f"{tool or 'any tool'} failures {baseline:.0%} -> {current:.0%}",
            )
        )
    return alerts


def _parse(value: Any) -> datetime | None:
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None


def _attributed(
    conn: sqlite3.Connection, source: list[str], profile: str, model: str
) -> bool:
    rows = conn.execute(
        f"SELECT profile, model FROM sessions WHERE session_id IN ({_marks(source)})",
        source,
    ).fetchall()
    return any(row["profile"] == profile and row["model"] == model for row in rows)


def _marks(values: list[str]) -> str:
    return ",".join("?" * len(values))


def _windows(
    conn: sqlite3.Connection, profile: str, model: str, promoted_at: datetime
) -> tuple[list[str], list[str]]:
    rows = conn.execute(
        "SELECT session_id, created_at FROM sessions WHERE profile = ? AND model = ? "
        "ORDER BY created_at DESC LIMIT ?",
        (profile, model, WINDOW * 4),
    ).fetchall()
    before: list[str] = []
    after: list[str] = []
    for row in rows:
        created = _parse(row["created_at"])
        if created is not None:
            (after if created >= promoted_at else before).append(str(row["session_id"]))
    return before[:WINDOW], after[:WINDOW]


def _failure_rate(
    conn: sqlite3.Connection, session_ids: list[str], tool: str | None
) -> float:
    sql = (
        "SELECT COUNT(DISTINCT session_id) FROM session_tools "
        f"WHERE is_error = 1 AND session_id IN ({_marks(session_ids)})"
    )
    params: list[Any] = list(session_ids)
    if tool:
        sql += " AND tool_name = ?"
        params.append(tool)
    failed = int(conn.execute(sql, params).fetchone()[0])
    return failed / len(session_ids)

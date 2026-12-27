"""UI-agnostic async SessionQuery API and pure JSON/Pydantic DTOs."""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from sake.agent.runtime.tape import ReplayEntryKind, TapeEntryKind
from sake.session.index import SessionIndex

_REPLAY_KINDS = frozenset(k.value for k in ReplayEntryKind)
_FTS_TOKEN_RE = re.compile(r"[0-9A-Za-z_\u4e00-\u9fff]+")


class SessionStats(BaseModel):
    """Aggregated token, cost, tool-error, and compaction metrics."""

    session_id: str | None
    session_count: int
    llm_calls: int
    prompt_tokens: int
    cached_tokens: int
    cache_write_tokens: int = 0
    completion_tokens: int
    total_cost_usd: float
    tool_calls: int
    tool_errors: int
    tool_error_rate: float
    compactions: int
    prunes: int
    loop_gate_hits: int
    avg_steps: float
    by_tool: dict[str, dict[str, int | float]]


class SessionQueryHit(BaseModel):
    """One full-text search hit across persisted session tapes."""

    session_id: str
    entry_id: int
    kind: str
    snippet: str
    created_at: str
    score: float


class SessionQueryResult(BaseModel):
    """Result envelope returned by :meth:`SessionQuery.search`."""

    query: str
    total: int
    hits: list[SessionQueryHit]


class EventTraceNode(BaseModel):
    """Causal lineage node penetrating ``surface_op='replace'`` compaction/prune."""

    session_id: str
    entry_id: int
    kind: str
    surface_op: str | None
    replaced_by: int | None
    source_entry_ids: list[int]
    derived_entry_ids: list[int]
    summary: str


class SessionLineageNode(BaseModel):
    """One node in a session/swarm parent-child lineage tree."""

    session_id: str
    owner_session_id: str | None
    swarm_id: str | None
    title: str
    children: list[str]


class SessionQuery:
    """Async query facade backed by a rebuildable :class:`SessionIndex`."""

    def __init__(self, sessions_dir: Path, db_path: Path | None = None) -> None:
        self.index = SessionIndex(sessions_dir, db_path=db_path)

    async def rebuild(self) -> int:
        """Rebuild the derived SQLite index from JSONL session files."""
        return await self.index.rebuild()

    async def sync(self) -> int:
        """Incrementally synchronize the SQLite index with JSONL session files."""
        return await self.index.sync()

    async def search(
        self, query: str, *, session_id: str | None = None, limit: int = 20
    ) -> SessionQueryResult:
        """Run an FTS5 search over indexed tape entries."""
        fts_expr = " ".join(f'"{t}"' for t in _FTS_TOKEN_RE.findall(query.strip()))
        if not fts_expr or limit <= 0:
            return SessionQueryResult(query=query, total=0, hits=[])

        def _run(conn: sqlite3.Connection) -> SessionQueryResult:
            where = "tape_fts MATCH ?" + (
                " AND session_id = ?" if session_id is not None else ""
            )
            params: list[Any] = [
                fts_expr,
                *([session_id] if session_id is not None else ()),
            ]
            cnt = conn.execute(
                f"SELECT COUNT(*) AS c FROM tape_fts WHERE {where}", params
            ).fetchone()
            rows = conn.execute(
                f"SELECT session_id, entry_id, kind, created_at, "
                f"snippet(tape_fts, 4, '[', ']', '...', 16) AS snippet, "
                f"bm25(tape_fts) AS r "
                f"FROM tape_fts WHERE {where} ORDER BY r ASC, entry_id ASC LIMIT ?",
                [*params, limit],
            ).fetchall()
            hits = [
                SessionQueryHit(
                    session_id=str(r["session_id"]),
                    entry_id=int(r["entry_id"]),
                    kind=str(r["kind"]),
                    snippet=str(r["snippet"] or ""),
                    created_at=str(r["created_at"]),
                    score=float(-float(r["r"])),
                )
                for r in rows
            ]
            return SessionQueryResult(
                query=query, total=int(cnt["c"]) if cnt else 0, hits=hits
            )

        return await self.index.query(_run)

    async def stats(self, *, session_id: str | None = None) -> SessionStats:
        """Aggregate token, cost, tool-error, compaction, and outcome metrics."""

        def _run(conn: sqlite3.Connection) -> SessionStats:
            cond = "WHERE session_id = ?" if session_id is not None else ""
            params: tuple[Any, ...] = (session_id,) if session_id is not None else ()
            sess = conn.execute(
                f"SELECT COUNT(*) AS c FROM sessions {cond}", params
            ).fetchone()
            llm = conn.execute(
                f"SELECT COUNT(*) AS c, COALESCE(SUM(prompt_tokens),0) AS p, "
                f"COALESCE(SUM(cached_tokens),0) AS ch, "
                f"COALESCE(SUM(cache_write_tokens),0) AS cw, "
                f"COALESCE(SUM(completion_tokens),0) AS cp, "
                f"COALESCE(SUM(cost_usd),0.0) AS cost FROM session_llm_calls {cond}",
                params,
            ).fetchone()
            tools = conn.execute(
                f"SELECT tool_name, COUNT(*) AS c, COALESCE(SUM(is_error),0) AS e, "
                f"COALESCE(AVG(latency_ms),0.0) AS lat, "
                f"COALESCE(SUM(loop_gate),0) AS g "
                f"FROM session_tools {cond} GROUP BY tool_name",
                params,
            ).fetchall()
            comp = conn.execute(
                f"SELECT COUNT(*) AS c FROM session_compactions {cond}", params
            ).fetchone()
            prune = conn.execute(
                f"SELECT COUNT(*) AS c FROM session_prunes {cond}", params
            ).fetchone()
            out = conn.execute(
                f"SELECT COUNT(*) AS t, COALESCE(AVG(steps),0.0) AS s, "
                f"COALESCE(SUM(loop_gate),0) AS g FROM session_outcomes {cond}",
                params,
            ).fetchone()
            t_calls = sum(int(r["c"]) for r in tools)
            t_errs = sum(int(r["e"]) for r in tools)
            by_tool = {
                str(r["tool_name"]): {
                    "calls": int(r["c"]),
                    "errors": int(r["e"]),
                    "error_rate": round(int(r["e"]) / int(r["c"]), 6)
                    if r["c"]
                    else 0.0,
                    "avg_latency_ms": round(float(r["lat"]), 3),
                }
                for r in sorted(
                    tools, key=lambda r: (-int(r["c"]), str(r["tool_name"]))
                )
            }
            turns = int(out["t"]) if out else 0
            gate_hits = int(out["g"]) if turns > 0 else sum(int(r["g"]) for r in tools)
            return SessionStats(
                session_id=session_id,
                session_count=int(sess["c"]) if sess else 0,
                llm_calls=int(llm["c"]) if llm else 0,
                prompt_tokens=int(llm["p"]) if llm else 0,
                cached_tokens=int(llm["ch"]) if llm else 0,
                cache_write_tokens=int(llm["cw"]) if llm else 0,
                completion_tokens=int(llm["cp"]) if llm else 0,
                total_cost_usd=round(float(llm["cost"]) if llm else 0.0, 8),
                tool_calls=t_calls,
                tool_errors=t_errs,
                tool_error_rate=round(t_errs / t_calls, 6) if t_calls else 0.0,
                compactions=int(comp["c"]) if comp else 0,
                prunes=int(prune["c"]) if prune else 0,
                loop_gate_hits=gate_hits,
                avg_steps=round(float(out["s"]) if out else 0.0, 3),
                by_tool=by_tool,
            )

        return await self.index.query(_run)

    async def trace_event(self, session_id: str, entry_id: int) -> EventTraceNode:
        """Trace ``entry_id`` across ``surface_op='replace'`` boundaries."""

        def _run(conn: sqlite3.Connection) -> EventTraceNode:
            if not conn.execute(
                "SELECT 1 FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone():
                raise FileNotFoundError(f"Unknown session: {session_id}")
            rows = conn.execute(
                "SELECT * FROM tape_entries WHERE session_id = ? ORDER BY entry_id ASC",
                (session_id,),
            ).fetchall()
            return _build_event_trace(session_id, entry_id, rows)

        return await self.index.query(_run)

    async def trace_session(self, session_id: str) -> list[SessionLineageNode]:
        """Return the full parent-child lineage tree containing ``session_id``."""

        def _run(conn: sqlite3.Connection) -> list[SessionLineageNode]:
            by_id = {
                str(r["session_id"]): r
                for r in conn.execute(
                    "SELECT session_id, owner_session_id, swarm_id, title FROM sessions"
                )
            }
            if session_id not in by_id:
                raise FileNotFoundError(f"Unknown session: {session_id}")
            root_id, seen = session_id, set()
            while root_id not in seen:
                seen.add(root_id)
                owner = by_id[root_id]["owner_session_id"]
                if not owner or str(owner) not in by_id:
                    break
                root_id = str(owner)
            children_map: dict[str, list[str]] = {sid: [] for sid in by_id}
            for sid, row in by_id.items():
                if (
                    row["owner_session_id"]
                    and str(row["owner_session_id"]) in children_map
                ):
                    children_map[str(row["owner_session_id"])].append(sid)
            nodes, queue, visited = [], [root_id], set()
            while queue:
                cur = queue.pop(0)
                if cur in visited or cur not in by_id:
                    continue
                visited.add(cur)
                r, kids = by_id[cur], sorted(children_map.get(cur, []))
                nodes.append(
                    SessionLineageNode(
                        session_id=cur,
                        owner_session_id=r["owner_session_id"],
                        swarm_id=r["swarm_id"],
                        title=str(r["title"]),
                        children=kids,
                    )
                )
                queue.extend(kids)
            return nodes

        return await self.index.query(_run)


def _resolve_replace_sources(row: sqlite3.Row, rows: list[sqlite3.Row]) -> list[int]:
    if row["source_entry_ids_json"]:
        parsed = json.loads(row["source_entry_ids_json"])
        if isinstance(parsed, list) and parsed:
            return [int(x) for x in parsed if isinstance(x, int)]
    eid, kind = int(row["entry_id"]), str(row["kind"])
    if kind == TapeEntryKind.COMPACTION.value:
        keep = int(row["keep_from_id"] or 0)
        allowed = _REPLAY_KINDS - {
            TapeEntryKind.SYSTEM.value,
            TapeEntryKind.COMPACTION.value,
        }
        return [
            int(r["entry_id"])
            for r in rows
            if int(r["entry_id"]) < min(eid, keep) and str(r["kind"]) in allowed
        ]
    if kind == TapeEntryKind.PRUNE.value:
        before = int(row["before_id"] or 0)
        protected = set(
            str(x)
            for x in (json.loads(row["payload_json"]).get("protected_tools") or [])
        )
        return [
            int(r["entry_id"])
            for r in rows
            if int(r["entry_id"]) < before
            and str(r["kind"]) == TapeEntryKind.TOOL_RESULT.value
            and str(json.loads(r["payload_json"]).get("tool_name", "")) not in protected
        ]
    return []


def _build_event_trace(
    session_id: str, entry_id: int, rows: list[sqlite3.Row]
) -> EventTraceNode:
    by_id = {int(r["entry_id"]): r for r in rows}
    if entry_id not in by_id:
        raise KeyError(f"Unknown entry {entry_id} in session {session_id}")
    direct: dict[int, list[int]] = {}
    replaced_by: dict[int, list[int]] = {}
    for row in rows:
        if row["surface_op"] == "replace":
            rid = int(row["entry_id"])
            direct[rid] = _resolve_replace_sources(row, rows)
            for src in direct[rid]:
                replaced_by.setdefault(src, []).append(rid)

    def _expand(rid: int) -> list[int]:
        collected, seen, stack = [], set(), list(reversed(direct.get(rid, [])))
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            collected.append(cur)
            if cur in direct:
                stack.extend(reversed(direct[cur]))
        return collected

    target = by_id[entry_id]
    replacements = sorted(replaced_by.get(entry_id, []))
    children = sorted(int(r["entry_id"]) for r in rows if r["parent_id"] == entry_id)
    if target["surface_op"] == "replace":
        source_ids = _expand(entry_id)
        restored = [
            f"#{s}({by_id[s]['kind']}): {by_id[s]['summary_text'][:120]}"
            for s in source_ids
            if s in by_id and by_id[s]["surface_op"] != "replace"
        ]
        base = str(target["summary_text"] or "")
        summary = f"{base} | restored: {'; '.join(restored)}" if restored else base
    else:
        source_ids = (
            [int(target["parent_id"])] if target["parent_id"] is not None else []
        )
        summary = str(target["summary_text"] or "")
    return EventTraceNode(
        session_id=session_id,
        entry_id=entry_id,
        kind=str(target["kind"]),
        surface_op=target["surface_op"],
        replaced_by=replacements[0] if replacements else None,
        source_entry_ids=source_ids,
        derived_entry_ids=sorted(set(replacements) | set(children)),
        summary=summary,
    )

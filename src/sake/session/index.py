"""Rebuildable SQLite derived index (FTS5 + analytical views) over session JSONL."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import Any, TypeVar

from sake.agent.runtime.telemetry import redact_secrets
from sake.session.index_schema import SCHEMA_SQL, ensure_added_columns
from sake.session.store import derive_title_from_entry_dict, is_untitled_title

T = TypeVar("T")


_EVENT_SPEC: dict[str, tuple[str, tuple[tuple[str, str, Any], ...]]] = {
    "trace.llm_call": (
        # Named columns: migrated DBs have cache_write_tokens appended last
        # by ALTER TABLE, so a positional VALUES would misalign there.
        "INSERT INTO session_llm_calls (session_id, entry_id, created_at, step,"
        " model, provider, prompt_tokens, cached_tokens, cache_write_tokens,"
        " completion_tokens, cost_usd, latency_ms, finish_reason, is_error,"
        " error_code, retry_attempt, retries_exhausted)"
        " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            ("step", "int", 1),
            ("model", "opt", None),
            ("provider", "opt", None),
            ("prompt_tokens", "int", 0),
            ("cached_tokens", "int", 0),
            ("cache_write_tokens", "int", 0),
            ("completion_tokens", "int", 0),
            ("cost_usd", "float", 0.0),
            ("latency_ms", "float", 0.0),
            ("finish_reason", "opt", None),
            ("is_error", "bool", 0),
            ("error_code", "opt", None),
            ("retry_attempt", "int", 0),
            ("retries_exhausted", "bool", 0),
        ),
    ),
    "trace.tool_call": (
        "INSERT INTO session_tools VALUES (NULL,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            ("step", "int", 1),
            ("call_id", "str", ""),
            ("tool_name", "str", ""),
            ("status", "str", "ok"),
            ("is_error", "bool", 0),
            ("error_code", "opt", None),
            ("latency_ms", "float", 0.0),
            ("spilled", "bool", 0),
            ("sandbox_denied", "bool", 0),
            ("approval_blocked", "bool", 0),
            ("loop_gate", "bool", 0),
            ("args_hash", "opt", None),
        ),
    ),
    "trace.compaction": (
        "INSERT INTO session_compactions VALUES (NULL,?,?,?,?,?,?,?,?,?)",
        (
            ("entry_id", "eid", 0),
            ("compacted", "int", 0),
            ("kept_from", "int", 0),
            ("compactor", "opt", None),
            ("prefix_reused", "bool", 0),
            ("overflow_triggered", "bool", 0),
        ),
    ),
    "trace.prune": (
        "INSERT INTO session_prunes VALUES (NULL,?,?,?,?,?,?)",
        (("entry_id", "eid", 0), ("before_id", "int", 0), ("affected_count", "int", 0)),
    ),
    "trace.turn_outcome": (
        "INSERT INTO session_outcomes VALUES (NULL,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            ("outcome", "str", "completed"),
            ("stop_reason", "opt", None),
            ("steps", "int", 0),
            ("prompt_tokens", "int", 0),
            ("completion_tokens", "int", 0),
            ("total_cost_usd", "float", 0.0),
            ("latency_ms", "float", 0.0),
            ("loop_gate", "bool", 0),
            ("goal_round_limit", "bool", 0),
            ("judge_rejected", "bool", 0),
            ("verification_failed", "bool", 0),
        ),
    ),
}
_BASE_SQL = {
    "sessions": "INSERT OR REPLACE INTO sessions VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
    "entries": "INSERT OR REPLACE INTO tape_entries VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
    "fts": "INSERT INTO tape_fts VALUES (?,?,?,?,?)",
}
_TABLES = (
    "session_outcomes",
    "session_prunes",
    "session_compactions",
    "session_tools",
    "session_llm_calls",
    "tape_fts",
    "tape_entries",
    "sessions",
)


class SessionIndex:
    """Manage a rebuildable SQLite index over append-only session JSONL files."""

    def __init__(self, sessions_dir: Path, db_path: Path | None = None) -> None:
        self.sessions_dir = Path(sessions_dir)
        self.db_path = Path(db_path) if db_path else self.sessions_dir / "index.sqlite"
        self._lock = asyncio.Lock()

    async def rebuild(self) -> int:
        """Delete any existing SQLite database and rebuild from all JSONL files."""
        async with self._lock:
            return await asyncio.to_thread(self._rebuild_sync)

    async def sync(self) -> int:
        """Incrementally index new, modified, or deleted JSONL session files."""
        async with self._lock:
            return await asyncio.to_thread(self._sync_sync)

    async def query(self, fn: Callable[[sqlite3.Connection], T]) -> T:
        """Sync stale sessions, then run a read query on a thread connection."""
        await self.sync()
        return await asyncio.to_thread(self._run_read_sync, fn)

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.executescript(SCHEMA_SQL)
        ensure_added_columns(conn)
        return conn

    def _run_read_sync(self, fn: Callable[[sqlite3.Connection], T]) -> T:
        with closing(self._connect()) as conn, conn:
            return fn(conn)

    def _rebuild_sync(self) -> int:
        for suffix in ("", "-wal", "-shm"):
            p = Path(f"{self.db_path}{suffix}")
            if p.exists():
                p.unlink()
        with closing(self._connect()) as conn, conn:
            return self._ingest_paths(conn, self._session_paths())

    def _sync_sync(self) -> int:
        if not self.db_path.exists():
            return self._rebuild_sync()
        paths = self._session_paths()
        with closing(self._connect()) as conn, conn:
            cur = {
                r["session_id"]: (r["file_mtime_ns"], r["file_size"])
                for r in conn.execute(
                    "SELECT session_id, file_mtime_ns, file_size FROM sessions"
                )
            }
            disk = {p.stem: p for p in paths}
            removed = [sid for sid in cur if sid not in disk]
            for sid in removed:
                for tbl in _TABLES:
                    conn.execute(f"DELETE FROM {tbl} WHERE session_id = ?", (sid,))
            changed: list[Path] = []
            for sid, path in disk.items():
                st = path.stat()
                if cur.get(sid) != (st.st_mtime_ns, st.st_size):
                    for tbl in _TABLES:
                        conn.execute(f"DELETE FROM {tbl} WHERE session_id = ?", (sid,))
                    changed.append(path)
            return self._ingest_paths(conn, changed) + len(removed)

    def _session_paths(self) -> list[Path]:
        return (
            sorted(self.sessions_dir.glob("*.jsonl"))
            if self.sessions_dir.exists()
            else []
        )

    def _ingest_paths(self, conn: sqlite3.Connection, paths: list[Path]) -> int:
        if not paths:
            return 0
        buckets: dict[str, list[tuple[Any, ...]]] = {
            k: [] for k in (*_BASE_SQL, *_EVENT_SPEC)
        }
        count = 0
        for path in paths:
            parsed = _parse_session_file(path)
            if parsed is None:
                continue
            count += 1
            for k, rows in parsed.items():
                buckets[k].extend(rows)
        for key, sql in _BASE_SQL.items():
            if buckets[key]:
                conn.executemany(sql, buckets[key])
        for key, (sql, _) in _EVENT_SPEC.items():
            if buckets[key]:
                conn.executemany(sql, buckets[key])
        conn.commit()
        return count


def _parse_session_file(path: Path) -> dict[str, list[tuple[Any, ...]]] | None:
    try:
        st = path.stat()
        lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln]
        first = json.loads(lines[0]) if lines else {}
    except (OSError, json.JSONDecodeError):
        return None
    if first.get("kind") != "SESSION_META" or not isinstance(first.get("meta"), dict):
        return None
    meta = dict(first["meta"])
    sid = str(meta.get("id") or path.stem)
    out: dict[str, list[tuple[Any, ...]]] = {k: [] for k in (*_BASE_SQL, *_EVENT_SPEC)}
    raw_entries: list[dict[str, Any]] = []
    traces: set[str] = set()
    derived_title: str | None = None
    for line in lines[1:]:
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if obj.get("kind") != "TAPE_ENTRY" or not isinstance(obj.get("entry"), dict):
            continue
        entry = obj["entry"]
        kind, payload = str(entry.get("kind", "")), entry.get("payload")
        if isinstance(payload, dict):
            if kind == "meta_update" and isinstance(payload.get("changes"), dict):
                for k, v in payload["changes"].items():
                    if k != "id":
                        meta[k] = v
                if "updated" not in payload["changes"]:
                    meta["updated"] = entry.get("created_at") or meta.get("updated")
            if (
                kind == "event"
                and isinstance(payload.get("type"), str)
                and payload["type"].startswith("trace.")
            ):
                traces.add(payload["type"])
            if kind == "user" and derived_title is None:
                derived_title = derive_title_from_entry_dict(entry)
        raw_entries.append(entry)
    if derived_title is not None and is_untitled_title(str(meta.get("title", ""))):
        meta["title"] = derived_title
    out["sessions"].append(
        (
            sid,
            str(redact_secrets(str(meta.get("title", "")))),
            meta.get("profile"),
            meta.get("model"),
            str(meta.get("cwd", "")),
            1 if meta.get("internal") else 0,
            meta.get("swarm_id"),
            meta.get("owner_session_id"),
            str(meta.get("created", "")),
            str(meta.get("updated", "")),
            st.st_mtime_ns,
            st.st_size,
        )
    )
    for entry in raw_entries:
        _ingest_entry(sid, entry, meta, traces, out)
    return out


def _ingest_entry(
    sid: str,
    entry: dict[str, Any],
    meta: dict[str, Any],
    traces: set[str],
    out: dict[str, list[tuple[Any, ...]]],
) -> None:
    eid, kind = int(entry.get("id", 0)), str(entry.get("kind", ""))
    created = str(entry.get("created_at", ""))
    raw_p = entry.get("payload") if isinstance(entry.get("payload"), dict) else {}
    p = redact_secrets(raw_p)
    src = p.get("source_entry_ids")
    etype = (
        p.get("type") if kind == "event" and isinstance(p.get("type"), str) else None
    )
    summary = _extract_text(kind, p)
    out["entries"].append(
        (
            sid,
            eid,
            kind,
            entry.get("parent_id"),
            created,
            p.get("surface_op") if isinstance(p.get("surface_op"), str) else None,
            _opt_int(p.get("before_id")),
            _opt_int(p.get("keep_from_id")),
            json.dumps(src) if isinstance(src, list) else None,
            etype,
            json.dumps(p, sort_keys=True),
            summary,
        )
    )
    if summary:
        out["fts"].append((sid, eid, kind, created, summary))
    if etype in _EVENT_SPEC and isinstance(p.get("data"), dict):
        out[etype].append(
            _build_row(sid, eid, created, p["data"], _EVENT_SPEC[etype][1])
        )
    elif kind == "usage" and "trace.llm_call" not in traces:
        u = p.get("usage") if isinstance(p.get("usage"), dict) else {}
        raw_d = u.get("prompt_tokens_details")
        d = raw_d if isinstance(raw_d, dict) else {}
        out["trace.llm_call"].append(
            (
                sid,
                eid,
                created,
                1,
                p.get("model") or meta.get("model"),
                meta.get("profile"),
                _int(u.get("prompt_tokens")),
                _int(
                    d.get("cached_tokens")
                    or u.get("cached_tokens")
                    or u.get("cache_read_input_tokens")
                ),
                _int(
                    d.get("cache_write_tokens")
                    or u.get("cache_write_tokens")
                    or u.get("cache_creation_input_tokens")
                ),
                _int(u.get("completion_tokens")),
                float(u.get("cost") or 0.0),
                0.0,
                None,
                0,
                None,
                0,
                0,
            )
        )
    elif kind == "tool_result" and "trace.tool_call" not in traces:
        st = str(p.get("status", "ok"))
        out["trace.tool_call"].append(
            (
                sid,
                eid,
                created,
                1,
                str(p.get("tool_call_id", "")),
                str(p.get("tool_name", "")),
                st,
                1 if st != "ok" else 0,
                None if st == "ok" else st,
                0.0,
                0,
                0,
                0,
                0,
                None,
            )
        )
    elif kind == "compaction" and "trace.compaction" not in traces:
        out["trace.compaction"].append(
            (
                sid,
                eid,
                created,
                eid,
                _int(p.get("compacted"), len(src) if isinstance(src, list) else 0),
                _int(p.get("keep_from_id")),
                None,
                0,
                0,
            )
        )
    elif kind == "prune" and "trace.prune" not in traces:
        out["trace.prune"].append(
            (
                sid,
                eid,
                created,
                eid,
                _int(p.get("before_id")),
                len(src) if isinstance(src, list) else 0,
            )
        )


def _build_row(
    sid: str,
    eid: int,
    created: str,
    data: dict[str, Any],
    spec: tuple[tuple[str, str, Any], ...],
) -> tuple[Any, ...]:
    vals: list[Any] = [sid, eid, created]
    for key, typ, default in spec:
        v = data.get(key)
        if typ == "int":
            vals.append(_int(v, default))
        elif typ == "eid":
            vals.append(_int(v, eid))
        elif typ == "float":
            vals.append(float(v or 0.0))
        elif typ == "bool":
            vals.append(1 if v else 0)
        elif typ == "str":
            vals.append(str(v if v is not None else default))
        else:
            vals.append(v)
    return tuple(vals)


def _extract_text(kind: str, p: dict[str, Any]) -> str:
    if kind in ("user", "system", "compaction"):
        return str(p.get("content", ""))
    if kind == "assistant" and isinstance(p.get("message"), dict):
        msg = p["message"]
        parts = [str(msg.get("content") or "")]
        for call in msg.get("tool_calls") or ():
            if isinstance(call, dict) and isinstance(call.get("function"), dict):
                parts.append(str(call["function"].get("name", "")))
        return " ".join(part for part in parts if part)
    if kind == "tool_result":
        return f"{p.get('tool_name', '')} {p.get('content', '')}".strip()
    if kind == "event":
        raw = json.dumps(p["data"], sort_keys=True) if p.get("data") else ""
        return f"{p.get('type', '')} {raw}".strip()
    return ""


def _int(value: Any, default: int = 0) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else default


def _opt_int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None

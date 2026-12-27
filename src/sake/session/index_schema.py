"""SQLite schema and additive migrations for the session index."""

from __future__ import annotations

import sqlite3

SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;
PRAGMA temp_store=MEMORY;
CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY, title TEXT NOT NULL, profile TEXT, model TEXT,
    cwd TEXT NOT NULL, internal INTEGER NOT NULL DEFAULT 0, swarm_id TEXT,
    owner_session_id TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
    file_mtime_ns INTEGER NOT NULL, file_size INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS tape_entries (
    session_id TEXT NOT NULL, entry_id INTEGER NOT NULL, kind TEXT NOT NULL,
    parent_id INTEGER, created_at TEXT NOT NULL, surface_op TEXT,
    before_id INTEGER, keep_from_id INTEGER, source_entry_ids_json TEXT,
    event_type TEXT, payload_json TEXT NOT NULL, summary_text TEXT NOT NULL,
    PRIMARY KEY (session_id, entry_id)
);
CREATE VIRTUAL TABLE IF NOT EXISTS tape_fts USING fts5(
    session_id UNINDEXED, entry_id UNINDEXED, kind UNINDEXED,
    created_at UNINDEXED, content, tokenize='unicode61'
);
CREATE TABLE IF NOT EXISTS session_llm_calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL,
    entry_id INTEGER NOT NULL, created_at TEXT NOT NULL, step INTEGER NOT NULL,
    model TEXT, provider TEXT, prompt_tokens INTEGER NOT NULL,
    cached_tokens INTEGER NOT NULL, cache_write_tokens INTEGER NOT NULL,
    completion_tokens INTEGER NOT NULL,
    cost_usd REAL NOT NULL, latency_ms REAL NOT NULL, finish_reason TEXT,
    is_error INTEGER NOT NULL, error_code TEXT, retry_attempt INTEGER NOT NULL,
    retries_exhausted INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS session_tools (
    id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL,
    entry_id INTEGER NOT NULL, created_at TEXT NOT NULL, step INTEGER NOT NULL,
    call_id TEXT NOT NULL, tool_name TEXT NOT NULL, status TEXT NOT NULL,
    is_error INTEGER NOT NULL, error_code TEXT, latency_ms REAL NOT NULL,
    spilled INTEGER NOT NULL, sandbox_denied INTEGER NOT NULL,
    approval_blocked INTEGER NOT NULL, loop_gate INTEGER NOT NULL, args_hash TEXT
);
CREATE TABLE IF NOT EXISTS session_compactions (
    id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL,
    entry_id INTEGER NOT NULL, created_at TEXT NOT NULL,
    target_entry_id INTEGER NOT NULL, compacted INTEGER NOT NULL,
    kept_from INTEGER NOT NULL, compactor TEXT, prefix_reused INTEGER NOT NULL,
    overflow_triggered INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS session_prunes (
    id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL,
    entry_id INTEGER NOT NULL, created_at TEXT NOT NULL,
    target_entry_id INTEGER NOT NULL, before_id INTEGER NOT NULL,
    affected_count INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS session_outcomes (
    id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL,
    entry_id INTEGER NOT NULL, created_at TEXT NOT NULL, outcome TEXT NOT NULL,
    stop_reason TEXT, steps INTEGER NOT NULL, prompt_tokens INTEGER NOT NULL,
    completion_tokens INTEGER NOT NULL, total_cost_usd REAL NOT NULL,
    latency_ms REAL NOT NULL, loop_gate INTEGER NOT NULL,
    goal_round_limit INTEGER NOT NULL, judge_rejected INTEGER NOT NULL,
    verification_failed INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_tape_sess ON tape_entries(session_id, entry_id);
CREATE INDEX IF NOT EXISTS idx_llm_sess ON session_llm_calls(session_id);
CREATE INDEX IF NOT EXISTS idx_tools_sess ON session_tools(session_id, tool_name);
CREATE INDEX IF NOT EXISTS idx_comp_sess ON session_compactions(session_id);
CREATE INDEX IF NOT EXISTS idx_out_sess ON session_outcomes(session_id);
"""


_ADDED_COLUMNS: tuple[tuple[str, str, str], ...] = (
    ("session_llm_calls", "cache_write_tokens", "INTEGER NOT NULL DEFAULT 0"),
)


def ensure_added_columns(conn: sqlite3.Connection) -> None:
    """Add migration columns missing from older index databases (idempotent)."""
    for table, column, decl in _ADDED_COLUMNS:
        cols = {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}
        if column in cols:
            continue
        try:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {decl}")
        except sqlite3.OperationalError as exc:
            if "duplicate column" not in str(exc):
                raise
    conn.commit()

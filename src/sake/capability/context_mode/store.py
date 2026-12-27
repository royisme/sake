"""SQLite FTS5 dual-index store for context-mode sources."""

from __future__ import annotations

import asyncio
import hashlib
import os
import sqlite3
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from pathlib import Path
from typing import Any, Literal, TypeVar

from sake import config
from sake.capability.context_mode.chunker import chunk_text
from sake.capability.context_mode.schema import CONTEXT_SCHEMA
from sake.capability.context_mode.search import (
    build_fts_query,
    clip_snippet,
    extract_short_tokens,
    fuse_rrf,
)
from sake.capability.context_mode.types import ContextStats, IndexedSource, SearchHit
from sake.redact import redact_text

T = TypeVar("T")

_SCOPE_WHERE: dict[str, str] = {"session": "s.session_id = ?", "project": "1 = 1"}
_MAX_LABEL_CHARS = 120
_MAX_SEARCH_CANDIDATES = 200
_MAX_SHORT_TOKENS = 6


def sanitize_label(label: str) -> str:
    """Redact secrets and clamp a source label to a safe single-line bound."""
    clean = " ".join(redact_text(label).split())
    if len(clean) <= _MAX_LABEL_CHARS:
        return clean or "untitled"
    return clean[: _MAX_LABEL_CHARS - 1] + "…"


def _check_no_symlink_components(base: Path, leaf: Path) -> None:
    rel_parts = leaf.relative_to(base).parts
    cur = base
    for part in rel_parts:
        cur = cur / part
        if cur.is_symlink():
            raise ValueError(f"context-mode path component is a symlink: {cur}")


def context_db_path(workspace: Path) -> Path:
    """Return the per-workspace context DB path, creating its directory."""
    real = os.path.realpath(workspace)
    digest = hashlib.sha256(real.encode("utf-8")).hexdigest()[:16]
    project_root = config.project_dir(workspace)
    directory = project_root / "context_mode" / digest
    if project_root.is_symlink():
        raise ValueError(f"context-mode project dir is a symlink: {project_root}")
    _check_no_symlink_components(project_root, directory)
    directory.mkdir(parents=True, exist_ok=True)
    _check_no_symlink_components(project_root, directory)
    if os.name == "posix":
        directory.chmod(0o700)
    path = directory / "context.db"
    if path.is_symlink():
        raise ValueError(f"context-mode database path is a symlink: {path}")
    if not path.exists():
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        os.close(fd)
    return path


def probe_fts5() -> tuple[bool, str | None]:
    """Check the running sqlite3 supports both FTS5 tokenizers."""
    try:
        connection = sqlite3.connect(":memory:")
        try:
            connection.execute(
                "CREATE VIRTUAL TABLE probe_porter USING fts5(x,"
                " tokenize='porter unicode61')"
            )
            connection.execute(
                "CREATE VIRTUAL TABLE probe_trigram USING fts5(x, tokenize='trigram')"
            )
        finally:
            connection.close()
    except sqlite3.Error as exc:
        return False, f"{type(exc).__name__}: {exc}"
    return True, None


class ContextStore:
    """Single-thread executor-owned SQLite store for context sources."""

    def __init__(self, workspace: Path, db_path: Path | None = None) -> None:
        self.workspace = Path(workspace)
        self.db_path = db_path or context_db_path(self.workspace)
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="sake-ctxdb"
        )
        self._conn: sqlite3.Connection | None = None
        self._closed = False

    async def init(self) -> None:
        """Open the connection and schema on the owning thread."""
        conn = await self._run(self._connect)
        if conn is not None:
            self._conn = conn

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA busy_timeout=5000")
        conn.executescript(CONTEXT_SCHEMA)
        conn.commit()
        if os.name == "posix" and self.db_path.exists():
            self.db_path.chmod(0o600)
        return conn

    async def _run(self, fn: Callable[[], T]) -> T:
        loop = asyncio.get_running_loop()
        result: T = await loop.run_in_executor(self._executor, fn)  # type: ignore[assignment]
        return result

    def _require(self) -> sqlite3.Connection:
        if self._conn is None:
            raise RuntimeError("ContextStore is not initialized")
        return self._conn

    async def index_text(
        self,
        session_id: str,
        label: str,
        tool_name: str,
        text: str,
        *,
        returned_bytes: int = 0,
        is_auto: bool = False,
        returned_bytes_fn: Callable[[str], int] | None = None,
    ) -> IndexedSource:
        """Redact, chunk, and atomically insert one source on the DB thread."""
        created = time.time()
        is_auto_int = 1 if is_auto else 0

        def work() -> IndexedSource:
            actual_returned = returned_bytes
            conn = self._require()
            safe_label = sanitize_label(label)
            redacted = redact_text(text)
            chunks = chunk_text(redacted)
            raw_bytes = len(redacted.encode("utf-8"))
            try:
                cursor = conn.execute(
                    "INSERT INTO sources(public_id, session_id, label, tool_name,"
                    " raw_bytes, returned_bytes, is_auto, created_at)"
                    " VALUES ('', ?, ?, ?, ?, ?, ?, ?)",
                    (
                        session_id,
                        safe_label,
                        tool_name,
                        raw_bytes,
                        returned_bytes,
                        is_auto_int,
                        created,
                    ),
                )
                row_id = int(cursor.lastrowid or 0)
                public_id = f"s{row_id}"
                conn.execute(
                    "UPDATE sources SET public_id = ? WHERE id = ?",
                    (public_id, row_id),
                )
                conn.executemany(
                    "INSERT INTO chunks(source_id, chunk_index, heading, content)"
                    " VALUES (?, ?, ?, ?)",
                    [
                        (row_id, chunk.index, chunk.heading, chunk.content)
                        for chunk in chunks
                    ],
                )
                if returned_bytes_fn is not None:
                    actual_returned = int(returned_bytes_fn(public_id))
                    if actual_returned < 0:
                        raise ValueError("returned_bytes must not be negative")
                    conn.execute(
                        "UPDATE sources SET returned_bytes = ? WHERE id = ?",
                        (actual_returned, row_id),
                    )
                conn.commit()
            except BaseException:
                with suppress(Exception):
                    conn.rollback()
                raise
            return IndexedSource(
                public_id=public_id,
                label=safe_label,
                chunk_count=len(chunks),
                raw_bytes=raw_bytes,
                returned_bytes=actual_returned,
            )

        return await self._run(work)

    async def set_returned_bytes(self, public_id: str, returned_bytes: int) -> None:
        """Record how many bytes were actually returned to the model."""

        def work() -> None:
            conn = self._require()
            conn.execute(
                "UPDATE sources SET returned_bytes = ? WHERE public_id = ?",
                (returned_bytes, public_id),
            )
            conn.commit()

        await self._run(work)

    async def source_session_id(self, public_id: str) -> str | None:
        """Return the owning session for ``public_id``, or ``None`` if absent."""

        def work() -> str | None:
            conn = self._require()
            row = conn.execute(
                "SELECT session_id FROM sources WHERE public_id = ?", (public_id,)
            ).fetchone()
            return str(row[0]) if row is not None else None

        return await self._run(work)

    async def search(
        self,
        queries: Sequence[str],
        *,
        session_id: str,
        scope: Literal["session", "project"] = "session",
        source: str | None = None,
        limit: int = 5,
    ) -> dict[str, list[SearchHit]]:
        """Run scoped BM25 + trigram + instr search, fused per query."""
        bounded_limit = max(1, min(20, limit))
        results: dict[str, list[SearchHit]] = {}
        for query in queries:
            if not query.strip():
                results[query] = []
                continue
            ranked = await self._run(
                lambda q=query: self._search_one(
                    q, session_id, scope, source, bounded_limit
                )
            )
            fused = fuse_rrf(ranked)
            results[query] = await self._materialize(fused[:bounded_limit], query)
        return results

    def _search_one(
        self,
        query: str,
        session_id: str,
        scope: Literal["session", "project"],
        source: str | None,
        limit: int = 5,
    ) -> list[list[int]]:
        conn = self._require()
        where = _SCOPE_WHERE[scope]
        params: list[Any] = [session_id] if scope == "session" else []
        source_sql = ""
        if source:
            source_sql = " AND s.public_id = ?"
            params.append(source)
        cap = min(_MAX_SEARCH_CANDIDATES, max(20, limit * 10))
        fts_query = build_fts_query(query)
        lists: list[list[int]] = []
        if fts_query:
            for table in ("chunks_porter", "chunks_trigram"):
                sql = (
                    f"SELECT c.id FROM {table} AS f"
                    f" JOIN chunks c ON c.id = f.rowid"
                    f" JOIN sources s ON s.id = c.source_id"
                    f" WHERE f.{table} MATCH ? AND {where}{source_sql}"
                    f" ORDER BY bm25(f.{table}) LIMIT ?"
                )
                try:
                    rows = conn.execute(sql, [fts_query, *params, cap]).fetchall()
                except sqlite3.OperationalError as exc:
                    msg = str(exc).lower()
                    if "fts5" in msg or "syntax" in msg or "malformed" in msg:
                        rows = []
                    else:
                        raise
                lists.append([int(row[0]) for row in rows])
            for token in extract_short_tokens(query)[:_MAX_SHORT_TOKENS]:
                sql = (
                    "SELECT c.id FROM chunks c JOIN sources s"
                    " ON s.id = c.source_id"
                    f" WHERE instr(lower(c.content), lower(?)) > 0"
                    f" AND {where}{source_sql} LIMIT ?"
                )
                rows = conn.execute(sql, [token, *params, cap]).fetchall()
                lists.append([int(row[0]) for row in rows])
        return lists

    async def _materialize(
        self, fused: list[tuple[int, float]], query: str
    ) -> list[SearchHit]:
        def work() -> list[SearchHit]:
            conn = self._require()
            hits: list[SearchHit] = []
            for chunk_id, score in fused:
                row = conn.execute(
                    "SELECT s.public_id, s.label, c.heading, c.content,"
                    " c.chunk_index FROM chunks c"
                    " JOIN sources s ON s.id = c.source_id WHERE c.id = ?",
                    (chunk_id,),
                ).fetchone()
                if row is None:
                    continue
                public_id, label, heading, content, chunk_index = row
                hits.append(
                    SearchHit(
                        public_id=str(public_id),
                        label=str(label),
                        heading=str(heading),
                        snippet=clip_snippet(str(content), query),
                        chunk_index=int(chunk_index),
                        score=float(score),
                    )
                )
            return hits

        return await self._run(work)

    async def stats(self, session_id: str) -> ContextStats:
        """Return session/project source, chunk, and savings tallies."""

        def work() -> ContextStats:
            conn = self._require()
            row = conn.execute(
                "SELECT"
                " (SELECT COUNT(*) FROM sources WHERE session_id = ?),"
                " (SELECT COUNT(*) FROM chunks c JOIN sources s"
                "   ON s.id = c.source_id WHERE s.session_id = ?),"
                " (SELECT COUNT(*) FROM sources),"
                " (SELECT COUNT(*) FROM chunks),"
                " (SELECT COALESCE(SUM(raw_bytes), 0) FROM sources"
                "   WHERE session_id = ? AND is_auto = 1),"
                " (SELECT COALESCE(SUM(returned_bytes), 0) FROM sources"
                "   WHERE session_id = ? AND is_auto = 1)",
                (session_id, session_id, session_id, session_id),
            ).fetchone()
            if row is None:
                return ContextStats()
            return ContextStats(
                session_sources=int(row[0] or 0),
                session_chunks=int(row[1] or 0),
                project_sources=int(row[2] or 0),
                project_chunks=int(row[3] or 0),
                auto_raw_bytes=int(row[4] or 0),
                returned_bytes=int(row[5] or 0),
            )

        return await self._run(work)

    async def purge(
        self,
        session_id: str,
        *,
        scope: Literal["source", "session", "project"] = "session",
        source: str | None = None,
    ) -> int:
        """Delete sources by source id, session, or whole project."""
        if scope == "source" and not source:
            raise ValueError("ctx_purge scope='source' requires source")

        def work() -> int:
            conn = self._require()
            if scope == "project":
                count_row = conn.execute("SELECT COUNT(*) FROM sources").fetchone()
                conn.execute("DELETE FROM sources")
            elif scope == "source":
                count_row = conn.execute(
                    "SELECT COUNT(*) FROM sources WHERE public_id = ?"
                    " AND session_id = ?",
                    (source, session_id),
                ).fetchone()
                conn.execute(
                    "DELETE FROM sources WHERE public_id = ? AND session_id = ?",
                    (source, session_id),
                )
            else:
                count_row = conn.execute(
                    "SELECT COUNT(*) FROM sources WHERE session_id = ?",
                    (session_id,),
                ).fetchone()
                conn.execute("DELETE FROM sources WHERE session_id = ?", (session_id,))
            conn.commit()
            return int(count_row[0]) if count_row else 0

        return await self._run(work)

    async def aclose(self) -> None:
        """Close the connection on its thread and shut the executor down."""
        if self._closed:
            return
        self._closed = True

        def close() -> None:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

        with suppress(RuntimeError):
            await self._run(close)
        self._executor.shutdown(wait=True, cancel_futures=False)

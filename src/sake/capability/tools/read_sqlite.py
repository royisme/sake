"""Read-only SQLite database inspector and paginated SQL query runner for `read`."""

from __future__ import annotations

import itertools
import re
import sqlite3
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, quote, urlencode

from sake.agent.tools.types import ToolExecutionError, ToolOutput
from sake.capability.tools.utils import cap_text

SQLITE_HEADER = b"SQLite format 3\x00"
SQLITE_EXTENSIONS = (".sqlite", ".sqlite3", ".db", ".db3")
DEFAULT_SQLITE_LIMIT = 20
MAX_SQLITE_LIMIT = 500
MAX_RAW_QUERY_ROWS = 1000
DEFAULT_SCHEMA_SAMPLES = 5
MAX_COLUMN_WIDTH = 40

_FORBIDDEN_WHERE_RE = re.compile(
    r"(--|/\*|\*/|;|\b(?:UNION|ATTACH|DETACH|PRAGMA|LIMIT|OFFSET|DROP|DELETE|UPDATE|INSERT|ALTER|CREATE|REPLACE)\b)",
    re.IGNORECASE,
)
_TABLE_QUERY_KEYS = frozenset({"limit", "offset", "order", "where"})
_RAW_QUERY_KEYS = frozenset({"q", "limit", "offset"})


def is_sqlite_file(path: Path) -> bool:
    """Return True when ``path`` has a SQLite suffix and valid magic header."""
    if path.suffix.lower() not in SQLITE_EXTENSIONS or not path.is_file():
        return False
    try:
        with path.open("rb") as fh:
            return fh.read(len(SQLITE_HEADER)) == SQLITE_HEADER
    except OSError:
        return False


def _open_readonly(path: Path) -> sqlite3.Connection:
    uri = f"file:{quote(str(path.resolve()))}?mode=ro"
    try:
        conn = sqlite3.connect(uri, uri=True, timeout=3.0)
        conn.execute("PRAGMA query_only = ON")
        conn.execute("PRAGMA busy_timeout = 3000")
        return conn
    except sqlite3.Error as exc:
        raise ToolExecutionError(f"cannot open SQLite database {path}: {exc}") from exc


def _quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _parse_int(raw: str | None, name: str, *, default: int, minimum: int) -> int:
    if raw is None or raw == "":
        return default
    try:
        val = int(raw)
    except ValueError as exc:
        raise ToolExecutionError(f"invalid integer for '{name}': {raw}") from exc
    if val < minimum:
        raise ToolExecutionError(f"'{name}' must be >= {minimum}, got {val}")
    return val


def _format_cell(value: Any) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, bytes):
        return f"<blob {len(value)}B>"
    text = str(value).replace("\r", " ").replace("\n", " ")
    if len(text) > MAX_COLUMN_WIDTH:
        return f"{text[: MAX_COLUMN_WIDTH - 1]}…"
    return text


def _render_table(columns: list[str], rows: list[tuple[Any, ...]]) -> str:
    if not columns:
        return "(no columns)"
    formatted = [[_format_cell(cell) for cell in row] for row in rows]
    widths = [
        min(
            MAX_COLUMN_WIDTH,
            max([len(col), *(len(r[i]) for r in formatted)]),
        )
        for i, col in enumerate(columns)
    ]
    header = " | ".join(col.ljust(widths[i]) for i, col in enumerate(columns))
    sep = "-+-".join("-" * w for w in widths)
    body = [
        " | ".join(row[i].ljust(widths[i]) for i in range(len(columns)))
        for row in formatted
    ]
    return "\n".join([header, sep, *body]) if body else f"{header}\n{sep}\n(0 rows)"


def _list_tables(conn: sqlite3.Connection) -> str:
    cur = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' "
        "AND name NOT LIKE 'sqlite_%' ORDER BY name LIMIT ?",
        (MAX_SQLITE_LIMIT,),
    )
    names = [row[0] for row in cur.fetchall()]
    rows: list[tuple[Any, ...]] = []
    for name in names:
        count = conn.execute(f"SELECT COUNT(*) FROM {_quote_ident(name)}").fetchone()[0]
        rows.append((name, count))
    return _render_table(["table", "rows"], rows)


def _table_columns(conn: sqlite3.Connection, table: str) -> list[tuple[str, int]]:
    rows = conn.execute(f"PRAGMA table_info({_quote_ident(table)})").fetchall()
    if not rows:
        raise ToolExecutionError(f"SQLite table not found: {table}")
    return [(row[1], int(row[5])) for row in rows]


def _read_schema(conn: sqlite3.Connection, table: str) -> str:
    _table_columns(conn, table)
    ddl_row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (table,)
    ).fetchone()
    ddl = ddl_row[0] if ddl_row and ddl_row[0] else ""
    cur = conn.execute(
        f"SELECT * FROM {_quote_ident(table)} LIMIT ?", (DEFAULT_SCHEMA_SAMPLES,)
    )
    cols = [d[0] for d in (cur.description or ())]
    sample = _render_table(cols, cur.fetchall())
    return f"{ddl}\n\nSample rows (up to {DEFAULT_SCHEMA_SAMPLES}):\n{sample}"


def _read_row(conn: sqlite3.Connection, table: str, key: str) -> str:
    col_info = _table_columns(conn, table)
    pk_cols = [name for name, pk in col_info if pk > 0]
    lookup_col = _quote_ident(pk_cols[0]) if len(pk_cols) == 1 else "rowid"
    cur = conn.execute(
        f"SELECT * FROM {_quote_ident(table)} WHERE {lookup_col} = ? LIMIT 1", (key,)
    )
    cols = [d[0] for d in (cur.description or ())]
    return _render_table(cols, cur.fetchall())


def _read_table_query(conn: sqlite3.Connection, table: str, query: str) -> str:
    pairs = dict(parse_qsl(query, keep_blank_values=True))
    unknown = sorted(set(pairs) - _TABLE_QUERY_KEYS)
    if unknown:
        raise ToolExecutionError(
            f"unknown SQLite table query parameter(s): {', '.join(unknown)}"
        )
    valid_cols = {name for name, _ in _table_columns(conn, table)}
    limit = min(
        MAX_SQLITE_LIMIT,
        _parse_int(
            pairs.get("limit"), "limit", default=DEFAULT_SQLITE_LIMIT, minimum=1
        ),
    )
    offset = _parse_int(pairs.get("offset"), "offset", default=0, minimum=0)
    sql = f"SELECT * FROM {_quote_ident(table)}"
    if where := (pairs.get("where") or "").strip():
        if _FORBIDDEN_WHERE_RE.search(where):
            raise ToolExecutionError("unsafe SQLite where clause rejected")
        sql += f" WHERE {where}"
    if order := (pairs.get("order") or "").strip():
        parts = order.split(":", 1)
        col = parts[0].strip()
        direction = parts[1].strip().upper() if len(parts) == 2 else "ASC"
        if col not in valid_cols or direction not in ("ASC", "DESC"):
            raise ToolExecutionError(f"invalid order clause: {order}")
        sql += f" ORDER BY {_quote_ident(col)} {direction}"
    sql += " LIMIT ? OFFSET ?"
    cur = conn.execute(sql, (limit + 1, offset))
    cols = [d[0] for d in (cur.description or ())]
    fetched = cur.fetchall()
    has_more = len(fetched) > limit
    rendered = _render_table(cols, fetched[:limit])
    if has_more:
        next_params: list[tuple[str, str]] = []
        if where:
            next_params.append(("where", where))
        if order:
            next_params.append(("order", order))
        next_params.append(("limit", str(limit)))
        next_params.append(("offset", str(offset + limit)))
        rendered += (
            f"\n[more rows available; append ?{urlencode(next_params)} to continue]"
        )
    return rendered


def _read_raw_sql(conn: sqlite3.Connection, query: str) -> str:
    pairs = dict(parse_qsl(query, keep_blank_values=True))
    unknown = sorted(set(pairs) - _RAW_QUERY_KEYS)
    if unknown:
        raise ToolExecutionError(
            f"unknown SQLite query parameter(s): {', '.join(unknown)}"
        )
    sql = (pairs.get("q") or "").strip().rstrip(";")
    if not sql:
        raise ToolExecutionError("SQLite ?q= query must not be empty")
    paged = "limit" in pairs or "offset" in pairs
    limit = min(
        MAX_SQLITE_LIMIT,
        _parse_int(
            pairs.get("limit"), "limit", default=DEFAULT_SQLITE_LIMIT, minimum=1
        ),
    )
    offset = _parse_int(pairs.get("offset"), "offset", default=0, minimum=0)
    try:
        if paged:
            try:
                cur = conn.execute(
                    f"SELECT * FROM ({sql}) LIMIT ? OFFSET ?", (limit + 1, offset)
                )
                cols = [d[0] for d in (cur.description or ())]
                fetched = cur.fetchall()
            except sqlite3.OperationalError:
                cur = conn.execute(sql)
                cols = [d[0] for d in (cur.description or ())]
                fetched = list(itertools.islice(cur, offset, offset + limit + 1))
            has_more = len(fetched) > limit
            rendered = _render_table(cols, fetched[:limit])
            if has_more:
                next_offset = offset + limit
                rendered += (
                    f"\n[more rows available; append ?q={quote(sql, safe=' ')}"
                    f"&limit={limit}&offset={next_offset} to continue]"
                )
            return rendered
        cur = conn.execute(sql)
        cols = [d[0] for d in (cur.description or ())]
        fetched = cur.fetchmany(MAX_RAW_QUERY_ROWS + 1)
        rendered = _render_table(cols, fetched[:MAX_RAW_QUERY_ROWS])
        if len(fetched) > MAX_RAW_QUERY_ROWS:
            rendered += (
                f"\n[capped at {MAX_RAW_QUERY_ROWS} rows; add &limit=&offset= to page]"
            )
        return rendered
    except sqlite3.Error as exc:
        raise ToolExecutionError(f"SQLite query failed: {exc}") from exc


def read_sqlite_selector(
    path: Path,
    *,
    table: str | None = None,
    key: str | None = None,
    query: str | None = None,
    max_bytes: int,
) -> ToolOutput:
    """Dispatch a read-only SQLite selector and return bounded text output."""
    if not is_sqlite_file(path):
        raise ToolExecutionError(f"not a valid SQLite database: {path}")
    conn = _open_readonly(path)
    try:
        if table is None and query:
            text = _read_raw_sql(conn, query)
        elif table is None:
            text = _list_tables(conn)
        elif key is not None:
            if query:
                raise ToolExecutionError(
                    "query parameters are not allowed on row lookups"
                )
            text = _read_row(conn, table, key)
        elif query:
            text = _read_table_query(conn, table, query)
        else:
            text = _read_schema(conn, table)
    finally:
        conn.close()
    clipped, truncated = cap_text(text, max_bytes)
    return ToolOutput(
        content=clipped,
        metadata={
            "path": str(path),
            "table": table,
            "truncated": truncated,
            "bytes": len(clipped.encode("utf-8")),
        },
    )

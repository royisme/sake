"""Selector parsing and dispatch for `read` (images ?q=, JSON jq, SQLite)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from urllib.parse import parse_qsl

from sake.agent.tools.types import ToolExecutionError, ToolOutput
from sake.capability.tools.read_json import (
    is_json_query_params,
    looks_like_json_file,
    read_json_query,
)
from sake.capability.tools.read_sqlite import (
    SQLITE_EXTENSIONS,
    is_sqlite_file,
    read_sqlite_selector,
)
from sake.capability.tools.utils import resolve_path
from sake.provider.media import IMAGE_EXTENSIONS


@dataclass(frozen=True)
class ImageQueryTarget:
    path: Path
    question: str


@dataclass(frozen=True)
class SqliteQueryTarget:
    path: Path
    table: str | None = None
    key: str | None = None
    query: str | None = None


@dataclass(frozen=True)
class JsonQueryTarget:
    path: Path
    query: str


ReadQueryTarget = ImageQueryTarget | SqliteQueryTarget | JsonQueryTarget


def _split_sqlite_suffix(
    raw: str,
) -> tuple[str, str | None, str | None, str | None] | None:
    if "?" in raw:
        path_part, query = raw.split("?", 1)
    else:
        path_part, query = raw, None
    lower = path_part.lower()
    for ext in SQLITE_EXTENSIONS:
        idx = lower.find(ext)
        while idx != -1:
            end = idx + len(ext)
            rest = path_part[end:]
            if rest == "" or rest[0] == ":":
                base = path_part[:end]
                if not rest:
                    return base, None, None, query
                tail = rest[1:]
                if ":" in tail:
                    table, key = tail.split(":", 1)
                    return base, table or None, key, query
                return base, tail or None, None, query
            idx = lower.find(ext, end)
    return None


def strip_read_selector(raw_path: str, *, root: Path | None = None) -> str:
    """Return the underlying filesystem path with `?q=` or SQLite `:table` stripped."""
    if root is not None and Path(resolve_path(root, raw_path)).exists():
        return raw_path
    sqlite_parts = _split_sqlite_suffix(raw_path)
    if sqlite_parts is not None:
        return sqlite_parts[0]
    if "?" in raw_path:
        base, query = raw_path.split("?", 1)
        if Path(base).suffix.lower() in IMAGE_EXTENSIONS or is_json_query_params(query):
            return base
    return raw_path


def resolve_read_query(raw_path: str) -> ReadQueryTarget | None:
    """Resolve ``raw_path`` into a structured query target, preferring literal paths."""
    literal = Path(raw_path)
    if literal.exists():
        if is_sqlite_file(literal):
            return SqliteQueryTarget(path=literal)
        return None

    if "?" in raw_path:
        base_str, query = raw_path.split("?", 1)
        base = Path(base_str)
        if base.suffix.lower() in IMAGE_EXTENSIONS and base.is_file():
            params = dict(parse_qsl(query, keep_blank_values=True))
            question = (params.get("q") or "").strip()
            if not question:
                raise ToolExecutionError("image ?q= question must not be empty")
            return ImageQueryTarget(path=base, question=question)

    sqlite_parts = _split_sqlite_suffix(raw_path)
    if sqlite_parts is not None:
        base_str, table, key, query = sqlite_parts
        base = Path(base_str)
        if base.is_file() and is_sqlite_file(base):
            return SqliteQueryTarget(path=base, table=table, key=key, query=query)

    if "?" in raw_path:
        base_str, query = raw_path.split("?", 1)
        base = Path(base_str)
        if (
            base.is_file()
            and is_json_query_params(query)
            and looks_like_json_file(base)
        ):
            return JsonQueryTarget(path=base, query=query)

    return None


def execute_structured_query(
    target: SqliteQueryTarget | JsonQueryTarget, *, max_bytes: int
) -> ToolOutput:
    """Run a resolved SQLite or JSON query target."""
    if isinstance(target, SqliteQueryTarget):
        return read_sqlite_selector(
            target.path,
            table=target.table,
            key=target.key,
            query=target.query,
            max_bytes=max_bytes,
        )
    return read_json_query(target.path, target.query, max_bytes=max_bytes)

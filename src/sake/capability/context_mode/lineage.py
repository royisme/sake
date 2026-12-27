"""Session-local provenance for auto-indexed context-mode sources."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

OFF_LINEAGE_MARKER = "[off-lineage: superseded by /undo]"


@dataclass(frozen=True)
class LineageIndex:
    """Auto-source provenance folded from a tape."""

    active: dict[str, str | None]
    off_lineage: frozenset[str]
    origins: dict[str, str | None]


def _entry_parts(entry: Any) -> tuple[str, dict[str, Any]]:
    kind = str(getattr(entry, "kind_value", getattr(entry, "kind", "")))
    payload = getattr(entry, "payload", None)
    return kind, payload if isinstance(payload, dict) else {}


def _source_origin(entry: Any) -> tuple[str, str | None] | None:
    kind, payload = _entry_parts(entry)
    if kind != "tool_result":
        return None
    metadata = payload.get("metadata")
    if not isinstance(metadata, dict):
        return None
    context_mode = metadata.get("context_mode")
    if isinstance(context_mode, dict):
        source = context_mode.get("source_id") or context_mode.get("source")
        if isinstance(source, str) and source:
            origin = context_mode.get("session_id") or context_mode.get(
                "origin_session_id"
            )
            return source, origin if isinstance(origin, str) and origin else None
        return None
    # Tapes written before ctx_index carried context_mode: recover the
    # manual source from its public_id so /undo marking still applies.
    if payload.get("tool_name") == "ctx_index":
        source = metadata.get("public_id")
        if isinstance(source, str) and source:
            return source, None
    return None


def fold_lineage(tape: Any) -> LineageIndex:
    """Fold active-lineage origins and off-lineage sources from ``tape``."""
    if tape is None:
        return LineageIndex(active={}, off_lineage=frozenset(), origins={})
    lineage_fn = getattr(tape, "lineage", None)
    raw_active: Any = lineage_fn() if callable(lineage_fn) else []
    active_entries: list[Any] = (
        list(raw_active) if isinstance(raw_active, Iterable) else []
    )
    entries_attr = getattr(tape, "entries", None)
    raw_all: Any = entries_attr() if callable(entries_attr) else entries_attr
    all_entries: list[Any] = (
        list(raw_all) if isinstance(raw_all, Iterable) else active_entries
    )
    active: dict[str, str | None] = {}
    for entry in active_entries:
        found = _source_origin(entry)
        if found is not None:
            active[found[0]] = found[1]
    origins: dict[str, str | None] = {}
    for entry in all_entries:
        found = _source_origin(entry)
        if found is not None:
            origins.setdefault(found[0], found[1])
            if found[0] not in origins or origins[found[0]] is None:
                origins[found[0]] = found[1]
    for source, origin in active.items():
        origins[source] = origin
    return LineageIndex(
        active=active,
        off_lineage=frozenset(origins) - frozenset(active),
        origins=origins,
    )


def diagnose_missing(
    source: str,
    index: LineageIndex,
    *,
    current_session_id: str,
    store_session_id: str | None,
) -> str | None:
    """Explain a zero-hit session-scoped source lookup, when provable."""
    if store_session_id == current_session_id and source not in index.off_lineage:
        return None
    if source not in index.origins:
        return (
            f"Source {source} cannot be confirmed in this session lineage "
            "(not recorded on tape; it may come from a manual ctx_index, "
            "a script, or an external string). Re-index the content here "
            "or reference a source produced in this session."
        )
    origin = index.origins.get(source) or store_session_id
    if origin is not None and origin != current_session_id:
        return (
            f"Source {source} belongs to parent session {origin} "
            f"(current session: {current_session_id}); session-scoped "
            "search does not cross sessions. Re-index the content in "
            'this session, or use scope="project" if trusted.'
        )
    if store_session_id is None:
        return (
            f"Source {source} is recorded in this session lineage but "
            "has been purged from the context store (for example by "
            "ctx_purge or /context-mode purge). Re-index the content "
            "to search it again."
        )
    return None

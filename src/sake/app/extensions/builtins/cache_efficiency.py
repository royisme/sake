"""Built-in extension: prompt-cache efficiency accounting over the tape.

Read-only. On every ``loop.finish`` it folds new tape ``USAGE`` entries into
per-session aggregates persisted under the extension storage dir, so
``/cache`` can report token-weighted hit ratios, coverage, and savings.
The arithmetic lives in ``cache_efficiency_core``; this module owns the
persisted state and the event hook, and re-exports the core API.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sake.agent.runtime.events import RuntimeEvent
from sake.app.extensions.builtins.cache_efficiency_core import (
    CacheRecord,
    ModelStats,
    _finite_float,
    _fold_stats,
    _price_fold,
    aggregate_records,
    extract_records,
    render_report,
)
from sake.app.extensions.models import ExtensionAPI

__all__ = [
    "STATE_FILENAME",
    "Bucket",
    "CacheRecord",
    "ModelStats",
    "State",
    "aggregate_records",
    "extract_records",
    "fold_entries",
    "load_state",
    "merge_models",
    "render_report",
    "save_state",
    "setup",
]

logger = logging.getLogger(__name__)

STATE_FILENAME = "cache_efficiency.json"
_FOLD_LOCK = threading.Lock()


_INT_STAT_FIELDS = (
    "calls",
    "covered_calls",
    "total_input",
    "cached_read",
    "cache_write",
    "completion_tokens",
    "steady_input",
    "steady_cached",
    "pref_uncached_sum",
)
_FLOAT_STAT_FIELDS = ("cost_usd", "baseline_usd", "pref_latency_ms_sum")


def _valid_stats(raw: Any) -> dict[str, Any] | None:
    """Strictly validate one persisted stats dict; ``None`` means discard."""
    if not isinstance(raw, dict):
        return None
    out: dict[str, Any] = {}
    for key in _INT_STAT_FIELDS:
        value = raw.get(key)
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            return None
        out[key] = value
    for key in _FLOAT_STAT_FIELDS:
        value = _finite_float(raw.get(key))
        if value is None or value < 0:
            return None
        out[key] = value
    if not isinstance(raw.get("has_write_data"), bool):
        return None
    out["has_write_data"] = raw["has_write_data"]
    return out


@dataclass
class Bucket:
    """Per-session fold progress; sessions never overwrite each other."""

    cursor: int = 0
    anchor_id: int | None = None
    records_seen: int = 0
    models: dict[str, ModelStats] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "cursor": self.cursor,
            "anchor_id": self.anchor_id,
            "records_seen": self.records_seen,
            "models": {name: {**s.__dict__} for name, s in self.models.items()},
        }

    @classmethod
    def from_dict(cls, data: Any) -> Bucket | None:
        if not isinstance(data, dict):
            return None
        cursor, seen = data.get("cursor"), data.get("records_seen")
        anchor = data.get("anchor_id")
        if (
            not isinstance(cursor, int)
            or isinstance(cursor, bool)
            or cursor < 0
            or not isinstance(seen, int)
            or isinstance(seen, bool)
            or seen < 0
            or (
                anchor is not None
                and (not isinstance(anchor, int) or isinstance(anchor, bool))
            )
            or not isinstance(data.get("models"), dict)
            or (cursor > 0 and anchor is None)
            or (cursor == 0 and (seen > 0 or data["models"]))
        ):
            return None
        models: dict[str, ModelStats] = {}
        for name, raw in data["models"].items():
            valid = _valid_stats(raw)
            if not isinstance(name, str) or valid is None:
                return None
            models[name] = ModelStats(model=name, **valid)
        return cls(cursor=cursor, anchor_id=anchor, records_seen=seen, models=models)


@dataclass
class State:
    sessions: dict[str, Bucket] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": 2,
            "sessions": {sid: b.to_dict() for sid, b in self.sessions.items()},
        }

    @classmethod
    def from_dict(cls, data: Any) -> State:
        """Anything malformed (including v1 files) resets to an empty state."""
        if not isinstance(data, dict) or data.get("version") != 2:
            return cls()
        raw_sessions = data.get("sessions")
        if not isinstance(raw_sessions, dict):
            return cls()
        sessions: dict[str, Bucket] = {}
        for sid, raw in raw_sessions.items():
            bucket = Bucket.from_dict(raw)
            if not isinstance(sid, str) or bucket is None:
                return cls()
            sessions[sid] = bucket
        return cls(sessions=sessions)


def merge_models(state: State) -> dict[str, ModelStats]:
    """Sum per-session buckets per model (steady sums already exclude each
    session's own first call per model)."""
    merged: dict[str, ModelStats] = {}
    for bucket in state.sessions.values():
        for name, stats in bucket.models.items():
            target = merged.get(name)
            if target is None:
                target = merged[name] = ModelStats(model=name)
            for key in _INT_STAT_FIELDS:
                setattr(target, key, getattr(target, key) + getattr(stats, key))
            for key in _FLOAT_STAT_FIELDS:
                setattr(target, key, getattr(target, key) + getattr(stats, key))
            target.has_write_data = target.has_write_data or stats.has_write_data
    return merged


def load_state(path: Path) -> State:
    try:
        return State.from_dict(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return State()


def fold_entries(state: State, entries: list[Any], *, session_id: str | None) -> State:
    """Advance this session's bucket over the tape; rebuild only that bucket
    when its anchor (entry count + last entry id at the cursor) no longer
    matches, e.g. after rewind/replay rewrote the tape."""
    key = session_id or ""
    records = extract_records(entries)
    bucket = state.sessions.get(key)
    last_id = getattr(entries[-1], "id", None) if entries else None
    if (
        bucket is not None
        and bucket.records_seen > len(records)
        and bucket.anchor_id is not None
        and isinstance(last_id, int)
        and last_id <= bucket.anchor_id
    ):
        # A concurrent fold already persisted progress past this snapshot;
        # folding the older tape would rebuild the bucket backwards.
        return state
    anchor_ok = (
        bucket is not None
        and 0 <= bucket.cursor <= len(entries)
        and bucket.records_seen <= len(records)
        and (
            bucket.cursor == 0
            or (
                bucket.anchor_id is not None
                and getattr(entries[bucket.cursor - 1], "id", None) == bucket.anchor_id
            )
        )
    )
    if not anchor_ok or bucket is None:
        bucket = Bucket()
        state.sessions[key] = bucket
    seen = {name for name, s in bucket.models.items() if s.calls > 0}
    for record in records[bucket.records_seen :]:
        stats = bucket.models.get(record.model)
        if stats is None:
            stats = bucket.models[record.model] = ModelStats(model=record.model)
        first = record.model not in seen
        seen.add(record.model)
        _fold_stats(stats, record, first=first)
        _price_fold(stats, record)
    bucket.cursor = len(entries)
    bucket.anchor_id = getattr(entries[-1], "id", None) if entries else None
    bucket.records_seen = len(records)
    return state


def save_state(path: Path, state: State) -> None:
    """Atomically replace the state file via a unique sibling temp file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(state.to_dict(), handle, indent=1, allow_nan=False)
        with contextlib.suppress(OSError):
            os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def setup(api: ExtensionAPI) -> None:
    """Fold new tape usage into persisted per-model cache aggregates."""
    ctx = api.context

    def on_event(ev: RuntimeEvent) -> None:
        if ev.type != "loop.finish" or not ctx.active:
            return
        try:
            rt = ctx.runtime
            if rt is None:
                return
            entries = rt.record.tape.entries
            session_id = ctx.session_id
            # Private field: the public property mkdirs on the loop thread.
            storage_dir = ctx._storage_dir
        except Exception:
            logger.exception("cache_efficiency snapshot failed")
            return
        try:
            ctx.spawn("fold", _fold(storage_dir, entries, session_id))
        except Exception:
            logger.exception("cache_efficiency spawn failed")

    async def _fold(
        storage_dir: Path, entries: list[Any], session_id: str | None
    ) -> None:
        def work() -> None:
            # Serialize the read-modify-write across sessions in this
            # process; a cancelled spawn's thread may still finish later.
            with _FOLD_LOCK:
                path = storage_dir / STATE_FILENAME
                state = fold_entries(load_state(path), entries, session_id=session_id)
                save_state(path, state)

        try:
            await asyncio.to_thread(work)
        except Exception:
            logger.exception("cache_efficiency fold failed")

    api.on(RuntimeEvent, on_event)

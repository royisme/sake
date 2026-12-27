"""JSONL-backed session tape storage.

Rewrites use atomic replacement; corrupt entry lines are skipped after preserving a
``.corrupt`` copy of the original file.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field, ValidationError

from sake import config
from sake.agent.runtime import InMemoryTape, TapeEntry, TapeEntryKind

SESSION_META_KIND = "SESSION_META"
TAPE_ENTRY_KIND = "TAPE_ENTRY"
DEFAULT_SESSION_TITLE = "New session"
_TITLE_MAX_CHARS = 80


def is_untitled_title(title: str) -> bool:
    """Return True when ``title`` carries no identity beyond the default."""
    return title.strip() in {
        "",
        DEFAULT_SESSION_TITLE,
        f"Fork of {DEFAULT_SESSION_TITLE}",
    }


def _user_text(value: object) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return " ".join(_user_text(item) for item in value)
    if isinstance(value, dict):
        for key in ("text", "content"):
            text = _user_text(value.get(key))
            if text:
                return text
    return ""


def derive_title_from_text(value: object) -> str | None:
    """Derive a one-line session title from a user message body."""
    cleaned = " ".join(_user_text(value).split())
    cleaned = "".join(ch for ch in cleaned if unicodedata.category(ch) != "Cc")
    if not cleaned:
        return None
    if len(cleaned) > _TITLE_MAX_CHARS:
        return cleaned[: _TITLE_MAX_CHARS - 1].rstrip() + "…"
    return cleaned


def _title_from_payload(payload: dict[str, Any]) -> str | None:
    # A ``!`` shell run is recorded as a user entry but says nothing about the goal.
    if payload.get("shell"):
        return None
    return derive_title_from_text(payload.get("content"))


def derive_title_from_entry_dict(entry: object) -> str | None:
    """Derive a session title from a raw tape entry mapping, if it is a user entry."""
    if not isinstance(entry, dict) or entry.get("kind") != TapeEntryKind.USER.value:
        return None
    payload = entry.get("payload")
    if not isinstance(payload, dict):
        return None
    return _title_from_payload(payload)


def derive_session_title(entries: Iterable[TapeEntry]) -> str | None:
    """Derive a session title from the first substantive user entry."""
    for entry in entries:
        if entry.kind_value != TapeEntryKind.USER.value:
            continue
        title = _title_from_payload(entry.payload)
        if title is not None:
            return title
    return None


class SessionMeta(BaseModel):
    """Metadata stored on the first line of a session JSONL file."""

    id: str
    title: str
    profile: str | None = None
    model: str | None = None
    created: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated: datetime = Field(default_factory=lambda: datetime.now(UTC))
    cwd: str
    internal: bool = False
    swarm_id: str | None = None
    owner_session_id: str | None = None


@dataclass(frozen=True)
class SessionRecord:
    """Loaded session metadata plus its writable tape."""

    meta: SessionMeta
    tape: FileTape
    path: Path


class FileTape(InMemoryTape):
    """In-memory tape that writes each mutation to a session JSONL file."""

    def __init__(
        self,
        path: Path,
        meta: SessionMeta,
        entries: list[TapeEntry] | None = None,
        *,
        fsync_on_flush: bool = True,
    ) -> None:
        super().__init__(entries)
        self.path = path
        self.meta = meta
        self._fsync_on_flush = fsync_on_flush

    def append(
        self,
        kind: TapeEntryKind | str,
        payload: dict[str, Any],
        *,
        parent_id: int | None = None,
    ) -> TapeEntry:
        """Append a tape entry and persist it to disk."""
        entry = super().append(kind, payload, parent_id=parent_id)
        self.meta.updated = entry.created_at
        self._append_entry_line(entry)
        if (
            entry.kind_value == TapeEntryKind.USER.value
            and is_untitled_title(self.meta.title)
            and (derived := derive_session_title(self._entries)) is not None
        ):
            if self.meta.title.strip() == f"Fork of {DEFAULT_SESSION_TITLE}":
                derived = derive_title_from_text(f"Fork of {derived}") or derived
            previous_title = self.meta.title
            self.meta.title = derived
            try:
                self.rewrite()
            except Exception:
                self.meta.title = previous_title
                raise
        return entry

    def freeze_memory_directory(self, entry_id: int, directory: str) -> None:
        """Freeze the directory in memory, then rewrite the append-only file once."""
        super().freeze_memory_directory(entry_id, directory)
        self.rewrite()

    def update_meta(self, **changes: Any) -> TapeEntry:
        """Update session metadata and persist an append-only META_UPDATE entry."""
        valid_changes = {
            key: value
            for key, value in changes.items()
            if key in SessionMeta.model_fields and key != "id"
        }
        if not valid_changes:
            return self.append(
                TapeEntryKind.META_UPDATE,
                {"surface_op": "meta", "changes": {}},
            )
        updated_meta = SessionMeta.model_validate(
            {**self.meta.model_dump(), **valid_changes}
        )
        for key in valid_changes:
            setattr(self.meta, key, getattr(updated_meta, key))
        serialized = updated_meta.model_dump(mode="json")
        payload_changes = {key: serialized[key] for key in valid_changes}
        return self.append(
            TapeEntryKind.META_UPDATE,
            {"surface_op": "meta", "changes": payload_changes},
        )

    def truncate_after(self, entry_id: int) -> None:
        """Move active replay leaf to ``entry_id`` via an append-only LEAF entry."""
        resolved = self._resolve_target(entry_id)
        self.append(
            TapeEntryKind.LEAF,
            {"target_id": resolved, "reason": "rewind", "surface_op": "rewind"},
        )

    async def flush(self) -> None:
        """Flush buffered tape writes to disk asynchronously."""
        await asyncio.to_thread(self._flush_sync)

    def _flush_sync(self) -> None:
        if not self.path.exists():
            return
        with self.path.open("a", encoding="utf-8") as handle:
            handle.flush()
            if self._fsync_on_flush:
                os.fsync(handle.fileno())

    def rewrite(self) -> None:
        """Rewrite the session file from current metadata and entries."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lines = [_meta_line(self.meta)]
        lines.extend(_entry_line(entry) for entry in self._entries)
        tmp = self.path.with_suffix(".jsonl.tmp")
        tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        os.replace(tmp, self.path)

    def _append_entry_line(self, entry: TapeEntry) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self.rewrite()
            return
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(_entry_line(entry) + "\n")


class FileTapeStore:
    """Create, load, list, and truncate JSONL session tapes."""

    def __init__(self, sessions_dir: Path | None = None) -> None:
        self.sessions_dir = sessions_dir or (config.config_dir() / "sessions")
        self.sessions_dir.mkdir(parents=True, exist_ok=True)

    def create(
        self,
        *,
        cwd: Path,
        profile: str | None = None,
        model: str | None = None,
        title: str = DEFAULT_SESSION_TITLE,
        session_id: str | None = None,
        entries: list[TapeEntry] | None = None,
        internal: bool = False,
        swarm_id: str | None = None,
        owner_session_id: str | None = None,
    ) -> SessionRecord:
        """Create a new session file, optionally seeded with ``entries``.

        ``entries`` (used by ``/fork``) is deep-copied into the new tape so the
        fork starts from a snapshot of the parent transcript; an omitted/empty
        list creates a fresh empty session.
        """
        meta = SessionMeta(
            id=session_id or new_session_id(),
            title=title,
            profile=profile,
            model=model,
            cwd=str(cwd),
            internal=internal,
            swarm_id=swarm_id,
            owner_session_id=owner_session_id,
        )
        path = self._path_for(meta.id)
        tape = FileTape(path, meta, entries)
        tape.rewrite()
        return SessionRecord(meta=meta, tape=tape, path=path)

    def load(self, session_id: str) -> SessionRecord:
        """Load a session by id."""
        path = self._path_for(session_id)
        if not path.exists():
            msg = f"Unknown session: {session_id}"
            raise FileNotFoundError(msg)
        meta, entries = _read_session_file(path)
        return SessionRecord(meta=meta, tape=FileTape(path, meta, entries), path=path)

    def list(
        self,
        limit: int | None = None,
        *,
        include_internal: bool = False,
    ) -> list[SessionMeta]:
        """List session metadata by newest file mtime first.

        When ``limit`` is set, sort candidate files by ``st_mtime`` descending
        first so only the newest ``limit`` valid files are read. Internal (swarm
        worker) sessions are hidden unless ``include_internal``.
        """
        if limit is not None and limit <= 0:
            return []
        candidates: list[tuple[float, int, str, Path]] = []
        for path in self.sessions_dir.glob("*.jsonl"):
            try:
                st = path.stat()
            except OSError:
                continue
            candidates.append((st.st_mtime, st.st_mtime_ns, path.name, path))
        candidates.sort(reverse=True)
        metas: list[SessionMeta] = []
        for _, _, _, path in candidates:
            try:
                meta, _ = _read_session_file(path, entries=False)
            except (OSError, ValueError, json.JSONDecodeError):
                continue
            if meta.internal and not include_internal:
                continue
            metas.append(meta)
            if limit is not None and len(metas) >= limit:
                break
        return metas

    def newest(self, *, include_internal: bool = False) -> SessionMeta | None:
        """Return the newest session metadata, if any."""
        sessions = self.list(limit=1, include_internal=include_internal)
        return sessions[0] if sessions else None

    def list_sessions(
        self,
        limit: int | None = None,
        *,
        include_internal: bool = False,
    ) -> list[SessionMeta]:
        """Alias of :meth:`list`."""
        return self.list(limit=limit, include_internal=include_internal)

    def _path_for(self, session_id: str) -> Path:
        return self.sessions_dir / f"{session_id}.jsonl"


def new_session_id(now: datetime | None = None) -> str:
    """Return a sortable timestamp-based session id."""
    stamp = (now or datetime.now(UTC)).strftime("%Y%m%d-%H%M%S")
    return f"{stamp}-{uuid4().hex[:4]}"


def _read_session_file(
    path: Path,
    *,
    entries: bool = True,
) -> tuple[SessionMeta, list[TapeEntry]]:
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line]
    if not lines:
        msg = f"Empty session file: {path}"
        raise ValueError(msg)
    try:
        first = json.loads(lines[0])
        if first.get("kind") != SESSION_META_KIND:
            msg = f"Missing session meta: {path}"
            raise ValueError(msg)
        meta = SessionMeta.model_validate(first["meta"])
    except (json.JSONDecodeError, ValidationError) as exc:
        msg = f"Corrupt session meta: {path}"
        raise ValueError(msg) from exc
    if not entries:
        derived_title: str | None = None
        for line in lines[1:]:
            if derived_title is None and '"kind": "user"' in line:
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    data = None
                if isinstance(data, dict) and data.get("kind") == TAPE_ENTRY_KIND:
                    derived_title = derive_title_from_entry_dict(data.get("entry"))
            if '"meta_update"' not in line:
                continue
            try:
                data = json.loads(line)
                if not isinstance(data, dict) or data.get("kind") != TAPE_ENTRY_KIND:
                    continue
                entry = TapeEntry.model_validate(data["entry"])
            except (json.JSONDecodeError, ValidationError, KeyError):
                continue
            if entry.kind == TapeEntryKind.META_UPDATE:
                meta = _apply_meta_update(meta, entry)
        if derived_title is not None and is_untitled_title(meta.title):
            meta.title = derived_title
        return meta, []
    tape_entries = []
    skipped = False
    for line in lines[1:]:
        try:
            data = json.loads(line)
            if data.get("kind") != TAPE_ENTRY_KIND:
                continue
            entry = TapeEntry.model_validate(data["entry"])
            tape_entries.append(entry)
            if entry.kind == TapeEntryKind.META_UPDATE:
                meta = _apply_meta_update(meta, entry)
        except (json.JSONDecodeError, ValidationError):
            skipped = True
    corrupt_path = path.with_suffix(".jsonl.corrupt")
    if skipped and not corrupt_path.exists():
        shutil.copy2(path, corrupt_path)
    return meta, tape_entries


def _apply_meta_update(meta: SessionMeta, entry: TapeEntry) -> SessionMeta:
    changes = entry.payload.get("changes")
    if not isinstance(changes, dict):
        return meta
    allowed = {
        key: value
        for key, value in changes.items()
        if key in SessionMeta.model_fields and key != "id"
    }
    if "updated" not in allowed:
        allowed["updated"] = entry.created_at
    try:
        return SessionMeta.model_validate({**meta.model_dump(), **allowed})
    except ValidationError:
        return meta


def _meta_line(meta: SessionMeta) -> str:
    return json.dumps(
        {"kind": SESSION_META_KIND, "meta": meta.model_dump(mode="json")},
        sort_keys=True,
    )


def _entry_line(entry: TapeEntry) -> str:
    return json.dumps(
        {"kind": TAPE_ENTRY_KIND, "entry": entry.model_dump(mode="json")},
        sort_keys=True,
    )

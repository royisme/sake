"""JSONL-backed session tape storage.

Rewrites use atomic replacement; corrupt entry lines are skipped after preserving a
``.corrupt`` copy of the original file.
"""

import asyncio
import json
import os
import shutil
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
    tape: "FileTape"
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
        title: str = "New session",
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

    def list(self, *, include_internal: bool = False) -> list[SessionMeta]:
        """List session metadata by newest file mtime first.

        Internal (swarm worker) sessions are hidden unless ``include_internal``.
        """
        metas = []
        for path in self.sessions_dir.glob("*.jsonl"):
            try:
                meta, _ = _read_session_file(path, entries=False)
            except (OSError, ValueError, json.JSONDecodeError):
                continue
            if meta.internal and not include_internal:
                continue
            metas.append((path.stat().st_mtime, meta))
        newest_first = sorted(metas, key=lambda item: item[0], reverse=True)
        return [meta for _, meta in newest_first]

    def newest(self, *, include_internal: bool = False) -> SessionMeta | None:
        """Return the newest session metadata, if any."""
        sessions = self.list(include_internal=include_internal)
        return sessions[0] if sessions else None

    def list_sessions(self, *, include_internal: bool = False) -> list[SessionMeta]:
        """Alias of :meth:`list`."""
        return self.list(include_internal=include_internal)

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
        for line in lines[1:]:
            if '"meta_update"' not in line:
                continue
            try:
                data = json.loads(line)
                if data.get("kind") != TAPE_ENTRY_KIND:
                    continue
                entry = TapeEntry.model_validate(data["entry"])
            except (json.JSONDecodeError, ValidationError):
                continue
            if entry.kind == TapeEntryKind.META_UPDATE:
                meta = _apply_meta_update(meta, entry)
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

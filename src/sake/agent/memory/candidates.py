"""Isolated staging store for background-extracted memory candidates."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel

from sake.agent.memory.gate import (
    MAX_FACT_LEN,
    MAX_LESSON_FILE_BYTES,
    MAX_OBJECTIVE_LEN,
    MAX_SLUG_LEN,
    MAX_TAG_LEN,
    MAX_TAGS,
    content_hash,
    ensure_confined_file,
    sanitize_read_line,
    sanitize_write_lesson,
    scan_and_sanitize,
    validate_run_id,
    validate_slug,
)
from sake.agent.memory.store import (
    FileMemoryStore,
    _atomic_write_text,
    _read_bounded_utf8,
    scoped_file_lock,
)

_ID_NON_ALNUM_RE = re.compile(r"[^A-Za-z0-9_-]+")


class CandidateRecord(BaseModel):
    """Sanitized auto-extracted memory candidate staged outside ``lessons/``."""

    candidate_id: str
    slug: str
    objective: str
    tags: list[str]
    fact: str
    source_session: str
    source_entry_id: int
    content_hash: str
    created_at: str


def make_candidate_id(source_session: str, source_entry_id: int, slug: str) -> str:
    """Return deterministic idempotent candidate ID passing ``validate_slug``."""
    digest = hashlib.sha256(
        f"{source_session}\0{source_entry_id}\0{slug}".encode()
    ).hexdigest()[:12]
    cleaned = _ID_NON_ALNUM_RE.sub("-", slug).strip("-_")
    prefix = cleaned[:40] if cleaned else "c"
    return validate_slug(f"{prefix}-{digest}")


class CandidateStore:
    """Isolated ``<root>/candidates/`` store never scanned by recall indexes."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self._lock = scoped_file_lock(root)

    @property
    def candidates_dir(self) -> Path:
        return self.root / "candidates"

    async def stage(
        self,
        slug: str,
        objective: str,
        fact: str,
        tags: list[str] | None = None,
        *,
        source_session: str,
        source_entry_id: int,
    ) -> tuple[Path, bool]:
        """Stage a gated candidate exclusively; return ``(path, created)``."""
        return await asyncio.to_thread(
            self._stage,
            slug,
            objective,
            fact,
            tags or [],
            source_session,
            source_entry_id,
        )

    async def list_candidates(self) -> list[CandidateRecord]:
        """Return sanitized candidates sorted by ``candidate_id``."""
        return await asyncio.to_thread(self._list_candidates)

    async def read_candidate(self, candidate_id: str) -> CandidateRecord | None:
        """Read and sanitize a single candidate, or return ``None``."""
        return await asyncio.to_thread(self._read_candidate, candidate_id)

    async def adopt(
        self,
        candidate_id: str,
        target_store: FileMemoryStore,
        *,
        overwrite: bool = False,
    ) -> tuple[Path, bool]:
        """Adopt candidate into ``target_store`` with ``source='auto'``."""
        record = await self.read_candidate(candidate_id)
        if record is None:
            raise FileNotFoundError(f"candidate not found: {candidate_id}")
        if overwrite:
            lesson_path, created = await target_store.upsert(
                record.slug, record.objective, record.fact, record.tags, source="auto"
            )
        else:
            lesson_path = await target_store.promote(
                record.slug, record.objective, record.fact, record.tags, source="auto"
            )
            created = True
        await self.discard(candidate_id)
        return lesson_path, created

    async def discard(self, candidate_id: str) -> bool:
        """Delete a candidate file; return whether it existed."""
        return await asyncio.to_thread(self._discard, candidate_id)

    def _stage(
        self,
        slug: str,
        objective: str,
        fact: str,
        tags: list[str],
        source_session: str,
        source_entry_id: int,
    ) -> tuple[Path, bool]:
        if (
            isinstance(source_entry_id, bool)
            or not isinstance(source_entry_id, int)
            or source_entry_id < 0
        ):
            raise ValueError(f"invalid source_entry_id: {source_entry_id!r}")
        clean = sanitize_write_lesson(slug, objective, fact, tags)
        clean_session = sanitize_read_line(validate_run_id(source_session))
        cid = make_candidate_id(clean_session, source_entry_id, clean.slug)
        rendered = (
            "---\n"
            f"candidate_id: {cid}\n"
            f"slug: {clean.slug}\n"
            f"objective: {clean.objective}\n"
            f"tags: {json.dumps(clean.tags)}\n"
            f"source_session: {clean_session}\n"
            f"source_entry_id: {source_entry_id}\n"
            f"created_at: {datetime.now(UTC).isoformat()}\n"
            "---\n\n"
            f"{clean.fact.strip()}\n"
        )
        with self._lock:
            self.candidates_dir.mkdir(parents=True, exist_ok=True)
            ensure_confined_file(self.root, self.candidates_dir)
            path = self.candidates_dir / f"{cid}.md"
            ensure_confined_file(self.root, path)
            if path.exists():
                return path, False
            try:
                _atomic_write_text(path, rendered, exclusive=True)
            except FileExistsError:
                return path, False
            return path, True

    def _list_candidates(self) -> list[CandidateRecord]:
        with self._lock.rlock:
            if self.candidates_dir.is_symlink():
                ensure_confined_file(self.root, self.candidates_dir)
            if not self.candidates_dir.is_dir():
                return []
            records: list[CandidateRecord] = []
            for path in sorted(self.candidates_dir.glob("*.md")):
                if path.is_symlink():
                    continue
                try:
                    clean_id = validate_slug(path.stem)
                    raw_text, _ = _read_bounded_utf8(path, MAX_LESSON_FILE_BYTES)
                except (ValueError, FileNotFoundError):
                    continue
                records.append(_parse_candidate(raw_text, clean_id))
            records.sort(key=lambda rec: rec.candidate_id)
            return records

    def _read_candidate(self, candidate_id: str) -> CandidateRecord | None:
        clean_id = validate_slug(candidate_id)
        with self._lock.rlock:
            path = self.candidates_dir / f"{clean_id}.md"
            ensure_confined_file(self.root, path)
            if not path.is_file():
                return None
            try:
                raw_text, _ = _read_bounded_utf8(path, MAX_LESSON_FILE_BYTES)
            except FileNotFoundError:
                return None
            return _parse_candidate(raw_text, clean_id)

    def _discard(self, candidate_id: str) -> bool:
        clean_id = validate_slug(candidate_id)
        with self._lock:
            path = self.candidates_dir / f"{clean_id}.md"
            ensure_confined_file(self.root, path)
            try:
                path.unlink()
            except FileNotFoundError:
                return False
            return True


def _parse_candidate(raw_text: str, fallback_id: str) -> CandidateRecord:
    meta, body = _split_frontmatter(raw_text)
    cid = sanitize_read_line(meta.get("candidate_id", ""))[:MAX_SLUG_LEN] or fallback_id
    slug = sanitize_read_line(meta.get("slug", ""))[:MAX_SLUG_LEN] or fallback_id
    objective = scan_and_sanitize(meta.get("objective", ""), multiline=False)[
        0
    ].strip()[:MAX_OBJECTIVE_LEN]
    tags = _parse_tags(meta.get("tags", "[]"))
    fact = scan_and_sanitize(body.strip(), multiline=True)[0].strip()[:MAX_FACT_LEN]
    source_session = sanitize_read_line(meta.get("source_session", ""))
    try:
        source_entry_id = int(meta.get("source_entry_id", "0"))
    except ValueError:
        source_entry_id = 0
    created_at = sanitize_read_line(meta.get("created_at", ""))
    return CandidateRecord(
        candidate_id=cid,
        slug=slug,
        objective=objective,
        tags=tags,
        fact=fact,
        source_session=source_session,
        source_entry_id=source_entry_id,
        content_hash=content_hash(json.dumps([slug, objective, tags, fact])),
        created_at=created_at,
    )


def _split_frontmatter(raw_text: str) -> tuple[dict[str, str], str]:
    normalized = raw_text.replace("\r\n", "\n")
    if not normalized.startswith("---\n"):
        return {}, normalized
    parts = normalized.split("---\n", 2)
    if len(parts) < 3:
        return {}, normalized
    meta: dict[str, str] = {}
    for line in parts[1].splitlines():
        key, sep, value = line.partition(": ")
        if sep:
            meta[key] = value
    return meta, parts[2]


def _parse_tags(raw: str) -> list[str]:
    try:
        loaded = json.loads(raw)
    except json.JSONDecodeError:
        return []
    if not isinstance(loaded, list):
        return []
    out: list[str] = []
    for item in loaded[:MAX_TAGS]:
        if cleaned := scan_and_sanitize(str(item), multiline=False)[0].strip()[
            :MAX_TAG_LEN
        ]:
            out.append(cleaned)
    return out

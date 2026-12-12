"""File-backed memory store: short-term jsonl journal + long-term md lessons.

Layout under ``root`` (typically ``~/.sake/projects/<enc>/memory``)::

    runs/<run_id>.jsonl   # short-term, one MemoryEntry per line
    lessons/<slug>.md     # long-term, frontmatter + one fact
    MEMORY.md             # human-readable index of lessons
"""

from __future__ import annotations

import asyncio
import fcntl
import json
import os
import tempfile
import threading
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType

from sake.agent.memory.gate import (
    MAX_FACT_LEN,
    MAX_LESSON_FILE_BYTES,
    MAX_OBJECTIVE_LEN,
    MAX_TAG_LEN,
    MAX_TAGS,
    content_hash,
    ensure_confined_file,
    sanitize_read_line,
    sanitize_write_journal,
    sanitize_write_lesson,
    scan_and_sanitize,
    validate_slug,
    validate_source,
)
from sake.agent.memory.index import parse_lesson
from sake.agent.memory.types import AuditFinding, LessonRecord, MemoryEntry

_validate_slug = validate_slug


class _RootLock:
    """Re-entrant thread lock; entering it also takes a cross-process flock.

    Readers use ``rlock`` only (writes land via atomic replace). Writers enter
    the lock itself so concurrent processes serialize their read-modify-write.
    ponytail: POSIX flock only, no Windows support.
    """

    def __init__(self, root: Path) -> None:
        self.rlock = threading.RLock()
        self._path = root / ".memory.lock"
        self._depth = 0
        self._fd = -1

    def __enter__(self) -> None:
        self.rlock.acquire()
        try:
            if self._depth == 0:
                self._path.parent.mkdir(parents=True, exist_ok=True)
                fd = os.open(self._path, os.O_CREAT | os.O_RDWR, 0o600)
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX)
                except BaseException:
                    os.close(fd)
                    raise
                self._fd = fd
        except BaseException:
            self.rlock.release()
            raise
        self._depth += 1

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self._depth -= 1
        if self._depth == 0:
            fcntl.flock(self._fd, fcntl.LOCK_UN)
            os.close(self._fd)
            self._fd = -1
        self.rlock.release()


_LOCKS_GUARD = threading.Lock()
_LOCKS: dict[Path, _RootLock] = {}


def _lock_for(root: Path) -> _RootLock:
    key = root.resolve()
    with _LOCKS_GUARD:
        lock = _LOCKS.get(key)
        if lock is None:
            lock = _RootLock(key)
            _LOCKS[key] = lock
        return lock


scoped_file_lock = _lock_for


def _atomic_write_text(path: Path, content: str, *, exclusive: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
        if exclusive:
            os.link(tmp_path, path)
            tmp_path.unlink()
        else:
            os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _read_bounded_utf8(path: Path, max_bytes: int) -> tuple[str, bool]:
    with path.open("rb") as fh:
        raw = fh.read(max_bytes + 1)
    truncated = len(raw) > max_bytes
    if truncated:
        raw = raw[:max_bytes]
    return raw.decode("utf-8", errors="ignore" if truncated else "replace"), truncated


class FileMemoryStore:
    """Append-only short-term journal and curated long-term lessons."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self._lock = _lock_for(root)

    @property
    def runs_dir(self) -> Path:
        return self.root / "runs"

    @property
    def lessons_dir(self) -> Path:
        return self.root / "lessons"

    @property
    def index_path(self) -> Path:
        return self.root / "MEMORY.md"

    async def record(self, entry: MemoryEntry) -> None:
        """Append one short-term entry to ``runs/<run_id>.jsonl``."""
        await asyncio.to_thread(self._record, entry)

    async def promote(
        self,
        slug: str,
        objective: str,
        fact: str,
        tags: list[str] | None = None,
        *,
        source: str | None = None,
    ) -> Path:
        """Write a long-term lesson and update the index; refuse an existing slug."""
        return await asyncio.to_thread(
            self._promote, slug, objective, fact, tags or [], source=source
        )

    async def upsert(
        self,
        slug: str,
        objective: str,
        fact: str,
        tags: list[str] | None = None,
        *,
        source: str | None = None,
    ) -> tuple[Path, bool]:
        """Create or overwrite a lesson, rebuild the index; return (path, created)."""
        return await asyncio.to_thread(
            self._upsert, slug, objective, fact, tags or [], source=source
        )

    async def forget(self, slug: str) -> bool:
        """Delete a lesson and rebuild the index; return whether it existed."""
        return await asyncio.to_thread(self._forget, slug)

    async def read_lesson(self, slug: str) -> LessonRecord | None:
        """Read and sanitize a single long-term lesson, or return ``None``."""
        return await asyncio.to_thread(self._read_lesson, slug)

    async def list_lessons(self) -> list[dict[str, str]]:
        """Return frontmatter summaries (slug, objective, tags) sorted by slug."""
        return await asyncio.to_thread(self._lesson_summaries)

    async def rebuild_index(self) -> None:
        """Rewrite ``MEMORY.md`` from the lessons directory."""
        await asyncio.to_thread(self._write_index)

    async def index_excerpt(self, *, max_lines: int = 40, max_chars: int = 1500) -> str:
        """Return a bounded ``MEMORY.md`` directory listing; empty when no lessons."""
        return await asyncio.to_thread(self._index_excerpt, max_lines, max_chars)

    async def audit(self, *, fix: bool = False) -> list[AuditFinding]:
        """Scan stored lessons for gate violations and optionally rewrite them."""
        return await asyncio.to_thread(self._audit, fix)

    def _record(self, entry: MemoryEntry) -> None:
        clean = sanitize_write_journal(entry)
        with self._lock:
            self.runs_dir.mkdir(parents=True, exist_ok=True)
            ensure_confined_file(self.root, self.runs_dir)
            path = self.runs_dir / f"{clean.run_id}.jsonl"
            ensure_confined_file(self.root, path)
            with path.open("a", encoding="utf-8") as fh:
                fh.write(clean.model_dump_json() + "\n")

    def _persist_lesson(
        self,
        slug: str,
        objective: str,
        fact: str,
        tags: list[str],
        *,
        exclusive: bool,
        source: str | None = None,
    ) -> tuple[Path, bool]:
        clean = sanitize_write_lesson(slug, objective, fact, tags)
        clean_source = validate_source(source)
        with self._lock:
            self.lessons_dir.mkdir(parents=True, exist_ok=True)
            ensure_confined_file(self.root, self.lessons_dir)
            path = self.lessons_dir / f"{clean.slug}.md"
            ensure_confined_file(self.root, path)
            created = not path.exists()
            if exclusive and not created:
                msg = f"lesson already exists: {clean.slug}"
                raise FileExistsError(msg)
            self._write_lesson(
                path,
                clean.slug,
                clean.objective,
                clean.fact,
                clean.tags,
                exclusive=exclusive,
                source=clean_source,
            )
            self._write_index()
            return path, created

    def _promote(
        self,
        slug: str,
        objective: str,
        fact: str,
        tags: list[str],
        *,
        source: str | None = None,
    ) -> Path:
        return self._persist_lesson(
            slug, objective, fact, tags, exclusive=True, source=source
        )[0]

    def _upsert(
        self,
        slug: str,
        objective: str,
        fact: str,
        tags: list[str],
        *,
        source: str | None = None,
    ) -> tuple[Path, bool]:
        return self._persist_lesson(
            slug, objective, fact, tags, exclusive=False, source=source
        )

    def _forget(self, slug: str) -> bool:
        clean_slug = validate_slug(slug)
        with self._lock:
            path = self.lessons_dir / f"{clean_slug}.md"
            ensure_confined_file(self.root, path)
            if not path.exists():
                return False
            path.unlink()
            self._write_index()
            return True

    def _read_lesson(self, slug: str) -> LessonRecord | None:
        clean_slug = validate_slug(slug)
        with self._lock.rlock:
            path = self.lessons_dir / f"{clean_slug}.md"
            ensure_confined_file(self.root, path)
            if not path.is_file():
                return None
            raw_text, truncated = _read_bounded_utf8(path, MAX_LESSON_FILE_BYTES)
            normalized = raw_text.replace("\r\n", "\n")
            objective, tags, fact, findings = _sanitize_parsed_lesson(
                normalized, truncated=truncated
            )
            bounded_tags = [tag[:MAX_TAG_LEN] for tag in tags[:MAX_TAGS] if tag]
            semantic = (clean_slug, objective[:MAX_OBJECTIVE_LEN], bounded_tags)
            return LessonRecord(
                slug=clean_slug,
                objective=objective[:MAX_OBJECTIVE_LEN],
                tags=bounded_tags,
                fact=fact[:MAX_FACT_LEN].strip(),
                content_hash=content_hash(
                    json.dumps([*semantic, fact[:MAX_FACT_LEN].strip()])
                ),
                sanitized=bool(findings),
                findings=findings,
            )

    def _write_lesson(
        self,
        path: Path,
        slug: str,
        objective: str,
        fact: str,
        tags: list[str],
        *,
        exclusive: bool = False,
        source: str | None = None,
    ) -> None:
        created = datetime.now(UTC).isoformat()
        _atomic_write_text(
            path,
            _render_lesson(slug, objective, fact, tags, created, source=source),
            exclusive=exclusive,
        )

    def _lesson_summaries(self) -> list[dict[str, str]]:
        with self._lock.rlock:
            if self.lessons_dir.is_symlink():
                ensure_confined_file(self.root, self.lessons_dir)
            if not self.lessons_dir.is_dir():
                return []
            summaries: list[dict[str, str]] = []
            for path in sorted(self.lessons_dir.glob("*.md")):
                if path.is_symlink():
                    continue
                try:
                    raw_text, _ = _read_bounded_utf8(path, MAX_LESSON_FILE_BYTES)
                except FileNotFoundError:
                    continue
                objective, tags, _ = parse_lesson(raw_text.replace("\r\n", "\n"))
                clean_objective = sanitize_read_line(objective)[:MAX_OBJECTIVE_LEN]
                clean_tags = [
                    clean
                    for tag in tags[:MAX_TAGS]
                    if (clean := sanitize_read_line(tag)[:MAX_TAG_LEN])
                ]
                summaries.append(
                    {
                        "slug": sanitize_read_line(path.stem),
                        "objective": clean_objective,
                        "tags": ", ".join(clean_tags),
                    }
                )
            return summaries

    def _write_index(self) -> None:
        with self._lock:
            self.root.mkdir(parents=True, exist_ok=True)
            ensure_confined_file(self.root, self.index_path)
            lines = [
                f"{_index_line(summary)}\n" for summary in self._lesson_summaries()
            ]
            _atomic_write_text(self.index_path, "".join(lines))

    def _index_excerpt(self, max_lines: int, max_chars: int) -> str:
        with self._lock.rlock:
            lines = [_index_line(summary) for summary in self._lesson_summaries()]
            text = "\n".join(lines[:max_lines])
            if len(text) > max_chars:
                text = text[:max_chars].rsplit("\n", 1)[0]
            return text

    def _audit(self, fix: bool) -> list[AuditFinding]:
        with self._lock:
            if self.lessons_dir.is_symlink():
                ensure_confined_file(self.root, self.lessons_dir)
            if not self.lessons_dir.is_dir():
                return []
            findings: list[AuditFinding] = []
            any_fixed = False
            for path in sorted(self.lessons_dir.glob("*.md")):
                if path.is_symlink():
                    findings.append(
                        AuditFinding(slug=path.stem, issues=["symlink"], fixed=False)
                    )
                    continue
                try:
                    clean_slug = validate_slug(path.stem)
                except ValueError:
                    findings.append(
                        AuditFinding(
                            slug=path.stem, issues=["invalid_slug"], fixed=False
                        )
                    )
                    continue
                raw_text, truncated = _read_bounded_utf8(path, MAX_LESSON_FILE_BYTES)
                normalized = raw_text.replace("\r\n", "\n")
                objective, tags, fact, issues = _sanitize_parsed_lesson(
                    normalized, truncated=truncated
                )
                if not issues:
                    continue
                fixed = False
                if fix:
                    bounded_tags = [tag[:MAX_TAG_LEN] for tag in tags[:MAX_TAGS] if tag]
                    self._write_lesson(
                        path,
                        clean_slug,
                        objective[:MAX_OBJECTIVE_LEN],
                        fact[:MAX_FACT_LEN].strip(),
                        bounded_tags,
                    )
                    fixed = True
                    any_fixed = True
                findings.append(
                    AuditFinding(slug=clean_slug, issues=issues, fixed=fixed)
                )
            if fix and any_fixed:
                self._write_index()
            return findings


def _sanitize_parsed_lesson(
    normalized: str, *, truncated: bool
) -> tuple[str, list[str], str, list[str]]:
    raw_objective, raw_tags, raw_body = parse_lesson(normalized)
    objective, obj_findings = scan_and_sanitize(raw_objective, multiline=False)
    objective = objective.strip()

    clean_tags: list[str] = []
    tag_findings: list[str] = []
    for raw_tag in raw_tags:
        clean_tag, t_findings = scan_and_sanitize(raw_tag, multiline=False)
        clean_tag = clean_tag.strip()
        if clean_tag:
            clean_tags.append(clean_tag)
        tag_findings.extend(t_findings)

    fact, fact_findings = scan_and_sanitize(raw_body.strip(), multiline=True)
    fact = fact.strip()

    issues = list(dict.fromkeys([*obj_findings, *tag_findings, *fact_findings]))
    oversized = (
        truncated
        or len(objective) > MAX_OBJECTIVE_LEN
        or len(clean_tags) > MAX_TAGS
        or any(len(tag) > MAX_TAG_LEN for tag in clean_tags)
        or len(fact) > MAX_FACT_LEN
    )
    if oversized and "oversized" not in issues:
        issues.append("oversized")
    return objective, clean_tags, fact, issues


def _index_line(summary: dict[str, str]) -> str:
    line = f"- [{summary['slug']}](lessons/{summary['slug']}.md)"
    return f"{line} — {summary['objective']}" if summary["objective"] else line


def _render_lesson(
    slug: str,
    objective: str,
    fact: str,
    tags: list[str],
    created_at: str,
    *,
    source: str | None = None,
) -> str:
    source_line = f"source: {source}\n" if source is not None else ""
    return (
        "---\n"
        f"slug: {slug}\n"
        f"objective: {objective}\n"
        f"tags: {json.dumps(tags)}\n"
        f"{source_line}"
        f"created_at: {created_at}\n"
        "---\n\n"
        f"{fact.strip()}\n"
    )

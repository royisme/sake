"""Derived memory index interface and file-backed keyword fallback."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

from sake.agent.memory.types import MemoryEntry

MemoryTier = Literal["long_term", "short_term"]

logger = logging.getLogger(__name__)

_TOKEN = re.compile(r"[a-z0-9]+")
_CJK_RUN = re.compile(r"[\u4e00-\u9fff]+")
_LONG_TERM = 0
_SHORT_TERM = 1


@dataclass(frozen=True)
class MemoryDocument:
    """One source-of-truth memory document prepared for indexing."""

    id: str
    path: str
    tier: MemoryTier
    content: str
    search_text: str


@dataclass(frozen=True)
class MemoryHit:
    """One retrieved memory snippet."""

    path: str
    text: str
    score: float
    tier: MemoryTier


@dataclass(frozen=True)
class MemoryIndexStats:
    """Current derived-index status."""

    backend: str
    indexed: int
    available: bool = True
    error: str | None = None


class MemoryIndex(Protocol):
    """Rebuildable memory index over the file-backed memory corpus."""

    async def reconcile(self) -> MemoryIndexStats:
        """Refresh derived state from memory source files."""
        ...

    async def stats(self) -> MemoryIndexStats:
        """Report index status without rebuilding (cheap; for ``/memory``)."""
        ...

    async def search(
        self, query: str, *, limit: int = 10, include_short_term: bool = True
    ) -> list[MemoryHit]:
        """Return ranked memory hits for ``query``."""
        ...

    def close(self) -> None:
        """Best-effort durability flush / resource release on shutdown.

        The native backends have no guaranteed clean close (zvec's RocksDB
        helper is reaped by the C destructor at process exit, producing a
        harmless ``ESRCH``); this is a durability safety net, not a hard
        release. Defaults to no-op for backends that hold nothing.
        """
        ...


def create_default_memory_index(root: Path) -> MemoryIndex:
    """Prefer zvec locally, while preserving a zero-native-dependency fallback."""
    fallback = KeywordMemoryIndex(root)
    try:
        from sake.agent.memory.zvec_index import ZvecMemoryIndex
    # Import failure is environment-specific.
    except Exception as exc:  # pragma: no cover
        return UnavailableMemoryIndex(fallback, backend="zvec-fts", error=exc)
    primary = ZvecMemoryIndex(root)
    index = FallbackMemoryIndex(primary=primary, fallback=fallback)
    # Durability safety net at exit — see MemoryIndex.close / zvec_index.close.
    # The ESRCH the native zvec destructor may print is harmless (data is safe);
    # this flush is best-effort, swallow any error so it never blocks shutdown.
    import atexit

    atexit.register(_safe_close, index)
    return index


def _safe_close(index: MemoryIndex) -> None:
    with contextlib.suppress(Exception):
        index.close()


class KeywordMemoryIndex:
    """Small corpus fallback using the previous token-overlap scoring."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def close(self) -> None:
        """No-op — the keyword index holds no native resources."""

    async def reconcile(self) -> MemoryIndexStats:
        return await asyncio.to_thread(self._stats)

    async def stats(self) -> MemoryIndexStats:
        # No derived build: the keyword index reads source files on each search,
        # so "reconcile" and "stats" are the same cheap count.
        return await asyncio.to_thread(self._stats)

    async def search(
        self, query: str, *, limit: int = 10, include_short_term: bool = True
    ) -> list[MemoryHit]:
        return await asyncio.to_thread(self._search, query, limit, include_short_term)

    def _stats(self) -> MemoryIndexStats:
        return MemoryIndexStats(
            backend="keyword",
            indexed=len(collect_memory_documents(self.root)),
        )

    def _search(
        self, query: str, limit: int, include_short_term: bool
    ) -> list[MemoryHit]:
        wanted = tokens(query)
        if not wanted:
            return []
        hits: list[MemoryHit] = []
        for doc in collect_memory_documents(
            self.root, include_short_term=include_short_term
        ):
            score = float(len(wanted & tokens(doc.search_text)))
            if score <= 0:
                continue
            hits.append(
                MemoryHit(
                    path=doc.path,
                    text=doc.content,
                    score=score,
                    tier=doc.tier,
                )
            )
        hits.sort(key=_hit_sort_key)
        return hits[:limit]


class FallbackMemoryIndex:
    """Use a primary backend, then degrade to keyword if it errors or misses."""

    def __init__(self, *, primary: MemoryIndex, fallback: MemoryIndex) -> None:
        self.primary = primary
        self.fallback = fallback

    def close(self) -> None:
        """Forward close to the primary native backend; fallback holds nothing."""
        with contextlib.suppress(Exception):
            self.primary.close()

    async def reconcile(self) -> MemoryIndexStats:
        try:
            return await self.primary.reconcile()
        except Exception as exc:  # pragma: no cover - native backend failures vary
            return await self._degraded(exc)

    async def stats(self) -> MemoryIndexStats:
        try:
            return await self.primary.stats()
        except Exception as exc:  # pragma: no cover - native backend failures vary
            return await self._degraded(exc)

    async def _degraded(self, exc: Exception) -> MemoryIndexStats:
        stats = await self.fallback.reconcile()
        return MemoryIndexStats(
            backend=f"{stats.backend} (fallback from zvec-fts)",
            indexed=stats.indexed,
            available=False,
            error=f"{type(exc).__name__}: {exc}",
        )

    async def search(
        self, query: str, *, limit: int = 10, include_short_term: bool = True
    ) -> list[MemoryHit]:
        try:
            primary = await self.primary.search(
                query, limit=limit, include_short_term=include_short_term
            )
        except Exception:  # pragma: no cover - native backend failures vary
            primary = []
        fallback = await self.fallback.search(
            query, limit=limit, include_short_term=include_short_term
        )
        primary_by_path = {hit.path: hit for hit in primary}
        if not tokens(query):
            # Query has neither ASCII nor CJK tokens — trust the FTS backend.
            merged = primary or fallback
        else:
            # For tokenizable queries the keyword index is the precision gate:
            # zvec FTS returns many low-score matches (it even scores unrelated
            # notes), so we do NOT add primary-only docs. Where a path overlaps,
            # prefer the primary hit for its richer FTS score.
            merged = [primary_by_path.get(hit.path, hit) for hit in fallback]
        # Tier-then-score order; the two backends' scores live on different
        # scales, so tier (long-term first) is the load-bearing sort key.
        return sorted(merged, key=_hit_sort_key)[:limit]


class UnavailableMemoryIndex:
    """Report an unavailable primary backend while serving fallback results."""

    def __init__(
        self,
        fallback: MemoryIndex,
        *,
        backend: str,
        error: Exception,
    ) -> None:
        self.fallback = fallback
        self.backend = backend
        self.error = error

    def close(self) -> None:
        """No-op — primary is unavailable; fallback holds no native resources."""

    async def reconcile(self) -> MemoryIndexStats:
        return await self._degraded()

    async def stats(self) -> MemoryIndexStats:
        return await self._degraded()

    async def _degraded(self) -> MemoryIndexStats:
        stats = await self.fallback.reconcile()
        return MemoryIndexStats(
            backend=f"{stats.backend} (fallback from {self.backend})",
            indexed=stats.indexed,
            available=False,
            error=f"{type(self.error).__name__}: {self.error}",
        )

    async def search(
        self, query: str, *, limit: int = 10, include_short_term: bool = True
    ) -> list[MemoryHit]:
        return await self.fallback.search(
            query, limit=limit, include_short_term=include_short_term
        )


def collect_memory_documents(
    root: Path, *, include_short_term: bool = True
) -> list[MemoryDocument]:
    """Read source-of-truth memory files into deterministic index documents.

    Undecodable bytes are replaced and unreadable journals skipped, so a damaged
    file can never take the whole corpus (or long-term recall) down.
    """
    docs: list[MemoryDocument] = []
    lessons_dir = root / "lessons"
    if lessons_dir.is_dir():
        for path in sorted(lessons_dir.glob("*.md")):
            if path.is_symlink():
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            objective, tags, body = parse_lesson(text)
            content = body.strip()
            if not content:
                continue
            relpath = path.relative_to(root).as_posix()
            search_text = "\n".join([objective, " ".join(tags), content])
            docs.append(
                MemoryDocument(
                    id=_doc_id(relpath),
                    path=relpath,
                    tier="long_term",
                    content=content,
                    search_text=search_text,
                )
            )

    runs_dir = root / "runs"
    if include_short_term and runs_dir.is_dir():
        for path in sorted(runs_dir.glob("*.jsonl")):
            if path.is_symlink():
                continue
            try:
                raw = path.read_text(encoding="utf-8", errors="replace")
            except OSError as exc:
                logger.warning("Skipping unreadable memory journal %s: %s", path, exc)
                continue
            # str.splitlines() also splits on U+2028/U+2029, which are legal
            # inside JSON strings and would truncate a valid record.
            for line_no, line in enumerate(raw.split("\n"), 1):
                if not line.strip():
                    continue
                try:
                    entry = MemoryEntry.model_validate_json(line)
                except (OSError, ValueError) as exc:
                    logger.warning(
                        "Skipping malformed memory record %s:%s: %s",
                        path,
                        line_no,
                        exc,
                    )
                    continue
                content = entry.note.strip()
                if not content:
                    continue
                relpath = f"{path.relative_to(root).as_posix()}:{line_no}"
                search_text = "\n".join(
                    [entry.objective, " ".join(entry.tags), content]
                )
                docs.append(
                    MemoryDocument(
                        id=_doc_id(relpath),
                        path=relpath,
                        tier="short_term",
                        content=content,
                        search_text=search_text,
                    )
                )
    return docs


def parse_lesson(text: str) -> tuple[str, list[str], str]:
    """Return (objective, tags, body) from promote()'s frontmatter shape."""
    if not text.startswith("---\n"):
        return "", [], text
    parts = text.split("---\n", 2)
    if len(parts) < 3:
        return "", [], text
    objective = ""
    tags: list[str] = []
    for line in parts[1].splitlines():
        key, sep, value = line.partition(": ")
        if not sep:
            continue
        if key == "objective":
            objective = value
        elif key == "tags":
            try:
                loaded = json.loads(value)
            except json.JSONDecodeError:
                loaded = []
            if isinstance(loaded, list):
                tags = [str(tag) for tag in loaded]
    return objective, tags, parts[2]


def tokens(text: str) -> set[str]:
    """Return lowercase ASCII tokens and CJK unigrams (singletons) / 2-grams."""
    lowered = text.lower()
    found = set(_TOKEN.findall(lowered))
    for run in _CJK_RUN.findall(lowered):
        if len(run) == 1:
            found.add(run)
        else:
            for index in range(len(run) - 1):
                found.add(run[index : index + 2])
    return found


def _doc_id(path: str) -> str:
    return hashlib.sha1(path.encode("utf-8")).hexdigest()


def _hit_sort_key(hit: MemoryHit) -> tuple[int, float, str]:
    tier = _LONG_TERM if hit.tier == "long_term" else _SHORT_TERM
    return tier, -hit.score, hit.path

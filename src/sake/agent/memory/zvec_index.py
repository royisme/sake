"""zvec-backed derived memory index.

The source of truth remains ``~/.sake/projects/<enc>/memory`` files. This module
owns only a rebuildable FTS collection under
``~/.sake/projects/<enc>/memory/index/zvec``.

The collection is built by ``reconcile()`` and merely *opened* for ``search()``;
search rebuilds only when the source files changed (tracked by a content
signature), so retrieval is not an O(corpus) native rebuild per query. Each
root gets a unique collection name so several memory roots in one process (tests
today, multi-profile server later) never collide in zvec's registry.

ponytail: in-process single-writer/multi-reader only — the lock guards rebuilds
within one process. Add file-locking if a second process ever writes the index.
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib
import shutil
from pathlib import Path
from threading import Lock
from typing import Any

from sake.agent.memory.index import (
    MemoryDocument,
    MemoryHit,
    MemoryIndexStats,
    collect_memory_documents,
)


class ZvecMemoryIndex:
    """FTS-only zvec index over file-backed memory documents."""

    def __init__(
        self,
        root: Path,
        *,
        collection_path: Path | None = None,
        tokenizer: str = "jieba",
    ) -> None:
        self.root = root
        self.collection_path = collection_path or root / "index" / "zvec"
        self.tokenizer = tokenizer
        self._lock = Lock()
        # Unique, stable per-root collection name: different memory roots in the
        # same process must not share zvec's global "sake_memory" registry entry.
        digest = hashlib.sha1(str(root.resolve()).encode("utf-8")).hexdigest()[:12]
        self._name = f"sake_memory_{digest}"

    async def reconcile(self) -> MemoryIndexStats:
        return await asyncio.to_thread(self._reconcile)

    async def stats(self) -> MemoryIndexStats:
        return await asyncio.to_thread(self._stats)

    async def search(
        self, query: str, *, limit: int = 10, include_short_term: bool = True
    ) -> list[MemoryHit]:
        return await asyncio.to_thread(self._search, query, limit, include_short_term)

    def close(self) -> None:
        """Best-effort durability flush on shutdown.

        zvec has no public ``close()`` — its native RocksDB helper is torn down
        by the C extension's destructor at process exit (the harmless ``ESRCH``
        artifact; needs an upstream zvec close API to fully resolve). This flush
        is a durability safety net only, not a resource-release; the collection
        is opened per-call (``_fresh_collection``) so there's typically no live
        handle to flush here.
        """
        # ponytail: no live handle in steady state; this is a future-proofing
        # hook. If a handle is ever held (see _fresh_collection), flush it here.

    # --- sync workers (run via to_thread) ---

    def _reconcile(self) -> MemoryIndexStats:
        with self._lock:
            docs = collect_memory_documents(self.root)
            self._rebuild_collection(docs)
            self._write_signature(docs)
            return MemoryIndexStats(backend="zvec-fts", indexed=len(docs))

    def _stats(self) -> MemoryIndexStats:
        # Status only — never rebuilds the native collection (a /memory view
        # should be cheap). ``available`` reflects whether a built index exists.
        docs = collect_memory_documents(self.root)
        return MemoryIndexStats(
            backend="zvec-fts",
            indexed=len(docs),
            available=self.collection_path.exists(),
        )

    def _search(
        self, query: str, limit: int, include_short_term: bool
    ) -> list[MemoryHit]:
        if not query.strip():
            return []
        with self._lock:
            # Automatic long-term recall uses a lessons-only collection, so journal
            # appends neither get read nor invalidate it.
            long_only = not include_short_term
            docs = collect_memory_documents(
                self.root, include_short_term=include_short_term
            )
            if not docs:
                return []
            collection = self._fresh_collection(docs, long_only)
            zvec = _zvec()
            hits = collection.query(
                queries=zvec.Query(field_name="body", fts=zvec.Fts(match_string=query)),
                topk=limit,
                output_fields=["path", "tier", "content"],
            )
            return [_to_memory_hit(hit) for hit in hits]

    # --- collection lifecycle ---

    def _collection_path(self, long_only: bool) -> Path:
        if not long_only:
            return self.collection_path
        return self.collection_path.with_name(f"{self.collection_path.name}-lessons")

    def _fresh_collection(self, docs: list[MemoryDocument], long_only: bool) -> Any:
        """Return an open collection, rebuilding only when source files changed."""
        if self._is_stale(docs, long_only):
            collection = self._rebuild_collection(docs, long_only)
            self._write_signature(docs, long_only)
            return collection
        return _zvec().open(
            str(self._collection_path(long_only)),
            _zvec().CollectionOption(read_only=True, enable_mmap=True),
        )

    def _rebuild_collection(
        self, docs: list[MemoryDocument], long_only: bool = False
    ) -> Any:
        zvec = _zvec()
        path = self._collection_path(long_only)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            shutil.rmtree(path)
        collection = zvec.create_and_open(
            path=str(path),
            schema=zvec.CollectionSchema(
                name=f"{self._name}_lessons" if long_only else self._name,
                fields=[
                    zvec.FieldSchema("path", zvec.DataType.STRING, nullable=False),
                    zvec.FieldSchema("tier", zvec.DataType.STRING, nullable=False),
                    zvec.FieldSchema("content", zvec.DataType.STRING, nullable=False),
                    zvec.FieldSchema(
                        "body",
                        zvec.DataType.STRING,
                        nullable=False,
                        index_param=zvec.FtsIndexParam(
                            tokenizer_name=self.tokenizer,
                            filters=["lowercase"],
                        ),
                    ),
                ],
            ),
            option=zvec.CollectionOption(read_only=False, enable_mmap=True),
        )
        if docs:
            statuses = collection.insert(
                [
                    zvec.Doc(
                        id=doc.id,
                        fields={
                            "path": doc.path,
                            "tier": doc.tier,
                            "content": doc.content,
                            "body": doc.search_text,
                        },
                    )
                    for doc in docs
                ]
            )
            failed = [str(status) for status in statuses if not status.ok()]
            if failed:
                msg = f"zvec memory insert failed: {failed[0]}"
                raise RuntimeError(msg)
        collection.flush()
        # optimize() persists the FTS index to disk; without it a later
        # read-only open() reports zero hits (the index lives only in the
        # writer's memory otherwise).
        collection.optimize()
        return collection

    # --- staleness signature ---

    def _signature_path(self, long_only: bool) -> Path:
        name = "zvec-lessons.sig" if long_only else "zvec.sig"
        return self.collection_path.parent / name

    def _is_stale(self, docs: list[MemoryDocument], long_only: bool) -> bool:
        sig_path = self._signature_path(long_only)
        if not self._collection_path(long_only).exists() or not sig_path.exists():
            return True
        return sig_path.read_text(encoding="utf-8") != _signature(docs)

    def _write_signature(
        self, docs: list[MemoryDocument], long_only: bool = False
    ) -> None:
        self._signature_path(long_only).write_text(_signature(docs), encoding="utf-8")


def _signature(docs: list[MemoryDocument]) -> str:
    """Content hash over the (deterministically ordered) indexed documents."""
    hasher = hashlib.sha1()
    for doc in docs:
        hasher.update(doc.id.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(doc.search_text.encode("utf-8"))
        hasher.update(b"\0")
    return hasher.hexdigest()


def _zvec() -> Any:
    return importlib.import_module("zvec")


def _to_memory_hit(doc: Any) -> MemoryHit:
    tier = doc.field("tier")
    if tier not in ("long_term", "short_term"):
        tier = "short_term"
    score = doc.score if doc.score is not None else 0.0
    return MemoryHit(
        path=str(doc.field("path") or doc.id),
        text=str(doc.field("content") or ""),
        score=float(score),
        tier=tier,
    )

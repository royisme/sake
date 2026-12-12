"""Opt-in side-channel memory selector over a byte-stable lesson manifest."""

from __future__ import annotations

import json
import re
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from typing import Any

from sake.agent.memory.gate import sanitize_read_line, sanitize_read_text
from sake.agent.memory.index import MemoryHit, MemoryIndexStats
from sake.agent.memory.provider import (
    CompositeMemoryContextProvider,
    FileMemoryContextProvider,
)
from sake.agent.memory.store import FileMemoryStore
from sake.agent.memory.types import MemoryRef, MemoryScope

SelectorAsk = Callable[[str], Awaitable[str | None]]

MAX_MANIFEST_ENTRIES = 200
MAX_SELECTED_MEMORIES = 5
MAX_QUERY_CHARS = 800
MAX_OBJECTIVE_CHARS = 160
SELECTOR_TIMEOUT_S = 2.5
SELECTOR_MAX_TOKENS = 200

_INSTRUCTIONS = """Select durable memory lessons that help with the user's next request.
Rules:
- Select only lessons that clearly help; at most 5.
- If you are not sure, select nothing.
- An empty selection is always allowed: {"selected_memories": []}
- Be conservative with broad overview lessons.
- Match the essence of the request, not surface word overlap.
- Reply with JSON only:
  {"selected_memories": ["<scope>:<slug>", ...]}"""
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


class SelectorMemoryProvider:
    """Wrap a memory provider with a fast-slot LLM selector and local fallback."""

    def __init__(
        self,
        inner: FileMemoryContextProvider | CompositeMemoryContextProvider,
        ask: SelectorAsk,
        *,
        max_manifest_entries: int = MAX_MANIFEST_ENTRIES,
        max_selected: int = MAX_SELECTED_MEMORIES,
        is_eligible: Callable[[], bool] | None = None,
    ) -> None:
        self.is_eligible = is_eligible
        self.inner = inner
        self.ask = ask
        self.max_manifest_entries = max_manifest_entries
        self.max_selected = max_selected

    async def recall_refs(
        self,
        query: str,
        *,
        exclude: Collection[tuple[str, str]] = (),
        limit: int | None = None,
    ) -> list[MemoryRef]:
        """Select lesson refs through ``ask``, falling back to local recall."""
        if not query.strip():
            return []
        try:
            manifest, truncated = await self._manifest()
        except (OSError, ValueError):
            return await self._fallback(query, exclude=exclude, limit=limit)
        if not manifest or not self._eligible():
            return []
        exclude_set = set(exclude)
        if all(key in exclude_set for key in manifest):
            if truncated:
                return await self._fallback(query, exclude=exclude, limit=limit)
            return []
        raw = await self.ask(self._prompt(manifest, query))
        if not self._eligible():
            return []
        selected = _parse_selection(raw) if raw is not None else None
        if selected is None:
            return await self._fallback(query, exclude=exclude, limit=limit)
        if not selected:
            return []
        picked: list[tuple[MemoryScope, str]] = []
        for raw_id in selected:
            key = _resolve_id(raw_id, manifest)
            if key is not None and key not in picked:
                picked.append(key)
        if not picked:
            return await self._fallback(query, exclude=exclude, limit=limit)
        fresh = [key for key in picked if key not in exclude_set]
        if not fresh:
            return []
        refs = await self._resolve_refs(fresh, limit=limit)
        return refs if self._eligible() else []

    async def _fallback(
        self,
        query: str,
        *,
        exclude: Collection[tuple[str, str]],
        limit: int | None,
    ) -> list[MemoryRef]:
        if not self._eligible():
            return []
        refs = await self.inner.recall_refs(query, exclude=exclude, limit=limit)
        return refs if self._eligible() else []

    async def for_run(self, run_id: str, objective: str) -> list[str]:
        """Delegate the read-only snippet helper to ``inner``."""
        return await self.inner.for_run(run_id, objective)

    async def search(
        self,
        query: str,
        *,
        limit: int | None = None,
        include_short_term: bool = True,
    ) -> list[MemoryHit]:
        """Delegate explicit search to ``inner``; the selector never runs here."""
        return await self.inner.search(
            query, limit=limit, include_short_term=include_short_term
        )

    async def reconcile(self) -> MemoryIndexStats:
        """Delegate derived-index refresh to ``inner``."""
        return await self.inner.reconcile()

    async def stats(self) -> MemoryIndexStats:
        """Delegate index status to ``inner``."""
        return await self.inner.stats()

    def render_directory_snapshot(self) -> str:
        """Delegate the frozen directory snapshot to ``inner``."""
        return self.inner.render_directory_snapshot()

    def resolve_entry_attachment(
        self,
        refs: Sequence[MemoryRef | Mapping[str, Any]],
        *,
        directory: str = "",
        trusted: bool = True,
    ) -> str:
        """Delegate tape-anchored attachment resolution to ``inner``."""
        return self.inner.resolve_entry_attachment(
            refs, directory=directory, trusted=trusted
        )

    def valid_ref_keys(
        self, refs: Sequence[MemoryRef | Mapping[str, Any]]
    ) -> set[tuple[str, str]]:
        """Delegate ref validity checks to ``inner``."""
        return self.inner.valid_ref_keys(refs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)

    def _eligible(self) -> bool:
        return self.is_eligible is None or self.is_eligible()

    async def _manifest(self) -> tuple[dict[tuple[MemoryScope, str], str], bool]:
        entries: dict[tuple[MemoryScope, str], str] = {}
        for scope, provider in _scopes(self.inner):
            for summary in await FileMemoryStore(provider.root).list_lessons():
                slug = sanitize_read_line(summary.get("slug", ""))
                if not slug:
                    continue
                line = f"{scope}:{slug}"
                objective = sanitize_read_line(summary.get("objective", ""))
                if objective:
                    line += f" — {objective[:MAX_OBJECTIVE_CHARS]}"
                tags = sanitize_read_line(summary.get("tags", ""))
                if tags:
                    line += f" [{tags}]"
                entries[(scope, slug)] = line
        ordered = sorted(
            entries.items(), key=lambda kv: (kv[0][0] != "project", kv[0][1])
        )
        kept = dict(ordered[: self.max_manifest_entries])
        return kept, len(ordered) > len(kept)

    def _prompt(
        self, manifest: Mapping[tuple[MemoryScope, str], str], query: str
    ) -> str:
        clean_query = sanitize_read_text(query)[:MAX_QUERY_CHARS]
        lines = "\n".join(manifest.values())
        return (
            f"{_INSTRUCTIONS}\n\nAvailable lessons:\n{lines}\n\n"
            f"User query: {clean_query}"
        )

    async def _resolve_refs(
        self, keys: Sequence[tuple[MemoryScope, str]], *, limit: int | None
    ) -> list[MemoryRef]:
        project = _project_provider(self.inner)
        target = min(project.max_entries if limit is None else limit, self.max_selected)
        if target <= 0:
            return []
        stores = {scope: FileMemoryStore(p.root) for scope, p in _scopes(self.inner)}
        refs: list[MemoryRef] = []
        seen_facts: set[str] = set()
        budget = project.max_chars
        for scope, slug in keys:
            try:
                record = await stores[scope].read_lesson(slug)
            except (KeyError, ValueError, OSError):
                continue
            if record is None or not record.fact or record.fact in seen_facts:
                continue
            if len(record.fact) > budget:
                continue
            refs.append(
                MemoryRef(
                    scope=scope, slug=record.slug, content_hash=record.content_hash
                )
            )
            seen_facts.add(record.fact)
            budget -= len(record.fact)
            if len(refs) >= target:
                break
        return refs


def _project_provider(
    inner: FileMemoryContextProvider | CompositeMemoryContextProvider,
) -> FileMemoryContextProvider:
    return inner.project if isinstance(inner, CompositeMemoryContextProvider) else inner


def _scopes(
    inner: FileMemoryContextProvider | CompositeMemoryContextProvider,
) -> tuple[tuple[MemoryScope, FileMemoryContextProvider], ...]:
    if not isinstance(inner, CompositeMemoryContextProvider):
        return ((inner.scope, inner),)
    scopes: list[tuple[MemoryScope, FileMemoryContextProvider]] = [
        ("project", inner.project)
    ]
    if inner.global_ is not None:
        scopes.append(("global", inner.global_))
    return tuple(scopes)


def _parse_selection(raw: str) -> list[str] | None:
    text = raw.strip()
    if fenced := _FENCE_RE.search(text):
        text = fenced.group(1).strip()
    try:
        payload = json.loads(text)
    except ValueError:
        return None
    if not isinstance(payload, dict):
        return None
    selected = payload.get("selected_memories")
    if not isinstance(selected, list) or not all(isinstance(x, str) for x in selected):
        return None
    return selected


def _resolve_id(
    raw_id: str, manifest: Mapping[tuple[MemoryScope, str], str]
) -> tuple[MemoryScope, str] | None:
    scope, _, slug = raw_id.strip().partition(":")
    if scope in ("project", "global") and (scope, slug) in manifest:
        return scope, slug
    return None

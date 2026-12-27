"""The four ``ctx_*`` tools exposed by context mode."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from sake.agent.runtime.roots import AccessRoots, PathAction
from sake.agent.tools.operations import Operations
from sake.agent.tools.types import (
    ToolDefinition,
    ToolExecutionError,
    ToolOutput,
    ToolPermission,
    ToolSideEffect,
)
from sake.capability.context_mode.lineage import (
    OFF_LINEAGE_MARKER,
    diagnose_missing,
    fold_lineage,
)
from sake.capability.context_mode.store import ContextStore
from sake.capability.tools.schemas import ReadInput

_MISSING = object()
MAX_INDEX_FILE_BYTES = 2 * 1024 * 1024


class CtxIndexInput(BaseModel):
    """Index one workspace file or inline text into context mode."""

    path: str | None = None
    text: str | None = None
    label: str | None = None


class CtxSearchInput(BaseModel):
    """Search indexed context sources."""

    queries: list[str] = Field(min_length=1, max_length=8)
    source: str | None = None
    scope: Literal["session", "project"] = "session"
    limit: int = Field(default=5, ge=1, le=20)


class CtxStatsInput(BaseModel):
    """Context-mode savings statistics."""


class CtxPurgeInput(BaseModel):
    """Delete indexed context sources."""

    scope: Literal["source", "session", "project"] = "session"
    source: str | None = None


def _within_workspace(workspace: Path, candidate: Path) -> bool:
    roots = AccessRoots(primary=workspace)
    return roots.check(str(candidate), action=PathAction.INDEX) is not None


async def _read_workspace_file(
    workspace: Path, operations: Operations | None, raw_path: str
) -> str:
    if operations is not None:
        output = await operations.read(
            ReadInput(path=raw_path, max_bytes=MAX_INDEX_FILE_BYTES)
        )
        if output.metadata.get("truncated") is True:
            raise ToolExecutionError(
                f"file exceeds ctx_index {MAX_INDEX_FILE_BYTES:,} byte limit: "
                f"{raw_path}",
                metadata={"path": raw_path, "error_code": "CTX_INDEX_TOO_LARGE"},
            )
        return output.content
    candidate = Path(raw_path)
    if not candidate.is_absolute():
        candidate = workspace / candidate
    if not _within_workspace(workspace, candidate):
        raise ToolExecutionError(
            f"path escapes workspace: {raw_path}",
            metadata={"path": raw_path, "error_code": "path_escapes_workspace"},
        )
    if not candidate.is_file():
        raise ToolExecutionError(
            f"file does not exist: {raw_path}",
            metadata={"path": raw_path},
        )
    if candidate.stat().st_size > MAX_INDEX_FILE_BYTES:
        raise ToolExecutionError(
            f"file exceeds ctx_index {MAX_INDEX_FILE_BYTES:,} byte limit: {raw_path}",
            metadata={"path": raw_path, "error_code": "CTX_INDEX_TOO_LARGE"},
        )
    return await _read_text(candidate)


async def _read_text(path: Path) -> str:
    import asyncio

    return await asyncio.to_thread(path.read_text, encoding="utf-8")


def format_hits(
    query: str, hits: list[Any], *, off_lineage: frozenset[str] = frozenset()
) -> str:
    """Format one query's hits as compact text lines."""
    lines = [f"Query: {query}"]
    if not hits:
        lines.append("  (no hits)")
        return "\n".join(lines)
    for hit in hits:
        heading = hit.heading or hit.label
        marker = f" {OFF_LINEAGE_MARKER}" if hit.public_id in off_lineage else ""
        header = (
            f"[{hit.public_id}] {hit.label} · {heading} "
            f"(chunk {hit.chunk_index}){marker}"
        )
        lines.append(header)
        snippet = " ".join(hit.snippet.split())
        if snippet:
            lines.append(f"  {snippet}")
    return "\n".join(lines)


def make_context_tools(
    store: ContextStore,
    *,
    workspace: Path,
    get_session_id: Callable[[], str],
    operations: Operations | None = None,
    get_operations: Callable[[], Operations | None] | None = None,
    get_trusted: Callable[[], bool | None] | None = None,
    get_tape: Callable[[], Any | None] | None = None,
) -> list[ToolDefinition]:
    """Build the four ``ctx_*`` definitions bound to ``store``."""

    def _current_ops() -> Operations | None:
        return get_operations() if get_operations is not None else operations

    def _check_trusted(action: str) -> None:
        if get_trusted is not None and get_trusted() is False:
            raise ToolExecutionError(
                f"untrusted directory: {action} is disabled",
                metadata={"error_code": "UNTRUSTED_DENIED"},
            )

    async def ctx_index(input_data: BaseModel) -> ToolOutput:
        _check_trusted("ctx_index")
        data = (
            input_data
            if isinstance(input_data, CtxIndexInput)
            else CtxIndexInput.model_validate(input_data.model_dump())
        )  # type: ignore[union-attr]
        has_path = data.path is not None and data.path != ""
        has_text = data.text is not None and data.text != ""
        if has_path == has_text:
            raise ToolExecutionError(
                "ctx_index requires exactly one of path/text",
                metadata={"error_code": "CTX_INDEX_INPUT"},
            )
        session_id = get_session_id()
        if has_path:
            assert data.path is not None
            text = await _read_workspace_file(workspace, _current_ops(), data.path)
            label = data.label or data.path
        else:
            assert data.text is not None
            text = data.text
            label = data.label or "inline text"
        if get_session_id() != session_id:
            raise ToolExecutionError(
                "session changed during ctx_index; indexing aborted",
                metadata={"error_code": "CTX_SESSION_CHANGED"},
            )
        indexed = await store.index_text(
            session_id, label, "ctx_index", text, is_auto=False
        )
        return ToolOutput(
            content=(
                f"Indexed {indexed.public_id}: {indexed.label} "
                f"({indexed.chunk_count} chunks, {indexed.raw_bytes} B)"
            ),
            metadata={
                "public_id": indexed.public_id,
                "chunks": indexed.chunk_count,
                "raw_bytes": indexed.raw_bytes,
                # So tape lineage folding can tell manual sources apart after
                # /undo rewinds past this result (off-lineage marking).
                "context_mode": {
                    "source_id": indexed.public_id,
                    "source": indexed.public_id,
                    "session_id": session_id,
                },
            },
        )

    async def ctx_search(input_data: BaseModel) -> ToolOutput:
        data = (
            input_data
            if isinstance(input_data, CtxSearchInput)
            else CtxSearchInput.model_validate(input_data.model_dump())
        )
        if data.scope == "project":
            _check_trusted("project-scoped ctx_search")
        session_id = get_session_id()
        results = await store.search(
            list(data.queries),
            session_id=session_id,
            scope=data.scope,
            source=data.source,
            limit=data.limit,
        )
        tape = get_tape() if get_tape is not None else None
        index = fold_lineage(tape) if tape is not None else None
        off_lineage = index.off_lineage if index is not None else frozenset()
        content = "\n\n".join(
            format_hits(query, results.get(query, []), off_lineage=off_lineage)
            for query in data.queries
        )
        total_hits = sum(len(hits) for hits in results.values())
        if (
            index is not None
            and data.source
            and data.scope == "session"
            and total_hits == 0
        ):
            store_session = await store.source_session_id(data.source)
            diagnosis = diagnose_missing(
                data.source,
                index,
                current_session_id=session_id,
                store_session_id=store_session,
            )
            if diagnosis:
                content = f"{content}\n\n{diagnosis}"
        return ToolOutput(content=content, metadata={"queries": len(data.queries)})

    async def ctx_stats(input_data: BaseModel) -> ToolOutput:
        _ = input_data
        stats = await store.stats(get_session_id())
        saved_pct = stats.saved_fraction * 100
        lines = [
            "Context Mode stats:",
            f"  session: {stats.session_sources} source(s), "
            f"{stats.session_chunks} chunk(s)",
            f"  project: {stats.project_sources} source(s), "
            f"{stats.project_chunks} chunk(s)",
            f"  auto-indexed raw: {stats.auto_raw_bytes:,} B "
            f"({stats.auto_raw_bytes} bytes)",
            f"  returned to model: {stats.returned_bytes:,} B "
            f"({stats.returned_bytes} bytes)",
            f"  saved: {stats.saved_bytes:,} B ({saved_pct:.1f}%)",
        ]
        return ToolOutput(
            content="\n".join(lines),
            metadata={
                "session_sources": stats.session_sources,
                "project_sources": stats.project_sources,
                "saved_bytes": stats.saved_bytes,
            },
        )

    async def ctx_purge(input_data: BaseModel) -> ToolOutput:
        _check_trusted("ctx_purge")
        data = (
            input_data
            if isinstance(input_data, CtxPurgeInput)
            else CtxPurgeInput.model_validate(input_data.model_dump())
        )
        removed = await store.purge(
            get_session_id(), scope=data.scope, source=data.source
        )
        return ToolOutput(
            content=f"Purged {removed} context source(s) (scope: {data.scope}).",
            metadata={"removed": removed, "scope": data.scope},
        )

    return [
        ToolDefinition(
            name="ctx_index",
            description=(
                "Index a workspace file or inline text for later ctx_search. "
                "Provide exactly one of path/text."
            ),
            input_model=CtxIndexInput,
            handler=ctx_index,
            side_effect=ToolSideEffect.READ,
            permission=ToolPermission.READ_WORKSPACE,
            paths=lambda inp: [inp.path] if getattr(inp, "path", None) else [],
            path_action=PathAction.INDEX,
        ),
        ToolDefinition(
            name="ctx_search",
            description=(
                "Search context-mode indexed sources (session or project "
                "scope) and return clipped snippets."
            ),
            input_model=CtxSearchInput,
            handler=ctx_search,
            side_effect=ToolSideEffect.READ,
            permission=ToolPermission.READ_WORKSPACE,
        ),
        ToolDefinition(
            name="ctx_stats",
            description="Show context-mode indexing and savings statistics.",
            input_model=CtxStatsInput,
            handler=ctx_stats,
            side_effect=ToolSideEffect.NONE,
            permission=ToolPermission.READ_WORKSPACE,
        ),
        ToolDefinition(
            name="ctx_purge",
            description="Delete indexed context sources (source/session/project).",
            input_model=CtxPurgeInput,
            handler=ctx_purge,
            side_effect=ToolSideEffect.WRITE,
            permission=ToolPermission.WRITE_WORKSPACE,
        ),
    ]

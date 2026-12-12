"""Model-facing memory tools: search, save, and forget durable lessons."""

from typing import Any

from pydantic import BaseModel, Field

from sake.agent.memory.gate import sanitize_read_line, sanitize_read_text
from sake.agent.memory.provider import (
    CompositeMemoryContextProvider,
    FileMemoryContextProvider,
)
from sake.agent.memory.store import FileMemoryStore
from sake.agent.memory.types import MemoryScope
from sake.agent.tools.types import (
    ToolDefinition,
    ToolExecutionError,
    ToolOutput,
    ToolPermission,
    ToolSideEffect,
)

MemoryProvider = FileMemoryContextProvider | CompositeMemoryContextProvider
MEMORY_TOOL_NAMES = frozenset({"memory_search", "memory_save", "memory_forget"})
_SNIPPET_CHARS = 400


class MemorySearchInput(BaseModel):
    query: str
    limit: int = Field(default=5, ge=1, le=20)


class MemorySaveInput(BaseModel):
    slug: str
    fact: str
    objective: str = ""
    tags: list[str] | None = None
    scope: MemoryScope = "project"


class MemoryForgetInput(BaseModel):
    slug: str
    scope: MemoryScope = "project"


def make_memory_tools(
    project_store: FileMemoryStore,
    *,
    global_store: FileMemoryStore | None = None,
    provider: MemoryProvider | None = None,
) -> list[ToolDefinition]:
    """Return ``memory_search`` / ``memory_save`` / ``memory_forget``."""

    def store_for(scope: MemoryScope, *, action: str) -> FileMemoryStore:
        if scope == "global":
            raise ToolExecutionError(
                f"Global memory cannot be modified by model tools; "
                f"ask the user to run `/memory {action} --global` explicitly."
            )
        return project_store

    async def search(data: MemorySearchInput, context: Any = None) -> ToolOutput:
        if provider is None:
            return ToolOutput(content="Memory is not enabled.")
        hits = await provider.search(data.query, limit=data.limit)
        if not hits:
            return ToolOutput(content="No memory matches.", metadata={"count": 0})
        paths = [sanitize_read_line(hit.path) for hit in hits]
        lines = [
            f"{number}. {path} [{hit.tier}, score={hit.score:.3g}]\n"
            f"{_snippet(sanitize_read_text(hit.text))}"
            for number, (path, hit) in enumerate(zip(paths, hits, strict=True), 1)
        ]
        return ToolOutput(
            content="\n".join(lines),
            metadata={"count": len(hits), "paths": paths},
        )

    async def save(data: MemorySaveInput, context: Any = None) -> ToolOutput:
        if not data.fact.strip():
            raise ToolExecutionError("fact must not be empty")
        try:
            path, created = await store_for(data.scope, action="add").upsert(
                data.slug, data.objective, data.fact, data.tags
            )
        except ValueError as exc:
            raise ToolExecutionError(str(exc)) from exc
        await _reconcile()
        verb = "Saved" if created else "Updated"
        return ToolOutput(
            content=f"{verb} {data.scope} memory lesson '{path.stem}' ({path}).",
            metadata={
                "slug": path.stem,
                "scope": data.scope,
                "created": created,
                "path": str(path),
            },
        )

    async def forget(data: MemoryForgetInput, context: Any = None) -> ToolOutput:
        try:
            removed = await store_for(data.scope, action="forget").forget(data.slug)
        except ValueError as exc:
            raise ToolExecutionError(str(exc)) from exc
        await _reconcile()
        if not removed:
            return ToolOutput(
                content=f"No {data.scope} memory lesson named '{data.slug}'.",
                metadata={"slug": data.slug, "scope": data.scope, "removed": False},
            )
        return ToolOutput(
            content=f"Forgot {data.scope} memory lesson '{data.slug}'.",
            metadata={"slug": data.slug, "scope": data.scope, "removed": True},
        )

    async def _reconcile() -> None:
        if provider is not None:
            await provider.reconcile()

    return [
        ToolDefinition(
            name="memory_search",
            description=(
                "Search durable project and global memory lessons for earlier "
                "decisions, fixes, and conventions. Returns ranked snippets with "
                "scope-prefixed paths, tier, and score."
            ),
            input_model=MemorySearchInput,
            handler=search,
            side_effect=ToolSideEffect.NONE,
            permission=ToolPermission.READ_WORKSPACE,
        ),
        ToolDefinition(
            name="memory_save",
            description=(
                "Save or update one durable lesson (a short, reusable fact) under a "
                "slug in this project's memory (scope='project'). Global memory "
                "cannot be modified by this tool."
            ),
            input_model=MemorySaveInput,
            handler=save,
            side_effect=ToolSideEffect.WRITE,
            permission=ToolPermission.WRITE_WORKSPACE,
        ),
        ToolDefinition(
            name="memory_forget",
            description=(
                "Delete a durable project memory lesson by slug (scope='project'). "
                "Reports whether it was removed or never existed. Global memory "
                "cannot be modified by this tool."
            ),
            input_model=MemoryForgetInput,
            handler=forget,
            side_effect=ToolSideEffect.WRITE,
            permission=ToolPermission.WRITE_WORKSPACE,
        ),
    ]


def _snippet(text: str) -> str:
    snippet = " ".join(text.split())
    if len(snippet) > _SNIPPET_CHARS:
        snippet = f"{snippet[: _SNIPPET_CHARS - 3]}..."
    return snippet

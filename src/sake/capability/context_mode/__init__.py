"""Context Mode: SQLite FTS5 indexing of oversized tool outputs."""

from __future__ import annotations

from sake.capability.context_mode.chunker import MAX_CHUNK_BYTES, TextChunk, chunk_text
from sake.capability.context_mode.controller import (
    CONTEXT_MODE_ENV,
    ContextMode,
    ContextModeController,
    effective_context_mode,
)
from sake.capability.context_mode.interceptor import (
    DEFAULT_TRIGGER_BYTES,
    SKIP_TOOLS,
    ContextInterceptor,
)
from sake.capability.context_mode.search import (
    RRF_K,
    SNIPPET_MAX_BYTES,
    build_fts_query,
    clip_snippet,
    extract_short_tokens,
    fuse_rrf,
)
from sake.capability.context_mode.store import (
    ContextStore,
    context_db_path,
    probe_fts5,
)
from sake.capability.context_mode.tools import (
    CtxIndexInput,
    CtxPurgeInput,
    CtxSearchInput,
    CtxStatsInput,
    format_hits,
    make_context_tools,
)
from sake.capability.context_mode.types import (
    ContextStats,
    IndexedSource,
    SearchHit,
)

__all__ = [
    "CONTEXT_MODE_ENV",
    "DEFAULT_TRIGGER_BYTES",
    "MAX_CHUNK_BYTES",
    "RRF_K",
    "SKIP_TOOLS",
    "SNIPPET_MAX_BYTES",
    "ContextInterceptor",
    "ContextMode",
    "ContextModeController",
    "ContextStats",
    "ContextStore",
    "CtxIndexInput",
    "CtxPurgeInput",
    "CtxSearchInput",
    "CtxStatsInput",
    "IndexedSource",
    "SearchHit",
    "TextChunk",
    "build_fts_query",
    "chunk_text",
    "clip_snippet",
    "context_db_path",
    "effective_context_mode",
    "extract_short_tokens",
    "format_hits",
    "fuse_rrf",
    "make_context_tools",
    "probe_fts5",
]

"""Optional long-term memory: file-backed store + read-only context provider."""

from sake.agent.memory.candidates import CandidateRecord, CandidateStore
from sake.agent.memory.context import StaticMemoryContextProvider
from sake.agent.memory.dream import (
    DreamApplyResult,
    DreamOperation,
    DreamPlan,
    apply_dream,
    format_dream_preview,
    lessons_signature,
    load_pending_dream,
    plan_dream,
)
from sake.agent.memory.index import (
    KeywordMemoryIndex,
    MemoryHit,
    MemoryIndex,
    MemoryIndexStats,
    create_default_memory_index,
)
from sake.agent.memory.provider import (
    CompositeMemoryContextProvider,
    FileMemoryContextProvider,
)
from sake.agent.memory.selector import SelectorMemoryProvider
from sake.agent.memory.store import FileMemoryStore
from sake.agent.memory.tools import make_memory_tools
from sake.agent.memory.types import (
    AuditFinding,
    LessonRecord,
    MemoryEntry,
    MemoryRef,
    MemoryScope,
)

__all__ = [
    "AuditFinding",
    "CandidateRecord",
    "CandidateStore",
    "CompositeMemoryContextProvider",
    "DreamApplyResult",
    "DreamOperation",
    "DreamPlan",
    "FileMemoryContextProvider",
    "FileMemoryStore",
    "KeywordMemoryIndex",
    "LessonRecord",
    "MemoryEntry",
    "MemoryHit",
    "MemoryIndex",
    "MemoryIndexStats",
    "MemoryRef",
    "MemoryScope",
    "SelectorMemoryProvider",
    "StaticMemoryContextProvider",
    "apply_dream",
    "create_default_memory_index",
    "format_dream_preview",
    "lessons_signature",
    "load_pending_dream",
    "make_memory_tools",
    "plan_dream",
]

"""Shared DTOs for the context-mode store."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class IndexedSource:
    """Durable handle for one indexed source."""

    public_id: str
    label: str
    chunk_count: int
    raw_bytes: int
    returned_bytes: int = 0


@dataclass(frozen=True)
class SearchHit:
    """One ranked chunk hit for a context query."""

    public_id: str
    label: str
    heading: str
    snippet: str
    chunk_index: int
    score: float


@dataclass(frozen=True)
class ContextStats:
    """Session and project savings tallies for context mode."""

    session_sources: int = 0
    session_chunks: int = 0
    project_sources: int = 0
    project_chunks: int = 0
    auto_raw_bytes: int = 0
    returned_bytes: int = 0

    @property
    def saved_bytes(self) -> int:
        return max(0, self.auto_raw_bytes - self.returned_bytes)

    @property
    def saved_fraction(self) -> float:
        if self.auto_raw_bytes <= 0:
            return 0.0
        return self.saved_bytes / self.auto_raw_bytes

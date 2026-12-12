"""Types for file-backed agent memory."""

from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field

MemoryScope = Literal["project", "global"]


class MemoryEntry(BaseModel):
    """One short-term memory note produced during a run."""

    run_id: str
    objective: str
    note: str
    tags: list[str] = Field(default_factory=list)
    ts: datetime = Field(default_factory=lambda: datetime.now(UTC))


class MemoryRef(BaseModel):
    """Tape-anchored reference to a long-term lesson."""

    scope: MemoryScope
    slug: str
    content_hash: str


class LessonRecord(BaseModel):
    """Sanitized long-term lesson read from the store."""

    slug: str
    objective: str
    tags: list[str]
    fact: str
    content_hash: str
    sanitized: bool = False
    findings: list[str] = Field(default_factory=list)


class AuditFinding(BaseModel):
    """Security/hygiene issue reported for one stored lesson."""

    slug: str
    issues: list[str]
    fixed: bool = False

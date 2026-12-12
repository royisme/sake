"""Context-isolated human feedback store (never injected into live prompts)."""

from __future__ import annotations

import asyncio
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field, ValidationError

REDACTED = "[REDACTED]"
_REDACT_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(api_key=)[^\s,&}\"']+", re.IGNORECASE), r"\1" + REDACTED),
    (re.compile(r"(Authorization:\s*Bearer\s+)\S+", re.IGNORECASE), r"\1" + REDACTED),
    (re.compile(r"(x-api-key:\s*)\S+", re.IGNORECASE), r"\1" + REDACTED),
    (re.compile(r"(Bearer\s+)\S+", re.IGNORECASE), r"\1" + REDACTED),
    (re.compile(r"\bsk-[A-Za-z0-9_-]{8,}"), REDACTED),
    (
        re.compile(r"(token|secret|password)=[^\s,&}\"']+", re.IGNORECASE),
        r"\1=" + REDACTED,
    ),
)


def _redact_note(text: str) -> str:
    for pattern, replacement in _REDACT_PATTERNS:
        text = pattern.sub(replacement, text)
    return text


class FeedbackRecord(BaseModel):
    """One human feedback record stored out-of-band from live inference context."""

    id: str = Field(default_factory=lambda: uuid4().hex)
    session_id: str
    entry_id: int | None = None
    rating: Literal["good", "bad"]
    note: str = ""
    taxonomy_hint: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class FileFeedbackStore:
    """Append-only JSONL store for out-of-band human feedback records."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.path = (
            self.root if self.root.suffix == ".jsonl" else self.root / "feedback.jsonl"
        )
        self._lock = asyncio.Lock()

    async def append(self, record: FeedbackRecord) -> FeedbackRecord:
        """Sanitize and persist ``record`` asynchronously to ``feedback.jsonl``."""
        sanitized = record.model_copy(update={"note": _redact_note(record.note)})
        line = json.dumps(sanitized.model_dump(mode="json"), sort_keys=True) + "\n"
        async with self._lock:
            await asyncio.to_thread(self._append_line, line)
        return sanitized

    async def list(
        self,
        *,
        session_id: str | None = None,
        rating: Literal["good", "bad"] | None = None,
    ) -> list[FeedbackRecord]:
        """Load persisted feedback records matching optional filters."""
        records = await asyncio.to_thread(self._read_all)
        return [
            rec
            for rec in records
            if (session_id is None or rec.session_id == session_id)
            and (rating is None or rec.rating == rating)
        ]

    def _append_line(self, line: str) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(line)

    def _read_all(self) -> list[FeedbackRecord]:
        if not self.path.exists():
            return []
        records: list[FeedbackRecord] = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            try:
                records.append(FeedbackRecord.model_validate_json(stripped))
            except ValidationError:
                continue
        return records

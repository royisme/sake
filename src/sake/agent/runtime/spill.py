"""Spill oversized tool output to workspace artifacts with TTL and quota GC."""

import asyncio
import re
import time
from pathlib import Path

from pydantic import BaseModel, Field

ARTIFACTS_DIR = Path(".sake") / "artifacts"
_UNSAFE_CHARS = re.compile(r"[^A-Za-z0-9._-]")


class SpillRef(BaseModel):
    """Pointer to the full text of a tool output that was spilled to disk."""

    artifact_path: str
    call_id: str
    session_id: str | None = None
    full_bytes: int
    preview_bytes: int
    line_count: int
    truncated: bool = True


class SpillPolicy(BaseModel):
    """Inline cap, preview split, and artifact quota for a SpillStore."""

    max_inline_bytes: int = Field(default=200_000, ge=1)
    head_ratio: float = Field(default=0.6, ge=0.1, le=0.9)
    max_total_bytes: int = Field(default=50 * 1024 * 1024, ge=1)
    max_age_seconds: int = Field(default=7 * 86400, ge=1)


class SpillGcStats(BaseModel):
    """Outcome of one artifact collection pass."""

    removed_files: int
    reclaimed_bytes: int
    remaining_bytes: int


def safe_call_id(call_id: str) -> str:
    return _UNSAFE_CHARS.sub("_", call_id) or "result"


def artifacts_root(workspace: Path) -> Path:
    return workspace / ARTIFACTS_DIR


def head_tail(text: str, max_bytes: int, head_ratio: float) -> tuple[str, str]:
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text, ""
    head_bytes = int(max_bytes * head_ratio)
    head = encoded[:head_bytes].decode("utf-8", errors="ignore")
    tail = encoded[-(max_bytes - head_bytes) :].decode("utf-8", errors="ignore")
    return head, tail


def persist(
    workspace: Path,
    call_id: str,
    text: str,
    session_id: str | None,
    policy: SpillPolicy,
) -> Path | None:
    root = artifacts_root(workspace)
    try:
        directory = root / safe_call_id(session_id or "default")
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{safe_call_id(call_id)}.txt"
        path.write_text(text, encoding="utf-8")
    except OSError:
        return None
    collect(root, policy, time.time())
    return path


def collect(root: Path, policy: SpillPolicy, now: float) -> SpillGcStats:
    removed = 0
    reclaimed = 0
    kept: list[tuple[float, int, Path]] = []
    try:
        candidates = [path for path in root.rglob("*.txt") if path.is_file()]
    except OSError:
        candidates = []
    for path in candidates:
        try:
            stat = path.stat()
        except OSError:
            continue
        if now - stat.st_mtime > policy.max_age_seconds:
            if _remove(path):
                removed += 1
                reclaimed += stat.st_size
        else:
            kept.append((stat.st_mtime, stat.st_size, path))
    kept.sort(key=lambda item: item[0])
    remaining = sum(size for _mtime, size, _path in kept)
    for _mtime, size, path in kept:
        if remaining <= policy.max_total_bytes:
            break
        if _remove(path):
            removed += 1
            reclaimed += size
            remaining -= size
    return SpillGcStats(
        removed_files=removed,
        reclaimed_bytes=reclaimed,
        remaining_bytes=remaining,
    )


def _remove(path: Path) -> bool:
    try:
        path.unlink()
    except OSError:
        return False
    return True


class SpillStore:
    """Cap tool output inline, spilling the full text to ``.sake/artifacts``."""

    def __init__(self, policy: SpillPolicy | None = None) -> None:
        self.policy = policy or SpillPolicy()

    async def spill(
        self,
        workspace: Path,
        call_id: str,
        text: str,
        *,
        session_id: str | None = None,
        max_bytes: int,
    ) -> tuple[str, SpillRef | None]:
        """Return the inline preview and the spill reference, or ``(text, None)``.

        Oversized text keeps a UTF-8 safe head and tail; the full text goes to
        ``.sake/artifacts/<session_id>/<call_id>.txt``. A failed write still
        returns the head preview and no reference.
        """
        if len(text.encode("utf-8")) <= max_bytes:
            return text, None
        head, tail = head_tail(text, max_bytes, self.policy.head_ratio)
        artifact = await asyncio.to_thread(
            persist, workspace, call_id, text, session_id, self.policy
        )
        if artifact is None:
            return head, None
        preview = (
            f"{head}\n\n[output truncated to {max_bytes} bytes; full "
            f"{len(text.encode('utf-8'))} bytes saved to {artifact} — use the "
            f"`read` tool on that path to view the rest.]\n\n{tail}"
        )
        return preview, SpillRef(
            artifact_path=str(artifact),
            call_id=call_id,
            session_id=session_id,
            full_bytes=len(text.encode("utf-8")),
            preview_bytes=len(preview.encode("utf-8")),
            line_count=len(text.splitlines()),
        )

    async def gc(self, workspace: Path) -> SpillGcStats:
        """Drop expired artifacts, then oldest ones until the quota is met."""
        try:
            return await asyncio.to_thread(
                collect, artifacts_root(workspace), self.policy, time.time()
            )
        except OSError:
            return SpillGcStats(removed_files=0, reclaimed_bytes=0, remaining_bytes=0)

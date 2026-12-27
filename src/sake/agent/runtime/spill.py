"""Spill oversized tool output to workspace artifacts with TTL and quota GC."""

import asyncio
import hashlib
import time
from collections.abc import Callable
from contextvars import ContextVar
from pathlib import Path

from pydantic import BaseModel

from sake.agent.runtime.spill_fs import (
    ARTIFACTS_DIR,
    SpillGcStats,
    SpillPolicy,
    artifacts_root,
    collect,
    head_tail,
    persist,
    safe_call_id,
)

# Inherited by stores nobody binds: the one inside run_code, and a sub-agent's.
PERSIST_GATE = ContextVar[Callable[[], bool]]("persist_gate", default=lambda: True)
SESSION_ID_PROVIDER = ContextVar[Callable[[], str | None]](
    "spill_session_id", default=lambda: None
)


class SpillRef(BaseModel):
    artifact_path: str
    call_id: str
    session_id: str | None = None
    full_bytes: int
    preview_bytes: int
    line_count: int
    preview_sha256: str = ""
    full_sha256: str = ""
    truncated: bool = True


class SpillStore:
    def __init__(self, policy: SpillPolicy | None = None) -> None:
        self.policy = policy or SpillPolicy()
        self.can_persist: Callable[[], bool] = lambda: True
        self.session_id_getter: Callable[[], str | None] = lambda: None

    def gate(self) -> Callable[[], bool]:
        outer = PERSIST_GATE.get()
        return lambda: self.can_persist() and outer()

    def session_provider(self) -> Callable[[], str | None]:
        outer = SESSION_ID_PROVIDER.get()

        def provide() -> str | None:
            bound = self.session_id_getter()
            return bound if bound is not None else outer()

        return provide

    def resolve_session_id(self, explicit: str | None = None) -> str | None:
        if explicit is not None:
            return explicit
        if (bound := self.session_id_getter()) is not None:
            return bound
        return SESSION_ID_PROVIDER.get()()

    async def spill(
        self,
        workspace: Path,
        call_id: str,
        text: str,
        *,
        session_id: str | None = None,
        max_bytes: int,
    ) -> tuple[str, SpillRef | None]:
        if len(full := text.encode("utf-8")) <= max_bytes:
            return text, None
        head, tail = head_tail(text, max_bytes, self.policy.head_ratio)
        note = f"output truncated to {max_bytes} bytes; full {len(full)} bytes"
        if not self.gate()():
            return f"{head}\n\n[{note} not saved: read-only session]\n\n{tail}", None
        resolved_sid = self.resolve_session_id(session_id)
        try:
            artifact = await asyncio.to_thread(
                persist, workspace, call_id, text, resolved_sid, self.policy
            )
        except OSError:
            artifact = None
        if artifact is None:
            omitted = len(full) - len(head.encode("utf-8")) - len(tail.encode("utf-8"))
            tag = f"{note}; {omitted} bytes omitted; not saved: spill write failed"
            return f"{head}\n\n[{tag}]\n\n{tail}", None
        preview = (
            f"{head}\n\n[{note} saved to {artifact} — use the "
            f"`read` tool on that path to view the rest.]\n\n{tail}"
        )
        raw_preview = preview.encode("utf-8")
        return preview, SpillRef(
            artifact_path=str(artifact),
            call_id=call_id,
            session_id=resolved_sid,
            full_bytes=len(full),
            preview_bytes=len(raw_preview),
            line_count=len(text.splitlines()),
            preview_sha256=hashlib.sha256(raw_preview).hexdigest(),
            full_sha256=hashlib.sha256(full).hexdigest(),
        )

    async def gc(self, workspace: Path) -> SpillGcStats:
        root = artifacts_root(workspace)
        base = workspace if root == workspace / ARTIFACTS_DIR else root.parent
        return await asyncio.to_thread(
            collect, root, self.policy, time.time(), workspace=base
        )


__all__ = [
    "ARTIFACTS_DIR",
    "PERSIST_GATE",
    "SESSION_ID_PROVIDER",
    "SpillGcStats",
    "SpillPolicy",
    "SpillRef",
    "SpillStore",
    "artifacts_root",
    "collect",
    "head_tail",
    "persist",
    "safe_call_id",
]

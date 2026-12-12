"""Crash-loop guard: what a restart does with sessions the last run interrupted.

The controller keeps one JSON liveness marker for the host process. A run is
*settled* once it has lived ``settle_seconds``; a run that keeps dying inside
that window escalates to ``ignore`` so a broken start can never re-arm itself
into an infinite restart loop. Marker DTOs are plain JSON/Pydantic so any
front-end (TUI, server, web control plane) can render them.
"""

from __future__ import annotations

import asyncio
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

ResumeAction = Literal["resume", "ask", "ignore"]


class AutoResumePolicy(BaseModel):
    """Thresholds deciding what a restart does with interrupted sessions."""

    settle_seconds: float = 60.0
    settled_action: ResumeAction = "resume"
    unsettled_action: ResumeAction = "ask"
    max_consecutive_unsettled: int = 3


class HostLifecycleMarker(BaseModel):
    """The liveness record one host process leaves on disk."""

    pid: int
    started_at: datetime
    settled_at: datetime | None = None
    clean_shutdown: bool = False
    consecutive_unsettled: int = 0
    interrupted_session_ids: list[str] = Field(default_factory=list)


class RecoveryDecision(BaseModel):
    """One interrupted session and what this restart should do with it."""

    session_id: str
    action: ResumeAction
    reason: str


class AutoResumeController:
    """Decides ``resume`` / ``ask`` / ``ignore`` from the previous marker.

    The previous run's marker is read on ``record_start`` and replaced with one
    describing the current process (still unsettled), so a crash before
    ``mark_settled`` is exactly what the next boot sees.
    """

    def __init__(
        self, marker_path: Path, policy: AutoResumePolicy | None = None
    ) -> None:
        self._path = Path(marker_path)
        self._policy = policy or AutoResumePolicy()
        self._previous: HostLifecycleMarker | None = None
        self._marker: HostLifecycleMarker | None = None
        self._booted = False

    @property
    def marker(self) -> HostLifecycleMarker | None:
        """This process's marker, or None before ``record_start``."""
        return self._marker

    async def record_start(self, now: datetime | None = None) -> HostLifecycleMarker:
        """Adopt the previous run's strike count, then declare this run unproven."""
        self._previous = await self._read()
        self._booted = True
        prior = self._previous
        self._marker = HostLifecycleMarker(
            pid=os.getpid(),
            started_at=_aware(now),
            consecutive_unsettled=prior.consecutive_unsettled if prior else 0,
            interrupted_session_ids=list(prior.interrupted_session_ids)
            if prior
            else [],
        )
        await self._write(self._marker)
        return self._marker

    async def mark_settled(self, now: datetime | None = None) -> None:
        """Settle the run once it has outlived ``settle_seconds``."""
        marker = self._marker
        if marker is None or marker.settled_at is not None:
            return
        moment = _aware(now)
        if (moment - _aware(marker.started_at)).total_seconds() < (
            self._policy.settle_seconds
        ):
            return
        self._marker = marker.model_copy(
            update={"settled_at": moment, "consecutive_unsettled": 0}
        )
        await self._write(self._marker)

    async def record_clean_shutdown(self, now: datetime | None = None) -> None:
        """Mark a deliberate exit: the next start needs no confirmation."""
        marker = self._marker
        if marker is None:
            return
        self._marker = marker.model_copy(
            update={
                "clean_shutdown": True,
                "settled_at": _aware(now),
                "consecutive_unsettled": 0,
                "interrupted_session_ids": [],
            }
        )
        await self._write(self._marker)

    async def record_active_sessions(self, session_ids: list[str]) -> None:
        """Remember the live sessions so a crash knows what to recover."""
        marker = self._marker
        if marker is None:
            return
        self._marker = marker.model_copy(
            update={"interrupted_session_ids": list(session_ids)}
        )
        await self._write(self._marker)

    async def plan_recovery(
        self, interrupted_sessions: list[str], now: datetime | None = None
    ) -> list[RecoveryDecision]:
        """One decision per interrupted session, for the front-end to act on."""
        if not interrupted_sessions:
            return []
        prior = self._previous if self._booted else await self._read()
        action, reason = await self._decide(prior, _aware(now))
        return [
            RecoveryDecision(session_id=session_id, action=action, reason=reason)
            for session_id in interrupted_sessions
        ]

    async def _decide(
        self, prior: HostLifecycleMarker | None, now: datetime
    ) -> tuple[ResumeAction, str]:
        policy = self._policy
        if prior is None:
            return policy.settled_action, "no previous host marker"
        if prior.clean_shutdown or prior.settled_at is not None:
            return policy.settled_action, "previous host settled"
        lived = (now - _aware(prior.started_at)).total_seconds()
        if lived >= policy.settle_seconds:
            return policy.settled_action, f"previous host lived {lived:.0f}s"
        strikes = prior.consecutive_unsettled + 1
        await self._bump(strikes)
        if strikes >= policy.max_consecutive_unsettled:
            return "ignore", f"crash loop: {strikes} exits inside the settle window"
        return policy.unsettled_action, (
            f"previous host exited {lived:.0f}s after start ({strikes}x)"
        )

    async def _bump(self, strikes: int) -> None:
        marker = self._marker
        if marker is None:
            return
        self._marker = marker.model_copy(update={"consecutive_unsettled": strikes})
        await self._write(self._marker)

    async def _read(self) -> HostLifecycleMarker | None:
        return await asyncio.to_thread(self._read_sync)

    def _read_sync(self) -> HostLifecycleMarker | None:
        try:
            raw = self._path.read_text(encoding="utf-8")
            return HostLifecycleMarker.model_validate_json(raw)
        except (OSError, ValueError):
            return None

    async def _write(self, marker: HostLifecycleMarker) -> None:
        await asyncio.to_thread(self._write_sync, marker)

    def _write_sync(self, marker: HostLifecycleMarker) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(".tmp")
        tmp.write_text(marker.model_dump_json(indent=2), encoding="utf-8")
        os.replace(tmp, self._path)


def _aware(moment: datetime | None) -> datetime:
    if moment is None:
        return datetime.now(UTC)
    return moment.replace(tzinfo=UTC) if moment.tzinfo is None else moment

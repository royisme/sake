"""Bidirectional IPC budgets and worker RSS limits for ``run_code``."""

from __future__ import annotations

import asyncio
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

DEFAULT_WORKER_RSS_BYTES = 512 * 1024 * 1024
DEFAULT_MAX_FRAMES = 2000
DEFAULT_RSS_POLL_SECONDS = 1.0


class IpcBudgetError(ValueError):
    """An IPC frame or cumulative byte budget was exceeded."""


@dataclass(frozen=True)
class IpcLimits:
    """Per-direction frame/total budgets plus the worker RSS ceiling."""

    max_host_frame_bytes: int = 32 * 1024 * 1024
    max_worker_frame_bytes: int = 16 * 1024 * 1024
    max_host_total_bytes: int = 64 * 1024 * 1024
    max_worker_total_bytes: int = 16 * 1024 * 1024
    max_frames: int = DEFAULT_MAX_FRAMES
    max_worker_rss_bytes: int = DEFAULT_WORKER_RSS_BYTES
    rss_poll_seconds: float = DEFAULT_RSS_POLL_SECONDS

    def __post_init__(self) -> None:
        for name in (
            "max_host_frame_bytes",
            "max_worker_frame_bytes",
            "max_host_total_bytes",
            "max_worker_total_bytes",
            "max_frames",
            "max_worker_rss_bytes",
        ):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.rss_poll_seconds <= 0:
            raise ValueError("rss_poll_seconds must be positive")


def resolve_limits(
    ipc_limits: IpcLimits | None,
    *,
    max_frames: int,
    max_worker_total_bytes: int,
    max_worker_rss_bytes: int = DEFAULT_WORKER_RSS_BYTES,
) -> IpcLimits:
    """Return the explicit limits, else build them from legacy talk kwargs."""
    if ipc_limits is not None:
        return ipc_limits
    return IpcLimits(
        max_frames=max_frames,
        max_worker_total_bytes=max_worker_total_bytes,
        max_worker_rss_bytes=max_worker_rss_bytes,
    )


class DirectionBudget:
    """Frame-count and cumulative-byte accounting for one IPC direction."""

    def __init__(self, limits: IpcLimits, direction: Literal["host", "worker"]) -> None:
        self._limits = limits
        self._direction = direction
        self.frames = 0
        self.total_bytes = 0

    @property
    def _label(self) -> str:
        return "host->worker" if self._direction == "host" else "worker->host"

    def charge(self, nbytes: int) -> None:
        """Count one frame, raising :class:`IpcBudgetError` over budget."""
        limits = self._limits
        max_frame = (
            limits.max_host_frame_bytes
            if self._direction == "host"
            else limits.max_worker_frame_bytes
        )
        max_total = (
            limits.max_host_total_bytes
            if self._direction == "host"
            else limits.max_worker_total_bytes
        )
        self.frames += 1
        self.total_bytes += nbytes
        if nbytes > max_frame:
            raise IpcBudgetError(
                f"{self._label} frame of {nbytes} B exceeds limit {max_frame} B"
            )
        if self.frames > limits.max_frames or self.total_bytes > max_total:
            raise IpcBudgetError(
                f"{self._label} budget exceeded "
                f"({self.frames} frames, {self.total_bytes} B; "
                f"limits {limits.max_frames} frames, {max_total} B)"
            )


def frame_nbytes(payload: Any) -> int:
    """Return the encoded size of one newline-delimited JSON frame."""
    return len(json.dumps(payload, allow_nan=False).encode("utf-8")) + 1


def process_rss_bytes(pid: int) -> int | None:
    """Return resident set size in bytes for ``pid``, or None if unknown."""
    if pid <= 0:
        return None
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    try:
        proc = subprocess.run(
            ["ps", "-o", "rss=", "-p", str(pid)],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    text = proc.stdout.strip()
    return int(text) * 1024 if text.isdigit() else None


async def exceeded_rss(pid: int, limits: IpcLimits) -> int | None:
    """Return the worker RSS when it exceeds the ceiling, else None."""
    rss = await asyncio.to_thread(process_rss_bytes, pid)
    return rss if rss is not None and rss > limits.max_worker_rss_bytes else None

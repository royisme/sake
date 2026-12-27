"""Background job manager with OutputRing and incremental modelCursor reads."""

from __future__ import annotations

import asyncio
import os
import signal
import uuid
from asyncio.subprocess import DEVNULL, PIPE, STDOUT
from collections.abc import Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel

from sake.agent.runtime.spill import artifacts_root
from sake.capability.tools.shell import resolve_shell

DEFAULT_MAX_LOG_BYTES = 10 * 1024 * 1024


class JobLimitError(Exception):
    """Raised when an owner exceeds max_concurrent_per_owner."""


class JobStatus(StrEnum):
    RUNNING = "running"
    EXITED = "exited"
    KILLED = "killed"
    FAILED = "failed"


class JobSummary(BaseModel):
    job_id: str
    owner_id: str
    command: str
    status: JobStatus = JobStatus.RUNNING
    pid: int | None = None
    exit_code: int | None = None
    started_at: datetime
    ended_at: datetime | None = None
    total_bytes: int = 0
    unread_bytes: int = 0
    spill_path: str | None = None


class JobOutputChunk(BaseModel):
    job_id: str
    status: JobStatus
    exit_code: int | None
    cursor: int
    next_cursor: int
    dropped_bytes: int
    content: str
    has_more: bool
    spill_path: str | None


class OutputRing:
    """Bounded byte ring with absolute offsets, modelCursor reads, and spill log."""

    def __init__(
        self,
        active_limit: int = 256 * 1024,
        finished_limit: int = 16 * 1024,
        spill_path: Path | None = None,
        max_log_bytes: int = DEFAULT_MAX_LOG_BYTES,
    ) -> None:
        if min(active_limit, finished_limit, max_log_bytes) < 1:
            raise ValueError("ring limits must be >= 1")
        self.limit, self._finished_limit = active_limit, finished_limit
        self._spill_file = spill_path
        self.spill_path = str(spill_path) if spill_path else None
        self._max_log_bytes = max_log_bytes
        self._spill_bytes = 0
        self._spill_closed = False
        self._buf, self._lock = bytearray(), asyncio.Lock()
        self.total_bytes = self.start_offset = self.model_cursor = 0

    async def append(self, data: bytes) -> None:
        if not data:
            return
        async with self._lock:
            self.total_bytes += len(data)
            self._buf.extend(data[-self.limit :] if len(data) > self.limit else data)
            self._trim()
            await self._append_to_spill(data)

    async def _append_to_spill(self, data: bytes) -> None:
        if self._spill_file is None or self._spill_closed:
            return
        remaining = self._max_log_bytes - self._spill_bytes
        chunk = data[:remaining] if len(data) > remaining else data
        reached_cap = len(data) > remaining
        notice = (
            f"\n[log truncated at {self._max_log_bytes} bytes]\n".encode()
            if reached_cap
            else b""
        )
        if reached_cap:
            self._spill_closed = True
        try:
            await asyncio.to_thread(_append_spill, self._spill_file, chunk + notice)
        except OSError:
            self._spill_file = self.spill_path = None
            return
        self._spill_bytes += len(chunk)

    def shrink(self) -> None:
        self.limit = min(self.limit, self._finished_limit)
        self._trim()

    def read(
        self,
        cursor: int | None = None,
        max_bytes: int = 16_384,
        advance_cursor: bool = True,
    ) -> tuple[int, int, int, str, bool]:
        if max_bytes < 1 or (cursor is not None and cursor < 0):
            raise ValueError("max_bytes must be >= 1 and cursor must be >= 0")
        req = min(self.model_cursor if cursor is None else cursor, self.total_bytes)
        eff = max(req, self.start_offset)
        rel = eff - self.start_offset
        end = cut = min(len(self._buf), rel + max_bytes)
        while rel < cut < len(self._buf) and (self._buf[cut] & 0xC0) == 0x80:
            cut -= 1
        end = cut if cut > rel else end
        nxt = self.start_offset + end
        if advance_cursor:
            self.model_cursor = nxt
        text = bytes(self._buf[rel:end]).decode("utf-8", "replace")
        return eff, nxt, eff - req, text, nxt < self.total_bytes

    def _trim(self) -> None:
        if (excess := len(self._buf) - self.limit) > 0:
            del self._buf[:excess]
        self.start_offset = self.total_bytes - len(self._buf)


@dataclass
class _Job:
    info: JobSummary
    proc: asyncio.subprocess.Process
    ring: OutputRing
    killed: bool = False
    done: asyncio.Event = field(default_factory=asyncio.Event)
    task: asyncio.Task[None] | None = None

    def summary(self) -> JobSummary:
        r = self.ring
        self.info.total_bytes = r.total_bytes
        self.info.unread_bytes = max(0, r.total_bytes - r.model_cursor)
        self.info.spill_path = r.spill_path
        return self.info.model_copy()


class LocalJobManager:
    """Manage local background shell jobs with per-owner quotas and ring output."""

    def __init__(
        self,
        workspace: Path,
        *,
        max_concurrent_per_owner: int = 10,
        active_ring_bytes: int = 256 * 1024,
        finished_ring_bytes: int = 16 * 1024,
        max_log_bytes: int = DEFAULT_MAX_LOG_BYTES,
    ) -> None:
        if (
            min(
                max_concurrent_per_owner,
                active_ring_bytes,
                finished_ring_bytes,
                max_log_bytes,
            )
            < 1
        ):
            raise ValueError("concurrency and ring byte limits must be >= 1")
        self._workspace = Path(workspace).resolve()
        self._max_concurrent = max_concurrent_per_owner
        self._ring_limits = (active_ring_bytes, finished_ring_bytes)
        self._max_log_bytes = max_log_bytes
        self._jobs: dict[str, _Job] = {}
        self._starting: dict[str, int] = {}
        self._listeners: list[Callable[[], None]] = []

    def add_listener(self, callback: Callable[[], None]) -> None:
        """Subscribe to job start/exit status changes."""
        if callback not in self._listeners:
            self._listeners.append(callback)

    def remove_listener(self, callback: Callable[[], None]) -> None:
        """Unsubscribe a previously registered status listener."""
        with suppress(ValueError):
            self._listeners.remove(callback)

    def _notify(self) -> None:
        for callback in list(self._listeners):
            with suppress(Exception):
                callback()

    def active_count(self, *, owner_id: str | None = None) -> int:
        """Return the number of currently running background jobs."""
        return sum(
            1
            for rec in self._jobs.values()
            if rec.info.status is JobStatus.RUNNING
            and owner_id in (None, rec.info.owner_id)
        )

    def _check_quota(self, owner_id: str) -> None:
        active = self._starting.get(owner_id, 0) + self.active_count(owner_id=owner_id)
        if active >= self._max_concurrent:
            raise JobLimitError(f"owner {owner_id!r} reached max jobs")

    async def start(
        self,
        command: str,
        *,
        owner_id: str = "default",
        cwd: Path | None = None,
        env: Mapping[str, str] | None = None,
    ) -> JobSummary:
        if not command.strip():
            raise ValueError("command must not be blank")
        self._check_quota(owner_id)
        job_id = f"job-{uuid.uuid4().hex[:12]}"
        spill = artifacts_root(self._workspace) / "jobs" / f"{job_id}.log"
        self._starting[owner_id] = self._starting.get(owner_id, 0) + 1
        try:
            proc = await asyncio.create_subprocess_exec(
                resolve_shell(),
                "-c",
                command,
                cwd=str(self._workspace / cwd if cwd else self._workspace),
                env=None if env is None else {**os.environ, **env},
                stdin=DEVNULL,
                stdout=PIPE,
                stderr=STDOUT,
                start_new_session=True,
            )
            ring = OutputRing(
                *self._ring_limits,
                spill_path=spill,
                max_log_bytes=self._max_log_bytes,
            )
            info = JobSummary(
                job_id=job_id,
                owner_id=owner_id,
                command=command,
                pid=proc.pid,
                started_at=datetime.now(UTC),
                spill_path=ring.spill_path,
            )
            rec = _Job(info, proc, ring)
            self._jobs[job_id] = rec
            rec.task = asyncio.create_task(self._monitor(rec))
        finally:
            self._starting[owner_id] -= 1
        self._notify()
        return rec.summary()

    async def adopt(
        self,
        proc: asyncio.subprocess.Process,
        command: str,
        *,
        owner_id: str = "default",
        initial_output: bytes = b"",
    ) -> JobSummary:
        """Adopt an already-running subprocess detached from a foreground tool."""
        self._check_quota(owner_id)
        job_id = f"job-{uuid.uuid4().hex[:12]}"
        spill = artifacts_root(self._workspace) / "jobs" / f"{job_id}.log"
        ring = OutputRing(
            *self._ring_limits, spill_path=spill, max_log_bytes=self._max_log_bytes
        )
        if initial_output:
            await ring.append(initial_output)
        info = JobSummary(
            job_id=job_id,
            owner_id=owner_id,
            command=command,
            pid=proc.pid,
            started_at=datetime.now(UTC),
            spill_path=ring.spill_path,
        )
        rec = _Job(info, proc, ring)
        self._jobs[job_id] = rec
        rec.task = asyncio.create_task(self._monitor(rec))
        self._notify()
        return rec.summary()

    async def read_output(
        self,
        job_id: str,
        *,
        cursor: int | None = None,
        max_bytes: int = 16_384,
        advance_cursor: bool = True,
    ) -> JobOutputChunk:
        rec = self._jobs[job_id]
        cur, nxt, drop, text, more = rec.ring.read(cursor, max_bytes, advance_cursor)
        return JobOutputChunk(
            job_id=rec.info.job_id,
            status=rec.info.status,
            exit_code=rec.info.exit_code,
            cursor=cur,
            next_cursor=nxt,
            dropped_bytes=drop,
            content=text,
            has_more=more,
            spill_path=rec.ring.spill_path,
        )

    async def wait(self, job_id: str, *, timeout_seconds: float = 30.0) -> JobSummary:
        if timeout_seconds < 0:
            raise ValueError("timeout_seconds must be >= 0")
        rec = self._jobs[job_id]
        with suppress(TimeoutError):
            await asyncio.wait_for(rec.done.wait(), timeout=timeout_seconds)
        return rec.summary()

    async def kill(self, job_id: str) -> JobSummary:
        rec = self._jobs[job_id]
        if rec.info.status is JobStatus.RUNNING:
            rec.killed = True
            _kill_group(rec.proc)
            await rec.done.wait()
        return rec.summary()

    def list_jobs(self, *, owner_id: str | None = None) -> list[JobSummary]:
        items = self._jobs.values()
        return [j.summary() for j in items if owner_id in (None, j.info.owner_id)]

    async def aclose(self) -> None:
        for rec in list(self._jobs.values()):
            if rec.info.status is JobStatus.RUNNING:
                rec.killed = True
                _kill_group(rec.proc)
        tasks = [r.task for r in self._jobs.values() if r.task and not r.task.done()]
        await asyncio.gather(*tasks, return_exceptions=True)

    async def _monitor(self, rec: _Job) -> None:
        proc = rec.proc

        async def _drain(stream: asyncio.StreamReader | None) -> None:
            if stream is None:
                return
            while chunk := await stream.read(8_192):
                await rec.ring.append(chunk)

        try:
            await asyncio.gather(_drain(proc.stdout), _drain(proc.stderr))
            code = rec.info.exit_code = await proc.wait()
            ok = JobStatus.EXITED if code == 0 else JobStatus.FAILED
            rec.info.status = JobStatus.KILLED if rec.killed else ok
        except asyncio.CancelledError:
            _kill_group(proc)
            rec.info.exit_code, rec.info.status = await proc.wait(), JobStatus.KILLED
            raise
        finally:
            rec.ring.shrink()
            rec.info.ended_at = datetime.now(UTC)
            rec.done.set()
            self._notify()


def _append_spill(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("ab") as fh:
        fh.write(data)


def _kill_group(proc: asyncio.subprocess.Process) -> None:
    with suppress(ProcessLookupError, PermissionError):
        os.killpg(proc.pid, signal.SIGKILL)

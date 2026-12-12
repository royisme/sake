"""Exclusive multi-process ownership lease for a swarm directory."""

from __future__ import annotations

import fcntl
from pathlib import Path
from typing import IO

from sake.swarm.types import SwarmLockError

LOCK_FILE_NAME = ".lock"


class SwarmFileLock:
    """Non-blocking ``flock`` lease; a second holder raises ``SwarmLockError``.

    Read-only inspection never acquires the lease; only mutating operations
    and ``stop``-releasing owners hold it.
    """

    def __init__(self, path: Path) -> None:
        self._path = path
        self._handle: IO[str] | None = None

    @property
    def path(self) -> Path:
        """The lock file this lease guards."""
        return self._path

    @property
    def held(self) -> bool:
        """True while this instance owns the lease."""
        return self._handle is not None

    def acquire(self) -> None:
        """Take the exclusive lease; idempotent while already held."""
        if self._handle is not None:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        handle = self._path.open("a+")
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            handle.close()
            raise SwarmLockError(
                f"swarm directory is owned by another process: {self._path}"
            ) from exc
        self._handle = handle

    def release(self) -> None:
        """Drop the lease so a second process can take over; idempotent."""
        handle = self._handle
        if handle is None:
            return
        self._handle = None
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        finally:
            handle.close()

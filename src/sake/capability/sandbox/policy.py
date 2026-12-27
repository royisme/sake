"""Sandbox policy, denial DTOs, and errors for OS-level command isolation."""

from __future__ import annotations

import os
from collections.abc import Awaitable, Callable
from enum import StrEnum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, field_validator

SANDBOX_DENIED = "SANDBOX_DENIED"
NO_BACKEND = "none"


class SandboxMode(StrEnum):
    """Isolation level requested for a command."""

    READ_ONLY = "read_only"
    WORKSPACE_WRITE = "workspace_write"
    DANGER_FULL_ACCESS = "danger_full_access"
    OFF = "off"


class SandboxDenialKind(StrEnum):
    """What the sandbox refused, as far as its error dialect reveals."""

    WRITE_DENIED = "write_denied"
    READ_DENIED = "read_denied"
    NETWORK_DENIED = "network_denied"
    PERMISSION_DENIED = "permission_denied"
    BACKEND_UNAVAILABLE = "backend_unavailable"
    PROFILE_REJECTED = "profile_rejected"


class SandboxDenial(BaseModel):
    """Structured diagnosis of one sandbox refusal."""

    backend: str
    kind: SandboxDenialKind
    message: str
    code: Literal["SANDBOX_DENIED"] = SANDBOX_DENIED
    matched_line: str = ""
    path: str | None = None
    returncode: int | None = None

    @property
    def summary(self) -> str:
        return f"{SANDBOX_DENIED}: {self.message}"


class SandboxPolicy(BaseModel):
    """Declarative isolation contract handed to a sandbox backend.

    ``read_only`` lets a command write nowhere; ``workspace_write`` adds
    ``workspace_root``, ``writable_roots``, and the temp dir; ``off`` and
    ``danger_full_access`` run the command unisolated by explicit choice.
    """

    model_config = ConfigDict(frozen=True)

    mode: SandboxMode = SandboxMode.READ_ONLY
    workspace_root: Path
    writable_roots: tuple[Path, ...] = ()
    deny_read_paths: tuple[Path, ...] = ()
    allow_network: bool = False
    allow_subprocess: bool = True
    allowed_exec_paths: tuple[Path, ...] = ()
    allow_read_paths: tuple[Path, ...] = ()
    allow_read_files: tuple[Path, ...] = ()
    fail_closed: bool = True

    @field_validator(
        "workspace_root",
        "writable_roots",
        "deny_read_paths",
        "allowed_exec_paths",
        "allow_read_paths",
        "allow_read_files",
    )
    @classmethod
    def _absolute(cls, value: Path | tuple[Path, ...]) -> Path | tuple[Path, ...]:
        paths = value if isinstance(value, tuple) else (value,)
        relative = [str(path) for path in paths if not path.is_absolute()]
        if relative:
            raise ValueError(f"sandbox paths must be absolute: {', '.join(relative)}")
        return value

    @property
    def needs_isolation(self) -> bool:
        return self.mode not in (SandboxMode.OFF, SandboxMode.DANGER_FULL_ACCESS)

    @property
    def write_roots(self) -> tuple[Path, ...]:
        """Canonical directories a command may modify (``workspace_write`` only)."""
        if self.mode is not SandboxMode.WORKSPACE_WRITE:
            return ()
        return _canonical_roots((self.workspace_root, *self.writable_roots))

    @property
    def unreadable_roots(self) -> tuple[Path, ...]:
        return _canonical_roots(self.deny_read_paths)

    @property
    def readable_roots(self) -> tuple[Path, ...]:
        return _canonical_roots(self.allow_read_paths)

    @property
    def readable_files(self) -> tuple[Path, ...]:
        return _canonical_roots(self.allow_read_files)

    @property
    def executable_paths(self) -> tuple[Path, ...]:
        paths: dict[str, Path] = {}
        for path in self.allowed_exec_paths:
            paths.setdefault(str(path), path)
            real = os.path.realpath(path)
            paths.setdefault(real, Path(real))
        return tuple(paths.values())


def _canonical_roots(paths: tuple[Path, ...]) -> tuple[Path, ...]:
    # Seatbelt and bwrap match real paths, so a symlinked spelling such as
    # /tmp would silently miss its /private/tmp target and deny the root itself.
    canonical: dict[str, Path] = {}
    for path in paths:
        real = os.path.realpath(path)
        canonical.setdefault(real, Path(real))
    return tuple(canonical.values())


class SandboxError(RuntimeError):
    """A command was refused because of the sandbox."""

    def __init__(self, denial: SandboxDenial) -> None:
        self.denial = denial
        super().__init__(denial.summary)


class SandboxDeniedError(SandboxError):
    """A running command hit a sandbox refusal."""


class SandboxUnavailableError(SandboxError):
    """No isolation backend could start for a fail-closed policy."""

    def __init__(self, reasons: tuple[str, ...]) -> None:
        self.reasons = reasons
        detail = "; ".join(reasons) or "no backend exists for this platform"
        super().__init__(
            SandboxDenial(
                backend=NO_BACKEND,
                kind=SandboxDenialKind.BACKEND_UNAVAILABLE,
                message=(
                    f"the OS sandbox could not start ({detail}); running "
                    "unsandboxed needs explicit one-time human approval"
                ),
                matched_line=reasons[-1] if reasons else "",
            )
        )


class ElevationRequest(BaseModel):
    """What a human approves: exactly one unsandboxed run of ``command``."""

    command: str
    denial: SandboxDenial


ElevationHook = Callable[[ElevationRequest], Awaitable[bool]]

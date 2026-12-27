"""Workspace access roots with explicit read-only grants outside the primary."""

from __future__ import annotations

import os
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, ConfigDict, field_validator

from sake.agent.tools.types import PathAction

__all__ = ["AccessRoots", "GrantKind", "PathAction", "ReadGrant"]


def path_confined(workspace: Path, target: Path) -> bool:
    """Return whether ``target`` stays under ``workspace`` without symlinks."""
    try:
        rel = target.relative_to(workspace)
    except ValueError:
        return False
    if not rel.parts:
        return False
    cur = workspace
    for part in rel.parts:
        if part in ("", ".", ".."):
            return False
        cur /= part
        if cur.is_symlink():
            return False
    root = Path(os.path.realpath(workspace))
    real = Path(os.path.realpath(target))
    return real.is_relative_to(root) and real != root


class GrantKind(StrEnum):
    """Whether an external read grant names one file or a directory subtree."""

    FILE = "file"
    DIR = "dir"


class ReadGrant(BaseModel):
    """One normalized read-only path outside the primary workspace."""

    model_config = ConfigDict(frozen=True)

    path: Path
    kind: GrantKind

    @field_validator("path", mode="before")
    @classmethod
    def _realpath(cls, value: Path | str) -> Path:
        return Path(os.path.realpath(value))


class AccessRoots(BaseModel):
    """Primary writable execution root plus optional external read-only roots."""

    model_config = ConfigDict(frozen=True)

    primary: Path
    read_grants: tuple[ReadGrant, ...] = ()

    @field_validator("primary", mode="before")
    @classmethod
    def _realpath(cls, value: Path | str) -> Path:
        return Path(os.path.realpath(value))

    @classmethod
    def from_workspace(cls, workspace: Path | str) -> AccessRoots:
        """Return workspace-only roots with no external read grants."""
        return cls(primary=Path(workspace))

    def check(self, raw_path: str, *, action: PathAction) -> Path | None:
        """Return the normalized path when ``action`` is allowed, else ``None``."""
        try:
            candidate = Path(raw_path).expanduser()
        except RuntimeError:
            return None
        if not candidate.is_absolute():
            candidate = self.primary / candidate
        resolved = Path(os.path.realpath(candidate))
        if resolved.is_relative_to(self.primary):
            return resolved
        if action is not PathAction.READ:
            return None
        for grant in self.read_grants:
            if grant.kind is GrantKind.FILE:
                if resolved == grant.path:
                    return resolved
            elif resolved.is_relative_to(grant.path):
                return resolved
        return None

    def with_grant(self, path: Path | str) -> AccessRoots:
        """Return roots with a deduplicated read-only grant for ``path``."""
        target = Path(path).expanduser()
        if not target.is_absolute():
            target = self.primary / target
        resolved = Path(os.path.realpath(target))
        kind = GrantKind.FILE if resolved.is_file() else GrantKind.DIR
        grant = ReadGrant(path=resolved, kind=kind)
        if grant in self.read_grants:
            return self
        kept = [g for g in self.read_grants if g.path != resolved]
        kept.append(grant)
        return self.model_copy(update={"read_grants": tuple(kept)})

    def describe(self) -> dict[str, list[str]]:
        """Return the allowed roots for denial payloads."""
        return {
            "workspace": [str(self.primary)],
            "read_only": [str(grant.path) for grant in self.read_grants],
        }

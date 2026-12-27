"""Shared swarm contracts: member state, member records, and typed errors."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Literal, Protocol

from pydantic import BaseModel, Field

from sake.capability.git_worktree import GitWorktreeError

# Member names double as @mention targets, so they must satisfy the mention
# grammar in ``swarm.board`` (lowercase, 1-24 chars).
NAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]{0,23}$")


class MemberState(StrEnum):
    """Swarm roster state of one member (distinct from ``HostRunStatus``)."""

    QUEUED = "queued"
    WORKING = "working"
    PARKING = "parking"
    WAITING = "waiting"
    STOPPED = "stopped"
    KILLED = "killed"


class SwarmMember(BaseModel):
    """One roster member: identity, delivery cursors, and park state."""

    name: str
    swarm_id: str
    owner_session_id: str
    session_id: str
    generation: int = 1
    role: Literal["coordinator", "worker"] = "worker"
    state: MemberState = MemberState.WAITING
    requested_model: str | None = None
    resolved_auth_profile: str | None = None
    resolved_model_id: str | None = None
    workspace_mode: Literal["inherit", "share"] = "inherit"
    git_common_dir: str | None = None
    base_sha: str | None = None
    target_ref: str | None = None
    worktree_path: str | None = None
    branch_name: str | None = None
    worktree_warning: str | None = None
    last_read_seq: int = 0
    delivered_seq: int = 0
    wait_since: int | None = None
    mentions_only: bool = True
    stop_reason: str | None = None
    pending_seqs: list[int] = Field(default_factory=list)
    state_changed_at: float = Field(default_factory=time.time)


class ParkIntent(BaseModel):
    """The park one running generation declared via ``swarm_wait``."""

    generation: int
    since: int
    mentions_only: bool


class RosterView(Protocol):
    """The member slice ``SwarmBoard`` needs to resolve mention routing."""

    def member_state(self, name: str) -> MemberState | None: ...

    def member_names(self) -> list[str]: ...


class SwarmError(Exception):
    """Base class for all swarm failures."""


class SwarmLimitError(SwarmError, ValueError):
    """A swarm capacity limit was exceeded."""


class SwarmMemberError(SwarmError, ValueError):
    """An invalid member operation: unknown, duplicate, or malformed name."""


class SwarmBoardError(SwarmError, ValueError):
    """An invalid board operation: oversized post or bad read bound."""


class SwarmLockError(SwarmError):
    """The swarm directory write lease is held by another process."""


class SwarmRosterError(SwarmError):
    """An invalid or unreadable ``roster.json`` snapshot."""


class WorktreeError(SwarmError, GitWorktreeError):
    """A worktree operation failed: bad repo, missing HEAD, or git exit."""


class WorktreeConfirmationError(WorktreeError):
    """A destructive discard ran without its human confirmation token."""


class WorktreeTokenStaleError(WorktreeError):
    """The worktree state changed after the discard token was issued."""


class WorktreeRecord(BaseModel):
    """Immutable identity of one managed worker worktree (roster-persisted)."""

    model_config = {"frozen": True}

    git_common_dir: str
    base_sha: str
    target_ref: str
    worktree_path: str
    branch_name: str


class WorktreeCreation(BaseModel):
    """The outcome of creating one managed worktree."""

    model_config = {"frozen": True}

    record: WorktreeRecord
    main_tree_dirty: bool
    warning: str | None


@dataclass(frozen=True)
class DiscardToken:
    """Human-confirmed binding re-verified immediately before a discard."""

    path: str
    branch: str
    sha: str
    dirty_summary: str


@dataclass
class RemovalResult:
    """What a removal did and why, for tool-layer reporting."""

    removed_worktree: bool
    removed_branch: bool
    path: str
    branch: str
    sha: str
    reason: str
    dirty_files: list[str] = field(default_factory=list)

    def describe(self) -> str:
        if self.removed_worktree or self.removed_branch:
            if self.removed_worktree and self.removed_branch:
                return (
                    f"worktree and branch removed ({self.reason}); "
                    f"was {self.branch} @ {self.sha}."
                )
            if self.removed_worktree:
                return (
                    f"worktree removed ({self.reason}); branch {self.branch} "
                    f"remains at {self.sha}"
                )
            return f"branch removed ({self.reason}); was {self.branch} @ {self.sha}."
        text = (
            f"worktree preserved at {self.path}\nbranch {self.branch} "
            f"preserved at {self.sha}\nreason: {self.reason}"
        )
        if self.dirty_files:
            text += "\ndirty files: " + ", ".join(self.dirty_files)
        return text

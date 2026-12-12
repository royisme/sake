"""Managed git worktrees for ``share`` workers."""

from __future__ import annotations

from pathlib import Path

from sake.capability.git_worktree import GitWorktreeError, GitWorktreeManager
from sake.swarm.types import (
    DiscardToken,
    RemovalResult,
    SwarmMember,
    WorktreeCreation,
    WorktreeError,
    WorktreeRecord,
)
from sake.swarm.worktree_discard import (
    discard_worktree,
    preview_token,
    to_git_record,
    to_removal_result,
)
from sake.swarm.worktree_ops import GitOps

__all__ = [
    "BRANCH_PREFIX",
    "DiscardToken",
    "RemovalResult",
    "WorktreeCreation",
    "WorktreeManager",
    "WorktreeRecord",
    "bind_member",
    "record_for",
]

BRANCH_PREFIX = "sake/swarm/"


def bind_member(member: SwarmMember, creation: WorktreeCreation) -> None:
    """Stamp a creation record and its dirty-main-tree warning onto a member."""
    member.workspace_mode = "share"
    for key, value in creation.record.model_dump().items():
        setattr(member, key, value)
    member.worktree_warning = creation.warning


def record_for(member: SwarmMember) -> WorktreeRecord | None:
    """The member's persisted worktree identity, or None without one."""
    if member.worktree_path is None or member.branch_name is None:
        return None
    return WorktreeRecord(
        git_common_dir=member.git_common_dir or "",
        base_sha=member.base_sha or "",
        target_ref=member.target_ref or "",
        worktree_path=member.worktree_path,
        branch_name=member.branch_name,
    )


class WorktreeManager:
    """Creates and losslessly removes managed ``sake/swarm`` worktrees."""

    def __init__(self, project_root: Path, worktrees_root: Path, swarm_id: str) -> None:
        self._git = GitOps(Path(project_root))
        self._worktrees = Path(worktrees_root)
        self._prefix = f"{BRANCH_PREFIX}{swarm_id}/"
        self._core = GitWorktreeManager(
            Path(project_root), self._worktrees, self._prefix, git=self._git
        )

    @property
    def worktrees_root(self) -> Path:
        """The managed worktrees directory for this swarm."""
        return self._worktrees

    def branch_for(self, worker_name: str) -> str:
        """The managed branch name for one worker."""
        return self._core.branch_for(worker_name)

    async def create(
        self, worker_name: str, *, target_ref: str | None = None
    ) -> WorktreeCreation:
        """Validate the repo, then check out ``HEAD`` into a new worktree."""
        try:
            creation = await self._core.create(worker_name, target_ref=target_ref)
        except WorktreeError:
            raise
        except GitWorktreeError as exc:
            raise WorktreeError(str(exc)) from exc
        return WorktreeCreation(
            record=WorktreeRecord(**creation.record.model_dump()),
            main_tree_dirty=creation.main_tree_dirty,
            warning=creation.warning,
        )

    async def safe_remove(self, record: WorktreeRecord) -> RemovalResult:
        """Remove worktree and branch only when clean and merged."""
        try:
            removal = await self._core.safe_remove(to_git_record(record))
        except WorktreeError:
            raise
        except GitWorktreeError as exc:
            raise WorktreeError(str(exc)) from exc
        return to_removal_result(removal)

    async def preview_discard(self, record: WorktreeRecord) -> DiscardToken:
        """Issue the human-confirmation token binding current worktree state."""
        return await preview_token(self._git, record)

    async def discard(
        self, record: WorktreeRecord, *, token: DiscardToken | None
    ) -> RemovalResult:
        """Remove worktree and branch destructively behind a live token."""
        return await discard_worktree(
            self._git, self._prefix, record, token=token, manager=self._core
        )

"""Gated destructive discard for swarm worktrees (delegates removal to capability)."""

from __future__ import annotations

from pathlib import Path

from sake.capability.git_worktree import (
    GitWorktreeError,
    GitWorktreeManager,
    GitWorktreeRecord,
    GitWorktreeRemoval,
)
from sake.swarm.types import (
    DiscardToken,
    RemovalResult,
    WorktreeConfirmationError,
    WorktreeError,
    WorktreeRecord,
    WorktreeTokenStaleError,
)
from sake.swarm.worktree_ops import SHORT_SHA, GitOps


def to_git_record(record: WorktreeRecord) -> GitWorktreeRecord:
    """Convert a swarm worktree record into a generic capability record."""
    return GitWorktreeRecord(
        git_common_dir=record.git_common_dir,
        base_sha=record.base_sha,
        target_ref=record.target_ref,
        worktree_path=record.worktree_path,
        branch_name=record.branch_name,
    )


def to_removal_result(removal: GitWorktreeRemoval) -> RemovalResult:
    """Convert a generic capability removal outcome to swarm ``RemovalResult``."""
    return RemovalResult(
        removed_worktree=removal.removed_worktree,
        removed_branch=removal.removed_branch,
        path=removal.worktree_path,
        branch=removal.branch_name,
        sha=removal.tip_sha or "",
        reason=removal.reason,
        dirty_files=list(removal.dirty_paths),
    )


async def preview_token(git: GitOps, record: WorktreeRecord) -> DiscardToken:
    """Issue the human-confirmation token binding current worktree state."""
    path = Path(record.worktree_path)
    sha = await git.head(cwd=path) if path.exists() else ""
    if not sha:
        sha = await git.branch_tip(record.branch_name)
    dirty = (await git.dirty(path)) if path.exists() else []
    return DiscardToken(
        record.worktree_path,
        record.branch_name,
        sha[:SHORT_SHA],
        "\n".join(dirty or []),
    )


async def discard_worktree(
    git: GitOps,
    prefix: str,
    record: WorktreeRecord,
    *,
    token: DiscardToken | None,
    manager: GitWorktreeManager | None = None,
) -> RemovalResult:
    """Remove worktree and branch destructively behind a live token."""
    if token is None:
        raise WorktreeConfirmationError(
            f"discard of {record.branch_name!r} requires a confirmation token"
        )
    if not record.branch_name.startswith(prefix):
        raise WorktreeError(
            f"refusing to discard branch outside {prefix!r}: {record.branch_name!r}"
        )
    path = Path(record.worktree_path)
    path_exists = path.exists()
    branch_exists = await git.branch_exists(record.branch_name)
    if path_exists or branch_exists:
        sha, dirty = "", []
        if path_exists:
            sha = await git.head(cwd=path)
            dirty = (await git.dirty(path)) or []
            if token.path != record.worktree_path or token.branch != record.branch_name:
                raise WorktreeTokenStaleError(
                    "discard token does not match the recorded worktree identity"
                )
        else:
            sha = await git.branch_tip(record.branch_name)
        short = sha[:SHORT_SHA]
        if token.sha != short or (
            path_exists and token.dirty_summary != "\n".join(dirty)
        ):
            raise WorktreeTokenStaleError(
                f"discard token stale: token sha {token.sha or '-'} "
                f"vs current {short or '-'}"
            )
    core = manager or GitWorktreeManager(git.root, path.parent, prefix, git=git)
    try:
        removal = await core.force_remove(to_git_record(record))
    except WorktreeError:
        raise
    except GitWorktreeError as exc:
        raise WorktreeError(str(exc)) from exc
    return to_removal_result(removal)

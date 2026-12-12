"""Swarm worktree git helper delegating to ``capability.git_worktree``."""

from __future__ import annotations

from pathlib import Path

from sake.capability.git_worktree import (
    GIT_TIMEOUT_SECONDS,
    SHORT_SHA,
    AsyncGitOps,
    GitWorktreeError,
    absolute_git_path,
)
from sake.swarm.types import WorktreeError

__all__ = ["GIT_TIMEOUT_SECONDS", "SHORT_SHA", "GitOps", "absolute"]

absolute = absolute_git_path


class GitOps(AsyncGitOps):
    """Swarm-typed async git helper normalizing errors to ``WorktreeError``."""

    async def run(self, *args: str, cwd: Path | None = None) -> tuple[int, str, str]:
        try:
            return await super().run(*args, cwd=cwd)
        except WorktreeError:
            raise
        except GitWorktreeError as exc:
            raise WorktreeError(str(exc)) from exc

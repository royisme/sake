"""Generic async git worktree isolation shared across capability, swarm, and eval."""

from __future__ import annotations

import shutil
from contextlib import suppress
from pathlib import Path

from sake.capability.git_ops import (
    GIT_TIMEOUT_SECONDS,
    SHORT_SHA,
    AsyncGitOps,
    GitWorktreeCreation,
    GitWorktreeError,
    GitWorktreeRecord,
    GitWorktreeRemoval,
    absolute_git_path,
    make_removal,
)

__all__ = [
    "GIT_TIMEOUT_SECONDS",
    "SHORT_SHA",
    "AsyncGitOps",
    "GitWorktreeCreation",
    "GitWorktreeError",
    "GitWorktreeManager",
    "GitWorktreeRecord",
    "GitWorktreeRemoval",
    "absolute_git_path",
]


class GitWorktreeManager:
    """Create, inspect, and safely or forcibly remove managed git worktrees."""

    def __init__(
        self,
        project_root: Path,
        worktrees_root: Path,
        branch_prefix: str,
        *,
        git: AsyncGitOps | None = None,
    ) -> None:
        self._git = git if git is not None else AsyncGitOps(Path(project_root))
        self._worktrees = Path(worktrees_root)
        self._prefix = (
            f"{branch_prefix}/"
            if branch_prefix and not branch_prefix.endswith("/")
            else branch_prefix
        )

    @property
    def worktrees_root(self) -> Path:
        return self._worktrees

    @property
    def branch_prefix(self) -> str:
        return self._prefix

    @property
    def git(self) -> AsyncGitOps:
        return self._git

    def branch_for(self, name: str) -> str:
        """Return the managed branch name for ``name``."""
        return f"{self._prefix}{name}"

    async def create(
        self,
        name: str,
        *,
        base_ref: str | None = None,
        target_ref: str | None = None,
    ) -> GitWorktreeCreation:
        """Validate repository preconditions and create an isolated worktree."""
        common = await self._git.rev_parse("--git-common-dir")
        if not common:
            raise GitWorktreeError(f"{self._git.root} is not a git repository")
        base_sha = (
            await self._git.head()
            if base_ref is None
            else await self._git.rev_parse(
                "--verify", "--quiet", f"{base_ref}^{{commit}}"
            )
        )
        if not base_sha:
            raise GitWorktreeError(
                f"{self._git.root} has no HEAD commit"
                if base_ref is None
                else f"cannot resolve base_ref {base_ref!r} in {self._git.root}"
            )
        if target_ref is None:
            target_ref = await self._git.symbolic_ref()
            if not target_ref:
                raise GitWorktreeError("main tree HEAD is detached; pass target_ref")
        branch = self.branch_for(name)
        if await self._git.branch_exists(branch):
            raise GitWorktreeError(f"branch already exists: {branch}")
        main_dirty = await self._git.dirty(self._git.root)
        warning = (
            "main tree has uncommitted changes; the worktree is a HEAD "
            f"snapshot ({base_sha[:SHORT_SHA]}) and excludes them"
            if main_dirty
            else None
        )
        path = self._worktrees / name
        path.parent.mkdir(parents=True, exist_ok=True)
        code, _, err = await self._git.run(
            "worktree", "add", "-b", branch, str(path), base_sha
        )
        if code != 0:
            await self._undo(path, branch)
            raise GitWorktreeError(f"git worktree add failed: {err.strip()}")
        return GitWorktreeCreation(
            record=GitWorktreeRecord(
                git_common_dir=absolute_git_path(self._git.root, common),
                base_sha=base_sha,
                target_ref=target_ref,
                worktree_path=str(path),
                branch_name=branch,
            ),
            main_tree_dirty=bool(main_dirty),
            warning=warning,
        )

    async def _undo(self, path: Path, branch: str) -> None:
        with suppress(OSError):
            shutil.rmtree(path)
        if (await self._git.run("branch", "-d", branch))[0] == 0:
            with suppress(OSError):
                path.parent.rmdir()

    async def _tip(self, record: GitWorktreeRecord, path: Path) -> str:
        tip = await self._git.branch_tip(record.branch_name)
        return tip if tip or not path.exists() else await self._git.head(cwd=path)

    async def _blocker(self, record: GitWorktreeRecord, path: Path) -> str | None:
        common = await self._git.rev_parse("--git-common-dir", cwd=path)
        if not common or absolute_git_path(path, common) != record.git_common_dir:
            return "identity-mismatch"
        if await self._git.is_locked(path):
            return "locked"
        if not await self._git.symbolic_ref(cwd=path):
            return "detached"
        return None

    async def _preserve(
        self,
        record: GitWorktreeRecord,
        path: Path,
        reason: str,
        tip: str = "",
        dirty: list[str] | None = None,
    ) -> GitWorktreeRemoval:
        resolved_tip = tip or await self._tip(record, path)
        if dirty is None:
            dirty = (await self._git.dirty(path)) if path.exists() else []
        return make_removal(
            record,
            removed_worktree=False,
            removed_branch=False,
            tip=resolved_tip,
            reason=reason,
            dirty=dirty or [],
        )

    async def _delete_branch(self, branch: str, exists: bool) -> bool:
        return exists and (await self._git.run("branch", "-D", branch))[0] == 0

    async def safe_remove(self, record: GitWorktreeRecord) -> GitWorktreeRemoval:
        """Remove worktree and branch only when clean and merged into ``target_ref``."""
        path = Path(record.worktree_path)
        if not record.branch_name.startswith(self._prefix):
            return await self._preserve(record, path, "identity-mismatch")
        branch_exists = await self._git.branch_exists(record.branch_name)
        path_exists = path.exists()
        if not branch_exists and not path_exists:
            return await self._preserve(record, path, "absent")
        if path_exists and (reason := await self._blocker(record, path)) is not None:
            return await self._preserve(record, path, reason)
        target_tip = await self._git.rev_parse("--verify", "--quiet", record.target_ref)
        if not target_tip:
            return await self._preserve(record, path, "target-moved")
        worker_tip = await self._tip(record, path)
        if not worker_tip:
            return await self._preserve(record, path, "missing-tip")
        dirty = (await self._git.dirty(path)) if path_exists else []
        if dirty is None:
            return await self._preserve(record, path, "git-error")
        if dirty:
            return await self._preserve(record, path, "dirty", worker_tip, dirty)
        if not await self._git.is_ancestor(worker_tip, target_tip):
            return await self._preserve(record, path, "unmerged", worker_tip, dirty)
        removed_worktree = True
        if path_exists:
            code, _, _ = await self._git.run("worktree", "remove", str(path))
            removed_worktree = code == 0
        elif branch_exists:
            await self._git.run("worktree", "prune")
        removed_branch = removed_worktree and await self._delete_branch(
            record.branch_name, branch_exists
        )
        merged_clean = removed_worktree and (removed_branch or not branch_exists)
        return make_removal(
            record,
            removed_worktree=removed_worktree,
            removed_branch=removed_branch,
            tip=worker_tip,
            reason="merged-clean" if merged_clean else "partial-removal",
            dirty=dirty,
        )

    async def force_remove(self, record: GitWorktreeRecord) -> GitWorktreeRemoval:
        """Forcibly remove a managed worktree and branch after prefix verification."""
        if not record.branch_name.startswith(self._prefix):
            msg = f"refusing to force-remove branch outside {self._prefix!r}"
            raise GitWorktreeError(f"{msg}: {record.branch_name!r}")
        path = Path(record.worktree_path)
        path_exists = path.exists()
        branch_exists = await self._git.branch_exists(record.branch_name)
        if not path_exists and not branch_exists:
            return await self._preserve(record, path, "absent")
        sha, dirty = "", []
        if path_exists:
            sha = await self._git.head(cwd=path)
            dirty = (await self._git.dirty(path)) or []
            if await self._git.is_locked(path):
                return await self._preserve(record, path, "locked", sha, dirty)
            removed_worktree = (
                await self._git.run("worktree", "remove", "--force", str(path))
            )[0] == 0
            if not removed_worktree and path.exists():
                shutil.rmtree(path)
                removed_worktree = not path.exists()
                await self._git.run("worktree", "prune")
        else:
            sha = await self._git.branch_tip(record.branch_name)
            await self._git.run("worktree", "prune")
            removed_worktree = False
        removed_branch = await self._delete_branch(record.branch_name, branch_exists)
        return make_removal(
            record,
            removed_worktree=removed_worktree,
            removed_branch=removed_branch,
            tip=sha,
            reason="discarded",
            dirty=dirty,
        )

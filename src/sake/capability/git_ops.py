"""Async git helpers and models for capability worktree management."""

from __future__ import annotations

import asyncio
import os
import signal
from contextlib import suppress
from pathlib import Path

from pydantic import BaseModel

GIT_TIMEOUT_SECONDS = 30.0
SHORT_SHA = 8


class GitWorktreeError(RuntimeError):
    """Raised when an async git worktree operation fails."""


class GitWorktreeRecord(BaseModel):
    """Immutable identity of one managed git worktree."""

    model_config = {"frozen": True}

    git_common_dir: str
    base_sha: str
    target_ref: str
    worktree_path: str
    branch_name: str


class GitWorktreeCreation(BaseModel):
    """Outcome of creating one managed git worktree."""

    model_config = {"frozen": True}

    record: GitWorktreeRecord
    main_tree_dirty: bool
    warning: str | None = None


class GitWorktreeRemoval(BaseModel):
    """Outcome and diagnostics of removing one managed git worktree."""

    model_config = {"frozen": True}

    removed_worktree: bool
    removed_branch: bool
    worktree_path: str
    branch_name: str
    tip_sha: str | None
    reason: str
    dirty_paths: tuple[str, ...] = ()


def make_removal(
    record: GitWorktreeRecord,
    *,
    removed_worktree: bool,
    removed_branch: bool,
    tip: str,
    reason: str,
    dirty: list[str] | tuple[str, ...] = (),
) -> GitWorktreeRemoval:
    """Build a ``GitWorktreeRemoval`` diagnostic summary."""
    return GitWorktreeRemoval(
        removed_worktree=removed_worktree,
        removed_branch=removed_branch,
        worktree_path=record.worktree_path,
        branch_name=record.branch_name,
        tip_sha=tip[:SHORT_SHA] or None,
        reason=reason,
        dirty_paths=tuple(dirty),
    )


def absolute_git_path(base: Path, value: str) -> str:
    """Canonicalize a possibly repo-relative git path against ``base``."""
    path = Path(value)
    if not path.is_absolute():
        path = base / path
    return os.path.realpath(path)


async def _killpg(process: asyncio.subprocess.Process) -> None:
    killpg = getattr(os, "killpg", None)
    if killpg is None:  # pragma: no cover
        process.kill()
    else:
        with suppress(ProcessLookupError):
            killpg(process.pid, signal.SIGKILL)
    await process.wait()


class AsyncGitOps:
    """Async git command helpers over one repository root."""

    def __init__(self, root: Path, timeout: float = GIT_TIMEOUT_SECONDS) -> None:
        self.root = Path(root)
        self.timeout = timeout

    async def run(self, *args: str, cwd: Path | None = None) -> tuple[int, str, str]:
        """Run one git command and return ``(returncode, stdout, stderr)``."""
        process = await asyncio.create_subprocess_exec(
            "git",
            "-C",
            str(cwd if cwd is not None else self.root),
            *args,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
        try:
            stdout, stderr = await asyncio.wait_for(
                process.communicate(), timeout=self.timeout
            )
        except TimeoutError:
            await _killpg(process)
            raise GitWorktreeError(
                f"git {' '.join(args)} timed out after {self.timeout:g}s"
            ) from None
        except asyncio.CancelledError:
            await _killpg(process)
            raise
        code = process.returncode
        return (
            code if code is not None else 1,
            stdout.decode("utf-8", "replace"),
            stderr.decode("utf-8", "replace"),
        )

    async def rev_parse(self, *args: str, cwd: Path | None = None) -> str:
        """Return stripped stdout of ``git rev-parse``, or ``""`` on failure."""
        code, out, _ = await self.run("rev-parse", *args, cwd=cwd)
        return out.strip() if code == 0 else ""

    async def head(self, cwd: Path | None = None) -> str:
        """Return HEAD commit sha, or ``""`` when HEAD is missing."""
        return await self.rev_parse("HEAD", cwd=cwd)

    async def branch_tip(self, branch: str) -> str:
        """Return branch tip sha, or ``""`` when the branch does not exist."""
        return await self.rev_parse("--verify", "--quiet", f"refs/heads/{branch}")

    async def branch_exists(self, branch: str) -> bool:
        """Return whether ``refs/heads/<branch>`` exists."""
        code, _, _ = await self.run(
            "show-ref", "--verify", "--quiet", f"refs/heads/{branch}"
        )
        return code == 0

    async def is_ancestor(self, ancestor: str, descendant: str) -> bool:
        """Return whether ``ancestor`` is an ancestor of ``descendant``."""
        code, _, _ = await self.run("merge-base", "--is-ancestor", ancestor, descendant)
        return code == 0

    async def is_locked(self, path: Path) -> bool:
        """Return whether ``git worktree lock`` marks ``path``."""
        code, out, _ = await self.run("worktree", "list", "--porcelain")
        if code != 0:
            return False
        target = os.path.realpath(str(path))
        for block in out.split("\n\n"):
            lines = block.splitlines()
            registered = lines[0].removeprefix("worktree ") if lines else ""
            if registered and os.path.realpath(registered) == target:
                return any(line.startswith("locked") for line in lines[1:])
        return False

    async def dirty(self, path: Path) -> list[str] | None:
        """Return porcelain status lines for ``path``, or ``None`` on git failure."""
        code, out, _ = await self.run("status", "--porcelain", cwd=path)
        if code != 0:
            return None
        return [line for line in out.splitlines() if line]

    async def symbolic_ref(self, cwd: Path | None = None) -> str:
        """Return the checked-out branch name, or ``""`` when HEAD is detached."""
        code, out, _ = await self.run("symbolic-ref", "--short", "HEAD", cwd=cwd)
        return out.strip() if code == 0 else ""

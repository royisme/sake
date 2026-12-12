"""Bounded workspace change summaries and presentable file validation."""

from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path

from pydantic import BaseModel, Field

from sake.capability.git_ops import AsyncGitOps, GitWorktreeError

DIFF_LIMIT_BYTES = 16_384
GIT_TIMEOUT_SECONDS = 10.0


class FileChangeSummary(BaseModel):
    """One changed workspace path."""

    path: str
    status: str
    insertions: int = 0
    deletions: int = 0
    byte_size: int | None = None


class WorkspaceChanges(BaseModel):
    """Bounded summary of every change relative to a base tree."""

    base_tree_sha: str | None = None
    files: list[FileChangeSummary] = Field(default_factory=list)
    total_files: int = 0
    total_insertions: int = 0
    total_deletions: int = 0
    diff_preview: str = ""
    truncated: bool = False
    timed_out: bool = False


class PresentedArtifact(BaseModel):
    """A workspace file cleared to be shown or attached to a deliverable."""

    path: str
    title: str | None = None
    byte_size: int
    sha256_prefix: str


async def capture_workspace_snapshot(workspace: Path) -> str | None:
    """Return a tree sha for the current tracked state, or ``None`` outside git.

    ``git stash create`` snapshots tracked modifications without touching the
    worktree, index, or stash list; a clean tree yields ``HEAD``.
    """
    ops = AsyncGitOps(workspace)
    head = await ops.head()
    if not head:
        return None
    code, out, _ = await ops.run("stash", "create")
    created = out.strip()
    return created if code == 0 and created else head


def _status_paths(output: str) -> list[tuple[str, str]]:
    pairs = []
    for line in output.splitlines():
        if len(line) < 4:
            continue
        path = line[3:]
        if " -> " in path:
            path = path.split(" -> ", 1)[1]
        pairs.append((line[:2].strip(), path))
    return pairs


def _apply_numstat(output: str, files: dict[str, FileChangeSummary]) -> None:
    for line in output.splitlines():
        parts = line.split("\t")
        if len(parts) != 3:
            continue
        insertions, deletions, path = parts
        summary = files.setdefault(path, FileChangeSummary(path=path, status="M"))
        summary.insertions = 0 if insertions == "-" else int(insertions)
        summary.deletions = 0 if deletions == "-" else int(deletions)


def _apply_untracked(files: dict[str, FileChangeSummary], root: Path) -> None:
    for summary in files.values():
        if summary.status != "??":
            continue
        try:
            data = (root / summary.path).read_bytes()
        except OSError:
            continue
        summary.byte_size = len(data)
        summary.insertions = data.count(b"\n") or len(data)


async def _collect(
    workspace: Path, changes: WorkspaceChanges, base_sha: str | None, max_diff: int
) -> WorkspaceChanges:
    ops = AsyncGitOps(workspace, timeout=GIT_TIMEOUT_SECONDS)
    base = base_sha or "HEAD"
    _, status, _ = await ops.run("status", "--porcelain", "--untracked-files=all")
    changes.files = [
        FileChangeSummary(path=path, status=status_code)
        for status_code, path in _status_paths(status)
    ]
    files = {summary.path: summary for summary in changes.files}
    _, numstat, _ = await ops.run("diff", "--numstat", base)
    _apply_numstat(numstat, files)
    await asyncio.to_thread(_apply_untracked, files, ops.root)
    _, diff, _ = await ops.run("diff", "--no-color", base)
    changes.diff_preview = diff[:max_diff]
    changes.truncated = len(diff) > max_diff
    return changes


async def compute_workspace_changes(
    workspace: Path,
    *,
    base_sha: str | None = None,
    max_diff_bytes: int = DIFF_LIMIT_BYTES,
    timeout_seconds: float = GIT_TIMEOUT_SECONDS,
) -> WorkspaceChanges:
    """Summarize workspace changes against ``base_sha``; degrade safely."""
    changes = WorkspaceChanges(base_tree_sha=base_sha)
    try:
        await asyncio.wait_for(
            _collect(Path(workspace), changes, base_sha, max_diff_bytes),
            timeout=timeout_seconds,
        )
    except TimeoutError:
        changes.timed_out = True
    except GitWorktreeError:
        pass
    changes.total_files = len(changes.files)
    changes.total_insertions = sum(f.insertions for f in changes.files)
    changes.total_deletions = sum(f.deletions for f in changes.files)
    return changes


async def validate_presentable_file(
    workspace: Path, rel_path: str | Path
) -> PresentedArtifact:
    """Validate a regular in-workspace file and fingerprint it.

    Raises:
        ValueError: the path escapes the workspace or is not a regular file.
    """
    root = Path(workspace).resolve()
    target = (root / rel_path).resolve()
    if target == root or not target.is_relative_to(root):
        raise ValueError(f"path escapes workspace: {rel_path}")
    if not target.is_file():
        raise ValueError(f"not a regular file: {rel_path}")
    data = await asyncio.to_thread(target.read_bytes)
    return PresentedArtifact(
        path=target.relative_to(root).as_posix(),
        byte_size=len(data),
        sha256_prefix=hashlib.sha256(data).hexdigest()[:12],
    )

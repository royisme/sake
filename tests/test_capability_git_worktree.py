"""Unit and integration tests for ``sake.capability.git_worktree``."""

from __future__ import annotations

import ast
import asyncio
import subprocess
from pathlib import Path
from typing import Any

import pytest

from sake.capability.git_worktree import (
    AsyncGitOps,
    GitWorktreeError,
    GitWorktreeManager,
    GitWorktreeRecord,
    absolute_git_path,
)

FORBIDDEN_PREFIXES = (
    "sake.host",
    "sake.swarm",
    "sake.app",
    "sake.server",
    "sake.eval",
    "sake.evolve",
)


def _git(repo: Path, *args: str) -> str:
    out = subprocess.run(["git", *args], cwd=str(repo), capture_output=True, text=True)
    assert out.returncode == 0, f"git {' '.join(args)} failed: {out.stderr}"
    return out.stdout.strip()


def _init_repo(root: Path, files: dict[str, str] | None = None) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    _git(root, "init", "-b", "main")
    _git(root, "config", "user.email", "qa@example.test")
    _git(root, "config", "user.name", "QA")
    _git(root, "config", "commit.gpgsign", "false")
    for name, body in (files or {"README.md": "base\n"}).items():
        (root / name).write_text(body, encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-m", "chore: base")
    return root


def _commit(repo: Path, filename: str, content: str, msg: str) -> str:
    (repo / filename).write_text(content, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", msg)
    return _git(repo, "rev-parse", "HEAD")


def test_capability_git_worktree_has_no_upward_imports() -> None:
    root = Path(__file__).resolve().parents[1] / "src" / "sake" / "capability"
    for filename in ("git_ops.py", "git_worktree.py"):
        tree = ast.parse((root / filename).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module, *(f"{node.module}.{a.name}" for a in node.names)]
            else:
                continue
            for mod in names:
                assert not any(
                    mod == p or mod.startswith(f"{p}.") for p in FORBIDDEN_PREFIXES
                ), f"{filename} imports forbidden module {mod}"


def test_absolute_git_path_resolves_relative_and_absolute(tmp_path: Path) -> None:
    sub = tmp_path / "repo" / ".git"
    sub.mkdir(parents=True)
    assert absolute_git_path(tmp_path / "repo", ".git") == str(sub.resolve())
    assert absolute_git_path(tmp_path / "repo", str(sub)) == str(sub.resolve())


@pytest.mark.asyncio
async def test_create_with_base_ref_and_dirty_main_tree(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path / "repo")
    first_sha = _git(repo, "rev-parse", "HEAD")
    _commit(repo, "second.txt", "two\n", "feat: second")
    (repo / "scratch.txt").write_text("dirty\n", encoding="utf-8")

    manager = GitWorktreeManager(repo, tmp_path / "wts", "sake/eval")
    assert manager.branch_prefix == "sake/eval/"
    assert manager.worktrees_root == tmp_path / "wts"
    assert manager.branch_for("case1") == "sake/eval/case1"

    creation = await manager.create("case1", base_ref=first_sha)
    assert creation.main_tree_dirty is True
    assert creation.warning is not None
    assert creation.record.base_sha == first_sha
    assert creation.record.target_ref == "main"
    assert creation.record.branch_name == "sake/eval/case1"
    wt_path = Path(creation.record.worktree_path)
    assert wt_path.is_dir()
    assert not (wt_path / "second.txt").exists()
    assert not (wt_path / "scratch.txt").exists()


@pytest.mark.asyncio
async def test_create_validates_preconditions_fail_closed(tmp_path: Path) -> None:
    non_repo = tmp_path / "plain"
    non_repo.mkdir()
    mgr_non = GitWorktreeManager(non_repo, tmp_path / "wts1", "sake/eval/")
    with pytest.raises(GitWorktreeError, match="not a git repository"):
        await mgr_non.create("a")

    empty_repo = tmp_path / "empty"
    empty_repo.mkdir()
    _git(empty_repo, "init", "-b", "main")
    mgr_empty = GitWorktreeManager(empty_repo, tmp_path / "wts2", "sake/eval/")
    with pytest.raises(GitWorktreeError, match="no HEAD commit"):
        await mgr_empty.create("a")

    repo = _init_repo(tmp_path / "repo")
    mgr = GitWorktreeManager(repo, tmp_path / "wts3", "sake/eval/")
    with pytest.raises(GitWorktreeError, match="cannot resolve base_ref"):
        await mgr.create("a", base_ref="refs/heads/missing")

    _git(repo, "checkout", "--detach")
    with pytest.raises(GitWorktreeError, match="detached"):
        await mgr.create("a")

    creation = await mgr.create("a", target_ref="main")
    with pytest.raises(GitWorktreeError, match="branch already exists"):
        await mgr.create("a", target_ref="main")

    occupied = tmp_path / "wts3" / "b"
    occupied.parent.mkdir(parents=True, exist_ok=True)
    occupied.write_text("file-blocking-dir", encoding="utf-8")
    with pytest.raises(GitWorktreeError, match="git worktree add failed"):
        await mgr.create("b", target_ref="main")
    assert not await mgr.git.branch_exists("sake/eval/b")

    res = await mgr.force_remove(creation.record)
    assert res.removed_worktree and res.removed_branch


@pytest.mark.asyncio
async def test_safe_remove_preserves_and_cleans_by_state(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path / "repo")
    mgr = GitWorktreeManager(repo, tmp_path / "wts", "sake/eval/")
    creation = await mgr.create("task")
    rec = creation.record
    wt = Path(rec.worktree_path)

    wrong_prefix = GitWorktreeRecord(
        git_common_dir=rec.git_common_dir,
        base_sha=rec.base_sha,
        target_ref=rec.target_ref,
        worktree_path=rec.worktree_path,
        branch_name="other/prefix/task",
    )
    assert (await mgr.safe_remove(wrong_prefix)).reason == "identity-mismatch"

    (wt / "untracked.txt").write_text("dirty\n", encoding="utf-8")
    dirty_res = await mgr.safe_remove(rec)
    assert dirty_res.reason == "dirty"
    assert not dirty_res.removed_worktree
    assert dirty_res.dirty_paths == ("?? untracked.txt",)
    (wt / "untracked.txt").unlink()

    _git(repo, "worktree", "lock", str(wt))
    assert (await mgr.safe_remove(rec)).reason == "locked"
    _git(repo, "worktree", "unlock", str(wt))

    tip = _commit(wt, "work.txt", "done\n", "feat: work")
    unmerged_res = await mgr.safe_remove(rec)
    assert unmerged_res.reason == "unmerged"
    assert unmerged_res.tip_sha == tip[:8]

    moved_target = rec.model_copy(update={"target_ref": "refs/heads/does-not-exist"})
    assert (await mgr.safe_remove(moved_target)).reason == "target-moved"

    _git(repo, "merge", "--ff-only", rec.branch_name)
    cleaned = await mgr.safe_remove(rec)
    assert cleaned.reason == "merged-clean"
    assert cleaned.removed_worktree is True
    assert cleaned.removed_branch is True
    assert not wt.exists()

    repeat = await mgr.safe_remove(rec)
    assert repeat.reason == "absent"
    assert not repeat.removed_worktree and not repeat.removed_branch


@pytest.mark.asyncio
async def test_force_remove_handles_foreign_locked_dirty_and_missing_dir(
    tmp_path: Path,
) -> None:
    repo = _init_repo(tmp_path / "repo")
    mgr = GitWorktreeManager(repo, tmp_path / "wts", "sake/eval/")
    foreign = GitWorktreeRecord(
        git_common_dir=str(repo / ".git"),
        base_sha=_git(repo, "rev-parse", "HEAD"),
        target_ref="main",
        worktree_path=str(tmp_path / "wts" / "foreign"),
        branch_name="main",
    )
    with pytest.raises(GitWorktreeError, match="refusing to force-remove"):
        await mgr.force_remove(foreign)

    c1 = await mgr.create("one")
    wt1 = Path(c1.record.worktree_path)
    (wt1 / "dirty.txt").write_text("scratch\n", encoding="utf-8")
    _git(repo, "worktree", "lock", str(wt1))
    locked_res = await mgr.force_remove(c1.record)
    assert locked_res.reason == "locked"
    assert not locked_res.removed_worktree
    _git(repo, "worktree", "unlock", str(wt1))

    discarded = await mgr.force_remove(c1.record)
    assert discarded.reason == "discarded"
    assert discarded.removed_worktree and discarded.removed_branch
    assert discarded.dirty_paths == ("?? dirty.txt",)
    assert not wt1.exists()
    assert await mgr.force_remove(c1.record) == (await mgr.safe_remove(c1.record))

    c2 = await mgr.create("two")
    wt2 = Path(c2.record.worktree_path)
    for item in sorted(wt2.rglob("*"), reverse=True):
        if item.is_file():
            item.unlink()
        elif item.is_dir():
            item.rmdir()
    wt2.rmdir()
    pruned = await mgr.force_remove(c2.record)
    assert pruned.reason == "discarded"
    assert pruned.removed_worktree is False
    assert pruned.removed_branch is True


@pytest.mark.asyncio
async def test_async_git_ops_timeout_kills_process_and_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_repo(tmp_path / "repo")

    class _HangingProcess:
        def __init__(self) -> None:
            self.pid = 999999
            self.returncode = -9
            self.killed = False

        async def communicate(self) -> tuple[bytes, bytes]:
            await asyncio.sleep(5)
            return b"", b""

        def kill(self) -> None:
            self.killed = True

        async def wait(self) -> int:
            return -9

    proc = _HangingProcess()

    async def _fake_exec(*_args: Any, **_kwargs: Any) -> _HangingProcess:
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_exec)
    ops = AsyncGitOps(repo, timeout=0.01)
    with pytest.raises(GitWorktreeError, match="timed out"):
        await ops.run("status")

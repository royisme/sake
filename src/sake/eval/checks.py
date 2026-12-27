"""Deterministic post-trial workspace check evaluators."""

from __future__ import annotations

import asyncio
import os
import re
import signal
from collections.abc import Awaitable, Sequence
from pathlib import Path
from typing import TypeVar

from sake.eval.models import DeterministicCheck

_POSIX = os.name == "posix"
_T = TypeVar("_T")


def resolve_within(root: Path, rel: str) -> Path:
    """Resolve ``rel`` inside ``root`` and reject path escapes."""
    base = root.resolve()
    target = (base / rel).resolve()
    target.relative_to(base)
    return target


async def _kill_group(proc: asyncio.subprocess.Process) -> None:
    """SIGKILL the whole process group so no descendant outlives the check."""
    try:
        if _POSIX:
            os.killpg(proc.pid, signal.SIGKILL)
        else:
            proc.kill()
    except ProcessLookupError:
        pass
    await asyncio.shield(proc.wait())


async def _spawn_command(
    worktree: Path, check: DeterministicCheck
) -> asyncio.subprocess.Process:
    return await asyncio.create_subprocess_shell(
        check.target,
        cwd=worktree,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=_POSIX,
    )


async def _await_uninterruptible(awaitable: Awaitable[_T]) -> _T:
    task = asyncio.ensure_future(awaitable)
    while True:
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            if task.done():
                return task.result()


async def _run_command(worktree: Path, check: DeterministicCheck) -> bool:
    spawn = asyncio.ensure_future(_spawn_command(worktree, check))
    try:
        proc = await asyncio.shield(spawn)
    except asyncio.CancelledError:
        proc = await _await_uninterruptible(spawn)
        await _await_uninterruptible(_kill_group(proc))
        raise
    try:
        stdout_b, _ = await asyncio.wait_for(
            proc.communicate(), timeout=check.timeout_seconds
        )
    except TimeoutError:
        await _kill_group(proc)
        return False
    except asyncio.CancelledError:
        await _await_uninterruptible(_kill_group(proc))
        raise
    if proc.returncode != 0:
        return False
    if check.expected is None:
        return True
    return check.expected in stdout_b.decode("utf-8", "replace")


def _check_file(worktree: Path, check: DeterministicCheck) -> bool:
    try:
        path = resolve_within(worktree, check.target)
    except ValueError:
        return False
    if check.kind == "file_exists":
        return path.exists()
    if not path.is_file():
        return False
    text, exp = path.read_text("utf-8", "replace"), check.expected or ""
    if check.kind == "file_contains":
        return exp in text
    if check.kind == "file_not_contains":
        return exp not in text
    return check.kind == "regex_match" and re.search(exp, text, re.M) is not None


async def evaluate_checks(
    worktree: Path, checks: Sequence[DeterministicCheck]
) -> dict[str, bool]:
    """Run all deterministic checks against ``worktree`` and return pass map."""
    results: dict[str, bool] = {}
    for c in checks:
        results[c.name] = (
            await _run_command(worktree, c)
            if c.kind == "command"
            else await asyncio.to_thread(_check_file, worktree, c)
        )
    return results

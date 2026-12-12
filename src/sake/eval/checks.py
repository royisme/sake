"""Deterministic post-trial workspace check evaluators."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Sequence
from pathlib import Path

from sake.eval.models import DeterministicCheck


def resolve_within(root: Path, rel: str) -> Path:
    """Resolve ``rel`` inside ``root`` and reject path escapes."""
    base = root.resolve()
    target = (base / rel).resolve()
    target.relative_to(base)
    return target


async def _run_command(worktree: Path, check: DeterministicCheck) -> bool:
    proc = await asyncio.create_subprocess_shell(
        check.target,
        cwd=worktree,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout_b, _ = await asyncio.wait_for(
            proc.communicate(), timeout=check.timeout_seconds
        )
    except TimeoutError:
        proc.kill()
        await proc.wait()
        return False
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

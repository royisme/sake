"""Verification command execution for harness workflows."""

import asyncio
import subprocess
import time
from pathlib import Path

from pydantic import BaseModel


class VerificationResult(BaseModel):
    """Bounded verification command result."""

    command: str
    exit_code: int
    stdout_tail: str
    stderr_tail: str
    duration_ms: int
    passed: bool


async def run_verification(
    commands: list[str],
    repo_root: Path,
) -> list[VerificationResult]:
    """Run configured verification commands sequentially in the repo root."""
    results = []
    for command in commands:
        results.append(await asyncio.to_thread(_run_command, command, repo_root))
    return results


def _run_command(command: str, repo_root: Path) -> VerificationResult:
    started = time.monotonic()
    result = subprocess.run(
        command,
        cwd=repo_root,
        shell=True,
        check=False,
        capture_output=True,
        text=True,
    )
    return VerificationResult(
        command=command,
        exit_code=result.returncode,
        stdout_tail=_tail(result.stdout),
        stderr_tail=_tail(result.stderr),
        duration_ms=int((time.monotonic() - started) * 1000),
        passed=result.returncode == 0,
    )


def _tail(text: str, limit: int = 4000) -> str:
    return text[-limit:]

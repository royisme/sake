"""Command checks must tear down their whole process group."""

from __future__ import annotations

import asyncio
import os
import time
from pathlib import Path

import pytest

from sake.eval import checks
from sake.eval.checks import evaluate_checks
from sake.eval.models import DeterministicCheck

pytestmark = pytest.mark.skipif(
    os.name != "posix", reason="process-group teardown is POSIX-only"
)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    return True


async def _wait_for_pid(path: Path, timeout: float = 5.0) -> int:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while True:
        text = path.read_text().strip() if path.exists() else ""
        if text:
            return int(text)
        if loop.time() > deadline:
            raise AssertionError(f"{path.name} was never written")
        await asyncio.sleep(0.02)


async def _assert_dead(pids: list[int], *, pgid: int, timeout: float = 5.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while any(_alive(pid) for pid in pids) or _group_alive(pgid):
        if loop.time() > deadline:
            alive = [p for p in pids if _alive(p)]
            raise AssertionError(f"survivors: {alive} group={_group_alive(pgid)}")
        await asyncio.sleep(0.05)


def _hanging_check(
    tmp_path: Path, *, timeout_seconds: float, wait: bool
) -> DeterministicCheck:
    child = tmp_path / "child.pid"
    parent = tmp_path / "parent.pid"
    tail = "; wait" if wait else ""
    target = f"sleep 30 & echo $! > {child}; echo $$ > {parent}{tail}"
    return DeterministicCheck(
        name="hang", kind="command", target=target, timeout_seconds=timeout_seconds
    )


@pytest.mark.asyncio
async def test_command_check_timeout_kills_whole_process_group(tmp_path: Path) -> None:
    check = _hanging_check(tmp_path, timeout_seconds=1.0, wait=True)
    task = asyncio.create_task(evaluate_checks(tmp_path, [check]))
    child_pid = await _wait_for_pid(tmp_path / "child.pid")
    parent_pid = await _wait_for_pid(tmp_path / "parent.pid")

    assert await task == {"hang": False}
    await _assert_dead([child_pid, parent_pid], pgid=parent_pid)


@pytest.mark.asyncio
async def test_command_check_cancellation_kills_whole_process_group(
    tmp_path: Path,
) -> None:
    check = _hanging_check(tmp_path, timeout_seconds=30.0, wait=True)
    task = asyncio.create_task(evaluate_checks(tmp_path, [check]))
    child_pid = await _wait_for_pid(tmp_path / "child.pid")
    parent_pid = await _wait_for_pid(tmp_path / "parent.pid")

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await _assert_dead([child_pid, parent_pid], pgid=parent_pid)


@pytest.mark.asyncio
async def test_command_check_cancel_during_spawn_kills_whole_process_group(
    tmp_path: Path,
) -> None:
    child = tmp_path / "child.pid"
    parent = tmp_path / "parent.pid"
    check = DeterministicCheck(
        name="spawn-race",
        kind="command",
        target=f"sleep 30 & echo $! > {child}; echo $$ > {parent}; wait",
        timeout_seconds=30.0,
    )
    task = asyncio.create_task(evaluate_checks(tmp_path, [check]))
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    deadline = time.monotonic() + 5.0
    child_pid = parent_pid = None
    while child_pid is None or parent_pid is None:
        assert time.monotonic() < deadline, "shell never wrote pid files"
        child_text = child.read_text().strip() if child.exists() else ""
        parent_text = parent.read_text().strip() if parent.exists() else ""
        child_pid = int(child_text) if child_text.isdigit() else None
        parent_pid = int(parent_text) if parent_text.isdigit() else None
        time.sleep(0.01)

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await _assert_dead([child_pid, parent_pid], pgid=parent_pid)


@pytest.mark.asyncio
async def test_command_check_timeout_kills_descendants_of_exited_shell(
    tmp_path: Path,
) -> None:
    check = _hanging_check(tmp_path, timeout_seconds=1.0, wait=False)
    task = asyncio.create_task(evaluate_checks(tmp_path, [check]))
    child_pid = await _wait_for_pid(tmp_path / "child.pid")
    parent_pid = await _wait_for_pid(tmp_path / "parent.pid")

    assert await task == {"hang": False}
    await _assert_dead([child_pid, parent_pid], pgid=parent_pid)


@pytest.mark.asyncio
async def test_command_check_cancel_after_timeout_is_not_swallowed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    marker = tmp_path / "second-ran"
    reaping = asyncio.Event()
    never = asyncio.Event()
    real_kill = checks._kill_group

    async def block_after_kill(proc: asyncio.subprocess.Process) -> None:
        await real_kill(proc)
        reaping.set()
        await never.wait()

    monkeypatch.setattr(checks, "_kill_group", block_after_kill)
    timed_out = DeterministicCheck(
        name="hang", kind="command", target="sleep 30", timeout_seconds=0.2
    )
    second = DeterministicCheck(
        name="second", kind="command", target=f"touch {marker}", timeout_seconds=5.0
    )
    task = asyncio.create_task(evaluate_checks(tmp_path, [timed_out, second]))
    try:
        await asyncio.wait_for(reaping.wait(), 5.0)
        task.cancel()
        done, _ = await asyncio.wait({task}, timeout=2.0)
        assert task in done
        with pytest.raises(asyncio.CancelledError):
            task.result()
        assert not marker.exists()
    finally:
        never.set()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_command_check_still_matches_expected_output(tmp_path: Path) -> None:
    check = DeterministicCheck(
        name="echo",
        kind="command",
        target="echo ready",
        expected="ready",
        timeout_seconds=10.0,
    )
    assert await evaluate_checks(tmp_path, [check]) == {"echo": True}

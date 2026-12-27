"""Tests for background job manager, OutputRing, modelCursor reads, and job tools."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

import pytest

from sake.agent.tools.registry import ToolRegistry
from sake.agent.tools.types import ToolExecutionError, ToolSideEffect
from sake.capability.jobs import (
    JobLimitError,
    JobStatus,
    LocalJobManager,
    OutputRing,
)
from sake.capability.tools.jobs import (
    JobKillInput,
    JobOutputInput,
    JobStartInput,
    JobWaitInput,
    create_job_tools,
)


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


async def _wait_pid_dead(pid: int, timeout: float = 2.0) -> bool:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        if not _pid_alive(pid):
            return True
        await asyncio.sleep(0.02)
    return not _pid_alive(pid)


async def _wait_for_output(
    manager: LocalJobManager,
    job_id: str,
    needle: str,
    timeout: float = 5.0,
) -> str:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    collected = ""
    while loop.time() < deadline:
        chunk = await manager.read_output(job_id)
        collected += chunk.content
        if needle in collected:
            return collected
        await asyncio.sleep(0.02)
    raise AssertionError(f"timed out waiting for {needle!r}; got {collected!r}")


async def test_output_ring_overflow_dropped_bytes_and_full_spill(
    tmp_path: Path,
) -> None:
    spill = tmp_path / ".sake" / "artifacts" / "jobs" / "ring-test.log"
    ring = OutputRing(active_limit=64, finished_limit=16, spill_path=spill)

    await ring.append(b"")
    assert ring.total_bytes == 0
    assert ring.read() == (0, 0, 0, "", False)

    payload_parts = [f"line-{i:03d}\n".encode() for i in range(20)]
    full_payload = b"".join(payload_parts)
    for part in payload_parts:
        await ring.append(part)

    assert ring.total_bytes == len(full_payload)
    assert ring.start_offset == len(full_payload) - 64
    assert spill.read_bytes() == full_payload

    cur, nxt, dropped, text, has_more = ring.read(max_bytes=20)
    assert dropped == ring.start_offset
    assert cur == ring.start_offset
    assert nxt == cur + 20
    assert has_more is True
    assert text == full_payload[cur:nxt].decode("utf-8")

    cur2, nxt2, dropped2, text2, has_more2 = ring.read(max_bytes=100)
    assert dropped2 == 0
    assert cur2 == nxt
    assert nxt2 == len(full_payload)
    assert has_more2 is False
    assert text + text2 == full_payload[-64:].decode("utf-8")

    assert ring.read() == (len(full_payload), len(full_payload), 0, "", False)

    peek_cur, peek_nxt, peek_drop, peek_text, _ = ring.read(
        cursor=0, max_bytes=10, advance_cursor=False
    )
    assert peek_drop == ring.start_offset
    assert peek_cur == ring.start_offset
    assert peek_nxt == ring.start_offset + 10
    assert len(peek_text) == 10
    assert ring.model_cursor == len(full_payload)

    ring.shrink()
    assert ring.limit == 16
    assert ring.start_offset == len(full_payload) - 16
    assert ring.read(cursor=0, advance_cursor=False)[3] == full_payload[-16:].decode()


async def test_output_ring_large_chunk_utf8_boundaries_and_spill_error(
    tmp_path: Path,
) -> None:
    bad_spill = tmp_path / "is-a-dir"
    bad_spill.mkdir()
    ring = OutputRing(active_limit=10, finished_limit=6, spill_path=bad_spill)

    await ring.append(b"0123456789abcdef")
    assert ring.total_bytes == 16
    assert ring.start_offset == 6
    assert ring.spill_path is None
    assert ring.read()[3] == "6789abcdef"

    utf8_ring = OutputRing(active_limit=64, finished_limit=16)
    await utf8_ring.append("你好世界".encode())
    c1 = utf8_ring.read(max_bytes=5)
    c2 = utf8_ring.read(max_bytes=5)
    c3 = utf8_ring.read(max_bytes=5)
    c4 = utf8_ring.read(max_bytes=5)
    assert c1[3] + c2[3] + c3[3] + c4[3] == "你好世界"
    assert (c1[4], c2[4], c3[4], c4[4]) == (True, True, True, False)

    tiny_ring = OutputRing(active_limit=64, finished_limit=16)
    await tiny_ring.append("你".encode())
    step = tiny_ring.read(max_bytes=1)
    assert step[1] == 1
    assert step[4] is True

    with pytest.raises(ValueError, match="ring limits"):
        OutputRing(active_limit=0)
    with pytest.raises(ValueError, match="max_bytes"):
        utf8_ring.read(max_bytes=0)
    with pytest.raises(ValueError, match="cursor"):
        utf8_ring.read(cursor=-1)


async def test_job_tools_lifecycle_incremental_read_and_post_exit_shrink(
    tmp_path: Path,
) -> None:
    manager = LocalJobManager(tmp_path)
    try:
        tools = create_job_tools(manager, owner_id="agent-1")
        registry = ToolRegistry(tools)
        assert registry.names() == ["job_start", "job_output", "job_wait", "job_kill"]
        assert registry.get("job_start").side_effect is ToolSideEffect.WRITE
        assert registry.get("job_output").side_effect is ToolSideEffect.READ
        assert registry.get("job_wait").side_effect is ToolSideEffect.READ
        assert registry.get("job_kill").side_effect is ToolSideEffect.WRITE
        assert len(registry.model_specs()) == 4

        gate = tmp_path / "go.flag"
        worker = tmp_path / "worker.py"
        worker.write_text(
            "import pathlib, time\n"
            "print('phase-one', flush=True)\n"
            f"p = pathlib.Path({str(gate)!r})\n"
            "while not p.exists():\n"
            "    time.sleep(0.02)\n"
            "print('A' * 24000 + 'TAIL-END', flush=True)\n",
            encoding="utf-8",
        )

        cmd = f"{sys.executable} -u {worker}"
        started = await registry.get("job_start").handler(JobStartInput(command=cmd))
        job_id = started.metadata["job_id"]
        assert started.metadata["status"] == "running"
        assert started.metadata["owner_id"] == "agent-1"
        assert json.dumps(started.metadata)

        first_seen = await _wait_for_output(manager, job_id, "phase-one\n")
        assert first_seen == "phase-one\n"

        empty_again = await registry.get("job_output").handler(
            JobOutputInput(job_id=job_id)
        )
        assert empty_again.metadata["content"] == ""
        assert empty_again.metadata["cursor"] == empty_again.metadata["next_cursor"]
        assert empty_again.metadata["dropped_bytes"] == 0
        assert "(no new output)" in empty_again.content

        gate.write_text("go", encoding="utf-8")
        waited = await registry.get("job_wait").handler(
            JobWaitInput(job_id=job_id, timeout_seconds=10.0)
        )
        assert waited.metadata["status"] == "exited"
        assert waited.metadata["exit_code"] == 0
        assert waited.metadata["total_bytes"] > 24_000
        spill_path = Path(waited.metadata["spill_path"])
        assert spill_path.is_file()

        after_exit = await registry.get("job_output").handler(
            JobOutputInput(job_id=job_id, max_bytes=32_768)
        )
        assert after_exit.metadata["status"] == "exited"
        assert after_exit.metadata["dropped_bytes"] > 0
        assert len(after_exit.metadata["content"].encode("utf-8")) == 16 * 1024
        assert after_exit.metadata["content"].endswith("TAIL-END\n")
        assert "[dropped " in after_exit.content
        assert str(spill_path) in after_exit.content

        full_log = spill_path.read_text(encoding="utf-8")
        assert full_log.startswith("phase-one\n")
        assert full_log.endswith("TAIL-END\n")
        assert len(full_log.encode("utf-8")) == waited.metadata["total_bytes"]

        drained = await registry.get("job_output").handler(
            JobOutputInput(job_id=job_id)
        )
        assert drained.metadata["content"] == ""
        assert drained.metadata["dropped_bytes"] == 0
        assert drained.metadata["has_more"] is False
    finally:
        await manager.aclose()


async def test_per_owner_concurrency_limit_and_listing(tmp_path: Path) -> None:
    manager = LocalJobManager(tmp_path, max_concurrent_per_owner=2)
    try:
        j1 = await manager.start("sleep 30", owner_id="alice")
        j2 = await manager.start("sleep 30", owner_id="alice")

        with pytest.raises(JobLimitError):
            await manager.start("sleep 30", owner_id="alice")

        tools = ToolRegistry(create_job_tools(manager, owner_id="alice"))
        with pytest.raises(ToolExecutionError) as exc_info:
            await tools.get("job_start").handler(JobStartInput(command="sleep 30"))
        assert exc_info.value.metadata["error"] == "JobLimitError"

        bob_job = await manager.start("sleep 30", owner_id="bob")
        assert bob_job.owner_id == "bob"

        assert len(manager.list_jobs()) == 3
        assert {j.job_id for j in manager.list_jobs(owner_id="alice")} == {
            j1.job_id,
            j2.job_id,
        }
        assert [j.job_id for j in manager.list_jobs(owner_id="bob")] == [bob_job.job_id]

        await manager.kill(j1.job_id)
        j3 = await manager.start("sleep 30", owner_id="alice")
        assert j3.status is JobStatus.RUNNING

        race_results = await asyncio.gather(
            *(manager.start("sleep 30", owner_id="carol") for _ in range(4)),
            return_exceptions=True,
        )
        ok_runs = [r for r in race_results if not isinstance(r, BaseException)]
        limit_errors = [r for r in race_results if isinstance(r, JobLimitError)]
        assert len(ok_runs) == 2
        assert len(limit_errors) == 2
    finally:
        await manager.aclose()


async def test_job_kill_terminates_process_group_with_no_zombies(
    tmp_path: Path,
) -> None:
    manager = LocalJobManager(tmp_path)
    try:
        tools = ToolRegistry(create_job_tools(manager))
        cmd = (
            f"{sys.executable} -u -c "
            '"import subprocess, sys, time; '
            "p = subprocess.Popen("
            "[sys.executable, '-c', 'import time; time.sleep(60)']); "
            "print(f'CHILD_PID={p.pid}', flush=True); "
            'time.sleep(60)"'
        )
        started = await tools.get("job_start").handler(JobStartInput(command=cmd))
        job_id = started.metadata["job_id"]
        leader_pid = started.metadata["pid"]

        out = await _wait_for_output(manager, job_id, "CHILD_PID=")
        child_pid = int(out.split("CHILD_PID=")[1].splitlines()[0].strip())
        assert _pid_alive(leader_pid)
        assert _pid_alive(child_pid)

        killed = await tools.get("job_kill").handler(JobKillInput(job_id=job_id))
        assert killed.metadata["status"] == "killed"
        assert killed.metadata["ended_at"] is not None

        assert not _pid_alive(leader_pid)
        assert await _wait_pid_dead(child_pid)

        killed_again = await manager.kill(job_id)
        assert killed_again.status is JobStatus.KILLED
    finally:
        await manager.aclose()


async def test_aclose_cleans_up_all_active_jobs_and_children(tmp_path: Path) -> None:
    manager = LocalJobManager(tmp_path)
    cmd = (
        f"{sys.executable} -u -c "
        '"import subprocess, sys, time; '
        "p = subprocess.Popen("
        "[sys.executable, '-c', 'import time; time.sleep(60)']); "
        "print(f'PID={p.pid}', flush=True); "
        'time.sleep(60)"'
    )
    j1 = await manager.start(cmd, owner_id="u1")
    j2 = await manager.start("sleep 60", owner_id="u2")

    out = await _wait_for_output(manager, j1.job_id, "PID=")
    child_pid = int(out.split("PID=")[1].splitlines()[0].strip())
    assert j1.pid is not None and j2.pid is not None
    assert _pid_alive(j1.pid)
    assert _pid_alive(child_pid)
    assert _pid_alive(j2.pid)

    await manager.aclose()
    await manager.aclose()

    statuses = {j.job_id: j.status for j in manager.list_jobs()}
    assert statuses == {j1.job_id: JobStatus.KILLED, j2.job_id: JobStatus.KILLED}
    assert await _wait_pid_dead(j1.pid)
    assert await _wait_pid_dead(child_pid)
    assert await _wait_pid_dead(j2.pid)


async def test_env_cwd_stderr_failure_timeout_and_error_paths(tmp_path: Path) -> None:
    sub = tmp_path / "subdir"
    sub.mkdir()
    manager = LocalJobManager(tmp_path)
    try:
        tools = ToolRegistry(create_job_tools(manager))

        res = await tools.get("job_start").handler(
            JobStartInput(
                command="pwd; echo $CUSTOM_VAR; echo err-line >&2; exit 3",
                cwd="subdir",
                env={"CUSTOM_VAR": "hello-env"},
            )
        )
        job_id = res.metadata["job_id"]
        done = await manager.wait(job_id, timeout_seconds=5.0)
        assert done.status is JobStatus.FAILED
        assert done.exit_code == 3
        chunk = await manager.read_output(job_id)
        assert str(sub.resolve()) in chunk.content
        assert "hello-env" in chunk.content
        assert "err-line" in chunk.content

        slow = await manager.start("sleep 30")
        still_running = await manager.wait(slow.job_id, timeout_seconds=0.05)
        assert still_running.status is JobStatus.RUNNING
        assert still_running.exit_code is None
        await manager.kill(slow.job_id)

        with pytest.raises(ValueError, match="limits"):
            LocalJobManager(tmp_path, max_concurrent_per_owner=0)
        with pytest.raises(ValueError, match="blank"):
            await manager.start("   ")
        with pytest.raises(ValueError, match="timeout_seconds"):
            await manager.wait(job_id, timeout_seconds=-1.0)
        with pytest.raises(KeyError):
            await manager.read_output("job-missing")

        for tool_name, payload in (
            ("job_output", JobOutputInput(job_id="job-missing")),
            ("job_wait", JobWaitInput(job_id="job-missing")),
            ("job_kill", JobKillInput(job_id="job-missing")),
            ("job_start", JobStartInput(command="echo hi", cwd="no-such-dir")),
        ):
            with pytest.raises(ToolExecutionError):
                await tools.get(tool_name).handler(payload)
    finally:
        await manager.aclose()


async def test_output_ring_caps_spill_log_with_single_truncation_notice(
    tmp_path: Path,
) -> None:
    spill = tmp_path / "job.log"
    ring = OutputRing(
        active_limit=64, finished_limit=16, spill_path=spill, max_log_bytes=10
    )

    await ring.append(b"0123456789abcdef")
    first = spill.read_bytes()
    assert first.startswith(b"0123456789")
    assert first.count(b"[log truncated at 10 bytes]") == 1

    await ring.append(b"more-bytes")
    assert spill.read_bytes() == first
    assert ring.total_bytes == len(b"0123456789abcdefmore-bytes")


async def test_output_ring_exact_cap_spill_has_no_truncation_notice(
    tmp_path: Path,
) -> None:
    spill = tmp_path / "job.log"
    ring = OutputRing(
        active_limit=64, finished_limit=16, spill_path=spill, max_log_bytes=10
    )
    await ring.append(b"0123456789")
    assert spill.read_bytes() == b"0123456789"


async def test_job_manager_log_cap_and_artifact_dir_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    artifact_dir = tmp_path / "artifacts"
    monkeypatch.setenv("SAKE_ARTIFACT_DIR", str(artifact_dir))
    manager = LocalJobManager(workspace, max_log_bytes=16)
    try:
        started = await manager.start("printf '0123456789abcdefghij'")
        done = await manager.wait(started.job_id, timeout_seconds=5.0)
        assert done.status is JobStatus.EXITED
        assert done.spill_path is not None
        log_path = Path(done.spill_path)
        assert log_path.is_relative_to(artifact_dir / "jobs")
        content = log_path.read_text(encoding="utf-8")
        assert content.startswith("0123456789abcdef")
        assert content.count("[log truncated at 16 bytes]") == 1
        assert "ghij" not in content
        assert not (workspace / ".sake").exists()
    finally:
        await manager.aclose()

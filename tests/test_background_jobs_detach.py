"""End-to-end tests for Ctrl+B background detach, job wiring, and TUI badge."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from sake.agent.tools.types import ToolContext
from sake.app.build import build_app_runtime
from sake.app.tui import SakeApp
from sake.app.tui.key_hints import KeyHintBar
from sake.app.tui.statusbar import StatusBar, StatusBarData, build_status_data
from sake.capability.jobs import JobStatus, LocalJobManager
from sake.capability.tools.local import LocalOperations
from sake.capability.tools.schemas import BashInput
from sake.host import AgentHost
from sake.session import FileTapeStore


def _plain(widget: object) -> str:
    rendered = widget.render()  # type: ignore[attr-defined]
    return str(getattr(rendered, "plain", rendered))


@pytest.mark.asyncio
async def test_job_manager_adopt_preserves_initial_output_and_notifies(
    tmp_path: Path,
) -> None:
    manager = LocalJobManager(tmp_path)
    events: list[int] = []
    manager.add_listener(lambda: events.append(manager.active_count()))

    proc = await asyncio.create_subprocess_shell(
        "sleep 0.05 && echo after-stdout && echo after-stderr >&2",
        cwd=str(tmp_path),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=True,
    )
    summary = await manager.adopt(
        proc,
        "sleep 0.05 && echo after",
        owner_id="s1",
        initial_output=b"before-detach\n",
    )
    assert summary.status is JobStatus.RUNNING
    assert manager.active_count() == 1

    done = await manager.wait(summary.job_id, timeout_seconds=5.0)
    assert done.status is JobStatus.EXITED
    assert done.exit_code == 0
    assert manager.active_count() == 0
    assert events[0] == 1 and events[-1] == 0

    chunk = await manager.read_output(summary.job_id)
    assert "before-detach" in chunk.content
    assert "after-stdout" in chunk.content
    assert "after-stderr" in chunk.content
    await manager.aclose()


@pytest.mark.asyncio
async def test_local_operations_bash_live_detach_keeps_process_alive(
    tmp_path: Path,
) -> None:
    manager = LocalJobManager(tmp_path)
    ops = LocalOperations(tmp_path, job_manager=manager, job_owner_id="sess-1")
    updates: list[str] = []
    started = asyncio.Event()

    async def on_update(text: str, _meta: dict[str, Any]) -> None:
        updates.append(text)
        if "PHASE1" in text:
            started.set()

    ctx = ToolContext(
        tool_call_id="c1",
        on_update=on_update,
        cancel_event=asyncio.Event(),
    )
    marker = tmp_path / "detached.txt"
    cmd = f"echo PHASE1; sleep 0.15; echo PHASE2 > {marker}; echo PHASE2"
    bash_task = asyncio.create_task(ops.bash(BashInput(cmd=cmd), ctx))

    await asyncio.wait_for(started.wait(), timeout=5.0)
    assert ops.background_active_bash() is True
    assert ops.background_active_bash() is False  # already signalled

    output = await asyncio.wait_for(bash_task, timeout=5.0)
    assert output.metadata["background"] is True
    job_id = output.metadata["job_id"]
    assert f"Moved running command to background as {job_id}" in output.content
    assert "job_output" in output.content

    finished = await manager.wait(job_id, timeout_seconds=5.0)
    assert finished.status is JobStatus.EXITED
    assert marker.read_text(encoding="utf-8").strip() == "PHASE2"

    chunk = await manager.read_output(job_id)
    assert "PHASE1" in chunk.content
    assert "PHASE2" in chunk.content
    await manager.aclose()


@pytest.mark.asyncio
async def test_build_app_runtime_wires_job_tools_and_host_stop_cleans_jobs(
    tmp_path: Path,
) -> None:
    store = FileTapeStore(tmp_path / "sessions")
    runtime = build_app_runtime(tmp_path, store=store, trusted=True)

    tool_names = set(runtime.session.tools.names())
    assert {"job_start", "job_output", "job_wait", "job_kill"} <= tool_names
    assert runtime.job_manager is not None
    assert callable(runtime.background_active_step)

    summary = await runtime.job_manager.start(
        "sleep 30", owner_id=runtime.record.meta.id
    )
    assert runtime.job_manager.active_count() == 1
    assert build_status_data(runtime).bg_jobs == 1

    host = AgentHost(
        workspace=tmp_path,
        store=store,
        session_factory=lambda *_a, **_kw: runtime,
    )
    host.adopt(runtime)
    await host.start()
    await host.stop()

    assert runtime.job_manager.active_count() == 0
    jobs = runtime.job_manager.list_jobs()
    assert jobs[0].job_id == summary.job_id
    assert jobs[0].status is JobStatus.KILLED


def test_statusbar_renders_bg_jobs_badge_when_active() -> None:
    idle = StatusBar._build_text(StatusBarData(pwd="~/proj", bg_jobs=0), 120).plain
    assert "bg" not in idle
    active = StatusBar._build_text(StatusBarData(pwd="~/proj", bg_jobs=2), 120).plain
    assert "⚙ 2 bg" in active


@pytest.mark.asyncio
async def test_tui_ctrl_b_detaches_running_bash_and_updates_status_badge(
    tmp_path: Path,
) -> None:
    store = FileTapeStore(tmp_path / "sessions")
    runtime = build_app_runtime(tmp_path, store=store, trusted=True)
    app = SakeApp(runtime=runtime, workspace=tmp_path, store=store, trusted=True)

    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause()
        sm = pilot.app.controller._transcript.state_machine
        sm.start_turn("run long command")
        sm.start_step("c1", "bash", "sleep 0.2")
        from sake.app.tui import ui_sync

        ui_sync.sync_chrome(pilot.app.controller)
        await pilot.pause()

        hints = _plain(pilot.app.query_one("#key-hints", KeyHintBar))
        assert "Ctrl+B Background" in hints

        started = asyncio.Event()

        async def on_update(text: str, _meta: dict[str, Any]) -> None:
            if "GO" in text:
                started.set()

        bash_tool_def = runtime.session.tools.get("bash")
        assert bash_tool_def is not None
        bash_task = asyncio.create_task(
            bash_tool_def.handler(
                BashInput(cmd="echo GO; sleep 0.2; echo DONE"),
                ToolContext(
                    tool_call_id="c1",
                    on_update=on_update,
                    cancel_event=asyncio.Event(),
                ),
            )
        )
        await asyncio.wait_for(started.wait(), timeout=5.0)

        await pilot.press("ctrl+b")
        await pilot.pause()

        output = await asyncio.wait_for(bash_task, timeout=5.0)
        assert output.metadata["background"] is True
        job_id = output.metadata["job_id"]
        await pilot.pause()

        status_text = _plain(pilot.app.query_one("#status-line", StatusBar))
        assert "⚙ 1 bg" in status_text

        await runtime.job_manager.wait(job_id, timeout_seconds=5.0)
        await pilot.pause()
        status_after = _plain(pilot.app.query_one("#status-line", StatusBar))
        assert "bg" not in status_after

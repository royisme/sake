"""Phase C-H5 live-session TUI behavior."""

import asyncio
from datetime import UTC, datetime
from pathlib import Path

import pytest

from sake.agent.harness.ask import Choice, Question
from sake.app.build import build_app_runtime
from sake.app.tui.app import SakeApp
from sake.app.tui.dock_picker import DockPicker
from sake.app.tui.live_sessions import switch_session
from sake.app.tui.screens.modals.sessions import render_session_row
from sake.app.tui.views.sidebar.task import render_run_summary
from sake.app.tui.widgets import MessageView
from sake.host import HostConfig, HostRunSnapshot, HostRunStatus, HostTurnResult
from sake.host.context import bind_session
from sake.session import FileTapeStore, SessionMeta


@pytest.mark.parametrize(
    ("status", "glyph"),
    [
        (HostRunStatus.RUNNING, "●"),
        (HostRunStatus.WAITING, "◐"),
        (HostRunStatus.PAUSED, "Ⅱ"),
        (HostRunStatus.COMPLETED, "✓"),
        (HostRunStatus.FAILED, "!"),
        (HostRunStatus.CANCELLED, "×"),  # noqa: RUF001 - required status glyph
        (HostRunStatus.IDLE, " "),
    ],
)
def test_render_session_row_shows_status_and_cycle(
    status: HostRunStatus,
    glyph: str,
) -> None:
    meta = SessionMeta(
        id="s1",
        cwd=".",
        title="Quarterly migration",
        created=datetime(2026, 6, 21, tzinfo=UTC),
        updated=datetime(2026, 6, 21, 14, 32, tzinfo=UTC),
    )
    snapshot = HostRunSnapshot(
        session_id="s1",
        status=status,
        cycle=2,
        max_cycles=6,
    )

    row = render_session_row(meta, snapshot, width=72)

    assert row.startswith(glyph)
    assert "Quarterly migration" in row
    assert status.value in row or status is HostRunStatus.IDLE
    if status is HostRunStatus.RUNNING:
        assert "2/6" in row
    assert len(row) <= 72


def test_render_run_summary_includes_control_relevant_state() -> None:
    snapshot = HostRunSnapshot(
        session_id="s1",
        status=HostRunStatus.PAUSED,
        reason="goal_cycle_budget_exhausted",
        cycle=6,
        max_cycles=6,
        queue_depth=2,
        current_task_id="T3",
    )

    summary = render_run_summary(snapshot)

    assert "paused" in summary
    assert "6/6" in summary
    assert "queue 2" in summary
    assert "T3" in summary


@pytest.mark.asyncio
async def test_switch_session_rebinds_sinks_and_replays_without_execution(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    store = FileTapeStore(tmp_path / "sessions")
    first = store.create(cwd=tmp_path, title="first")
    first.tape.append_user("from first")
    second = store.create(cwd=tmp_path, title="second")
    second.tape.append_user("from second")
    runtime = build_app_runtime(tmp_path, store=store, session_id=first.meta.id)
    app = SakeApp(runtime=runtime)

    async with app.run_test() as pilot:
        await pilot.pause()
        old_runtime = pilot.app.runtime

        await switch_session(pilot.app.controller, second.meta.id)

        assert pilot.app.active_session_id == second.meta.id
        assert pilot.app.runtime is not old_runtime
        assert pilot.app.runtime.record.meta.id == second.meta.id
        assert pilot.app.controller._on_stream_event not in (
            old_runtime.session.stream_sinks
        )
        assert (
            pilot.app.runtime.session.stream_sinks.count(
                pilot.app.controller._on_stream_event
            )
            == 1
        )
        visible = [view.text for view in pilot.app.query(MessageView)]
        assert "from second" in visible
        assert "from first" not in visible


@pytest.mark.asyncio
async def test_sessions_command_switches_the_host_active_session(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    store = FileTapeStore(tmp_path / "sessions")
    first = store.create(cwd=tmp_path, title="first")
    second = store.create(cwd=tmp_path, title="second")
    runtime = build_app_runtime(tmp_path, store=store, session_id=first.meta.id)
    app = SakeApp(runtime=runtime)

    async with app.run_test() as pilot:
        await pilot.pause()

        async def choose_second(_question: object) -> str | None:
            return second.meta.id

        monkeypatch.setattr(
            pilot.app.query_one(DockPicker), "ask_nullable", choose_second
        )
        await pilot.app.submit_text("/sessions")

        assert pilot.app.active_session_id == second.meta.id
        assert pilot.app.runtime.record.meta.id == second.meta.id
        assert second.meta.id in {m.id for m in pilot.app.host.list_sessions()}


@pytest.mark.asyncio
async def test_switch_keeps_session_a_running_while_session_b_runs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    store = FileTapeStore(tmp_path / "sessions")
    first = store.create(cwd=tmp_path, title="first")
    second = store.create(cwd=tmp_path, title="second")
    runtime = build_app_runtime(tmp_path, store=store, session_id=first.meta.id)
    app = SakeApp(runtime=runtime)

    async with app.run_test() as pilot:
        await pilot.pause()
        started_a, release_a = asyncio.Event(), asyncio.Event()
        started_b, release_b = asyncio.Event(), asyncio.Event()

        async def run_a(_ctx: object) -> HostTurnResult:
            runtime.session.tape.append_user("A is working")
            started_a.set()
            await release_a.wait()
            return HostTurnResult()

        sub_a = await pilot.app.host.submit(first.meta.id, "a", on_turn=run_a)
        await started_a.wait()
        await switch_session(pilot.app.controller, second.meta.id)

        async def run_b(_ctx: object) -> HostTurnResult:
            started_b.set()
            await release_b.wait()
            return HostTurnResult()

        sub_b = await pilot.app.host.submit(second.meta.id, "b", on_turn=run_b)
        await started_b.wait()

        assert pilot.app.host.snapshot(first.meta.id).status is HostRunStatus.RUNNING
        assert pilot.app.host.snapshot(second.meta.id).status is HostRunStatus.RUNNING
        await switch_session(pilot.app.controller, first.meta.id)
        visible = [view.text for view in pilot.app.query(MessageView)]
        assert visible.count("A is working") == 1

        release_a.set()
        release_b.set()
        await sub_a.wait()
        await sub_b.wait()


@pytest.mark.asyncio
async def test_inactive_approval_identifies_its_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    app = SakeApp(runtime=runtime)

    async with app.run_test() as pilot:
        await pilot.pause()
        seen: list[Question] = []

        async def answer(question: Question) -> str:
            seen.append(question)
            return "accept"

        monkeypatch.setattr(pilot.app.query_one(DockPicker), "ask", answer)
        with bind_session("inactive-session"):
            result = await pilot.app.ask_user(
                Question(
                    prompt="Allow write?",
                    options=[
                        Choice(label="Allow", value="accept"),
                        Choice(label="Deny", value="deny"),
                    ],
                )
            )

        assert result == "accept"
        assert seen[0].prompt == "[inactive-session] Allow write?"
        assert pilot.app.active_session_id != "inactive-session"


@pytest.mark.asyncio
async def test_run_commands_control_the_active_host_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    app = SakeApp(runtime=runtime)

    async with app.run_test() as pilot:
        await pilot.pause()
        started = asyncio.Event()

        async def block(_ctx: object) -> HostTurnResult:
            started.set()
            await asyncio.Event().wait()
            raise AssertionError("unreachable")

        sid = pilot.app.active_session_id
        await pilot.app.host.submit(sid, "work", on_turn=block)
        await started.wait()

        await pilot.app.submit_text("/run pause")
        assert pilot.app.host.snapshot(sid).status is HostRunStatus.PAUSED

        await pilot.app.submit_text("/run resume")
        resumed = pilot.app.host.snapshot(sid)
        assert resumed.status is HostRunStatus.PAUSED
        assert resumed.reason == "provider_error"

        await pilot.app.submit_text("/run cancel")
        assert pilot.app.host.snapshot(sid).status is HostRunStatus.CANCELLED


@pytest.mark.asyncio
async def test_ctrl_d_rejects_or_confirms_bounded_host_shutdown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    app = SakeApp(runtime=runtime)

    async with app.run_test() as pilot:
        await pilot.pause()
        pilot.app.host.config = HostConfig(shutdown_grace_seconds=0)
        started = asyncio.Event()

        async def block(_ctx: object) -> HostTurnResult:
            started.set()
            await asyncio.Event().wait()
            raise AssertionError("unreachable")

        sid = pilot.app.active_session_id
        await pilot.app.host.submit(sid, "work", on_turn=block)
        await started.wait()

        async def reject(_question: Question) -> str:
            return "deny"

        monkeypatch.setattr(pilot.app, "ask_user", reject)
        await pilot.app.action_ctrl_d()
        assert pilot.app.host.snapshot(sid).status is HostRunStatus.RUNNING

        async def accept(_question: Question) -> str:
            return "accept"

        monkeypatch.setattr(pilot.app, "ask_user", accept)
        await pilot.app.action_ctrl_d()
        stopped = pilot.app.host.snapshot(sid)
        assert stopped.status is HostRunStatus.CANCELLED
        assert stopped.reason == "shutdown_cancel"


@pytest.mark.asyncio
async def test_sessions_picker_ctrl_n_creates_and_switches_live_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    store = FileTapeStore(tmp_path / "sessions")
    store.create(cwd=tmp_path, title="first")
    store.create(cwd=tmp_path, title="second")
    runtime = build_app_runtime(tmp_path, store=store, continue_latest=True)
    app = SakeApp(runtime=runtime)

    async with app.run_test() as pilot:
        await pilot.pause()
        old_id = pilot.app.active_session_id
        task = asyncio.create_task(pilot.app.submit_text("/sessions"))
        await pilot.pause()
        await pilot.press("ctrl+n")
        await asyncio.wait_for(task, timeout=2)

        assert pilot.app.active_session_id != old_id
        assert len(pilot.app.host.list_sessions()) == 2


@pytest.mark.asyncio
async def test_sessions_picker_ctrl_d_cancels_selected_live_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    store = FileTapeStore(tmp_path / "sessions")
    first = store.create(cwd=tmp_path, title="first")
    second = store.create(cwd=tmp_path, title="second")
    runtime = build_app_runtime(tmp_path, store=store, session_id=first.meta.id)
    app = SakeApp(runtime=runtime)

    async with app.run_test() as pilot:
        await pilot.pause()
        pilot.app.host.open_session(second.meta.id)
        started = asyncio.Event()

        async def block(_ctx: object) -> HostTurnResult:
            started.set()
            await asyncio.Event().wait()
            raise AssertionError("unreachable")

        await pilot.app.host.submit(second.meta.id, "work", on_turn=block)
        await started.wait()
        task = asyncio.create_task(pilot.app.submit_text("/sessions"))
        await pilot.pause()
        await pilot.press("ctrl+d")
        await pilot.pause()
        await pilot.press("escape")
        await asyncio.wait_for(task, timeout=2)

        assert pilot.app.host.snapshot(second.meta.id).status is HostRunStatus.CANCELLED


@pytest.mark.asyncio
async def test_sessions_picker_ctrl_r_refreshes_in_place(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    store = FileTapeStore(tmp_path / "sessions")
    store.create(cwd=tmp_path, title="first")
    runtime = build_app_runtime(tmp_path, store=store, continue_latest=True)
    app = SakeApp(runtime=runtime)

    async with app.run_test() as pilot:
        await pilot.pause()
        task = asyncio.create_task(pilot.app.submit_text("/sessions"))
        await pilot.pause()
        picker = pilot.app.query_one(DockPicker)
        await pilot.press("ctrl+r")
        await pilot.pause()
        assert picker.styles.display == "block"
        await pilot.press("escape")
        await asyncio.wait_for(task, timeout=2)

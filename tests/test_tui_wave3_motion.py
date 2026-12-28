"""Shinobi action-line specs, capability degradation, and real-event mapping."""

from __future__ import annotations

import asyncio
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from rich.cells import cell_len
from textual.app import App, ComposeResult

from sake.app.build import build_app_runtime
from sake.app.tui import SakeApp, ui_sync
from sake.app.tui.motion import WaitLine, WaitLineData, load_shinobi_states
from sake.app.tui.motion.capabilities import is_motion_disabled, resolve_glyph_tier
from sake.app.tui.motion.shinobi_data import SHINOBI_STATE_NAMES, pad_glyph_slot
from sake.app.tui.theme import get_theme
from sake.session import FileTapeStore
from tests.test_tui import FakeProvider, _response


def _static_text(widget: Any) -> str:
    return str(widget._Static__content)


def test_shinobi_json_loads_twelve_states_with_frames_finals_and_fixed_slot() -> None:
    states = load_shinobi_states()
    assert tuple(states) == SHINOBI_STATE_NAMES
    assert len(states) == 12
    for spec in states.values():
        assert spec.unicode_frames and spec.ascii_frames
        assert spec.interval_s >= 0.08
        for frame in (*spec.unicode_frames, *spec.ascii_frames):
            assert cell_len(pad_glyph_slot(frame)) == 2
        if spec.loop:
            assert spec.final_unicode is None and spec.final_ascii is None
        else:
            assert spec.final_unicode and spec.final_ascii
            assert cell_len(pad_glyph_slot(spec.final_unicode)) == 2
            assert cell_len(pad_glyph_slot(spec.final_ascii)) == 2
    assert states["run"].interval_s == pytest.approx(0.08)
    assert states["think"].interval_s == pytest.approx(0.10)
    assert states["wait"].interval_s == pytest.approx(0.20)
    assert states["save"].final_unicode == "⣿"
    assert states["cmdDone"].final_unicode == "›"  # noqa: RUF001
    assert states["success"].final_unicode == "✓"
    assert states["fail"].final_unicode == "✗"
    assert states["rollback"].final_unicode == "↺"
    assert pad_glyph_slot("✓") == "✓ "
    assert pad_glyph_slot("⠼⡖") == "⠼⡖"


def test_glyph_tier_and_motion_capabilities_from_env() -> None:
    assert resolve_glyph_tier({}) == "unicode"
    assert resolve_glyph_tier({"SHINOBI_GLYPHS": "ascii"}) == "ascii"
    assert (
        resolve_glyph_tier({"SHINOBI_GLYPHS": "unicode", "TERM": "linux"}) == "unicode"
    )
    assert resolve_glyph_tier({"TERM": "linux"}) == "ascii"
    assert resolve_glyph_tier({"TERM": "dumb"}) == "ascii"
    assert resolve_glyph_tier({"LANG": "en_US.UTF-8"}) == "unicode"
    assert resolve_glyph_tier({"LANG": "C"}) == "ascii"
    assert resolve_glyph_tier({"LC_ALL": "C.UTF-8", "LANG": "C"}) == "unicode"
    assert resolve_glyph_tier({"LC_ALL": "C", "LANG": "en_US.UTF-8"}) == "ascii"
    assert resolve_glyph_tier({"LC_CTYPE": "C", "LANG": "en_US.UTF-8"}) == "ascii"
    assert resolve_glyph_tier({}, encoding="cp1252") == "ascii"
    assert is_motion_disabled(env={}) is False
    assert is_motion_disabled(env={"SAKE_NO_MOTION": "1"}) is True
    assert is_motion_disabled(env={"TERM": "dumb"}) is True
    assert is_motion_disabled(env={"SHINOBI_MOTION": "0"}) is True


class _WaitApp(App[None]):
    def __init__(self, data: WaitLineData) -> None:
        super().__init__()
        self._data = data

    def compose(self) -> ComposeResult:
        yield WaitLine(self._data, id="wait")


@pytest.mark.asyncio
async def test_wait_line_dynamic_intervals_real_clock_and_immediate_preempt() -> None:
    app = _WaitApp(WaitLineData(primary="Running shell command…", kind="bash"))
    async with app.run_test(size=(90, 24)) as pilot:
        wait = pilot.app.query_one("#wait", WaitLine)
        await pilot.pause()
        assert wait.shinobi_state == "run"
        assert wait._interval_s == pytest.approx(0.08)
        wait._start -= 2.9
        wait.update_data(replace(wait._data, token_out=5))
        assert "(2s" in _static_text(wait)
        wait.update_data(WaitLineData(primary="Thinking…", kind="model_wait"))
        assert wait.shinobi_state == "think"
        assert wait._interval_s == pytest.approx(0.10)
        assert "Thinking…" in _static_text(wait)
        wait.update_data(WaitLineData(primary="Waiting for approval…", kind="approval"))
        assert wait.shinobi_state == "wait"
        assert wait._interval_s == pytest.approx(0.20)


@pytest.mark.asyncio
async def test_wait_line_oneshot_settles_on_final_and_unmount_clears_timers() -> None:
    app = _WaitApp(WaitLineData(primary="Saved", kind="write", shinobi_state="save"))
    async with app.run_test(size=(90, 24)) as pilot:
        wait = pilot.app.query_one("#wait", WaitLine)
        await pilot.pause(0.85)
        text = _static_text(wait)
        assert text.startswith("⣿")
        assert "Saved" in text
        assert wait._timer is None
        wait.play_transient(
            WaitLineData(
                primary="2/2 tasks completed", kind="success", shinobi_state="success"
            )
        )
        assert wait._clear_timer is not None
        await wait.remove()
        await pilot.pause()
        assert wait._timer is None
        assert wait._clear_timer is None


@pytest.mark.asyncio
async def test_save_oneshot_returns_to_think_and_resumes_timer() -> None:
    app = _WaitApp(WaitLineData(primary="Saved", kind="write", shinobi_state="save"))
    async with app.run_test(size=(90, 24)) as pilot:
        wait = pilot.app.query_one("#wait", WaitLine)
        await pilot.pause(0.85)
        assert wait.shinobi_state == "save"
        assert _static_text(wait).startswith("⣿")
        await pilot.pause(0.8)
        assert wait.shinobi_state == "think"
        assert "Thinking…" in _static_text(wait)
        assert wait._timer is not None


@pytest.mark.asyncio
async def test_right_only_update_during_cmddone_keeps_return_to_think() -> None:
    app = _WaitApp(
        WaitLineData(
            primary="Command finished (exit 0)",
            kind="bash",
            shinobi_state="cmdDone",
            exit_code=0,
        )
    )
    async with app.run_test(size=(90, 24)) as pilot:
        wait = pilot.app.query_one("#wait", WaitLine)
        await pilot.pause(0.85)
        assert wait.shinobi_state == "cmdDone"
        assert _static_text(wait).startswith("›")  # noqa: RUF001
        wait.update_data(replace(wait._data, right_summary="Tasks 1/2   F2 ›"))  # noqa: RUF001
        await pilot.pause(0.1)
        assert wait.shinobi_state == "cmdDone"
        assert "Tasks 1/2" in _static_text(wait)
        await pilot.pause(0.8)
        assert wait.shinobi_state == "think"
        assert "Thinking…" in _static_text(wait)


@pytest.mark.asyncio
async def test_narrow_40col_truncates_primary_keeps_duration_single_line() -> None:
    app = _WaitApp(
        WaitLineData(
            primary="Running someverylongtoolname_for_testing_purposes…",
            kind="tool_wait",
            shinobi_state="run",
        )
    )
    async with app.run_test(size=(40, 10)) as pilot:
        wait = pilot.app.query_one("#wait", WaitLine)
        await pilot.pause()
        text = _static_text(wait)
        assert "\n" not in text
        assert cell_len(text) <= 40
        assert "Running somevery" in text
        assert "(0s)" in text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "env",
    [
        {"SAKE_NO_MOTION": "1"},
        {"TERM": "dumb"},
        {"SHINOBI_MOTION": "0"},
    ],
)
async def test_wait_line_motion_disabled_has_no_frame_timer(
    monkeypatch: pytest.MonkeyPatch, env: dict[str, str]
) -> None:
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    app = _WaitApp(WaitLineData(primary="Running shell command…", kind="bash"))
    async with app.run_test(size=(90, 24)) as pilot:
        wait = pilot.app.query_one("#wait", WaitLine)
        await pilot.pause(0.15)
        assert wait._timer is None
        assert "Running shell command…" in _static_text(wait)


@pytest.mark.asyncio
async def test_wait_line_ascii_tier_and_no_color(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SHINOBI_GLYPHS", "ascii")
    app = _WaitApp(WaitLineData(primary="Thinking…", kind="model_wait"))
    async with app.run_test(size=(90, 24)) as pilot:
        wait = pilot.app.query_one("#wait", WaitLine)
        await pilot.pause()
        text = _static_text(wait)
        assert "Thinking…" in text
        assert all(ord(ch) < 128 or ch in "…↓↑·" for ch in text.split("Thinking")[0])

    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.delenv("SHINOBI_GLYPHS", raising=False)
    app2 = _WaitApp(WaitLineData(primary="Running shell command…", kind="bash"))
    async with app2.run_test(size=(90, 24)) as pilot:
        wait = pilot.app.query_one("#wait", WaitLine)
        await pilot.pause()
        content = wait._Static__content
        styles = [span.style or "" for span in content.spans]
        assert all("#" not in style for style in styles)
        assert "Running shell command…" in _static_text(wait)


@pytest.mark.asyncio
async def test_wait_line_interrupt_is_orange_not_red_fail() -> None:
    app = _WaitApp(WaitLineData(primary="Thinking…", kind="model_wait"))
    async with app.run_test(size=(90, 24)) as pilot:
        wait = pilot.app.query_one("#wait", WaitLine)
        await pilot.pause()
        wait.interrupt()
        content = wait._Static__content
        text = _static_text(wait)
        assert text.startswith("⊘  Interrupted (")
        assert "✗" not in text
        expected = get_theme().get("orange")
        assert expected
        styles = [content.style or ""] + [span.style or "" for span in content.spans]
        assert any(expected in style for style in styles)


def _sake_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SakeApp:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=FakeProvider([_response("done")]),
    )
    return SakeApp(runtime=runtime)


async def _wait_for_prefix(pilot: Any, spinner: Any, prefix: str) -> None:
    """Wait for the animation to settle on ``prefix``, however busy the machine is."""
    deadline = asyncio.get_running_loop().time() + 5.0
    while not _static_text(spinner).startswith(prefix):
        assert asyncio.get_running_loop().time() < deadline, _static_text(spinner)
        await pilot.pause(0.05)


@pytest.mark.asyncio
async def test_real_events_map_think_read_batch_save_cmddone_fail_generate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sake.agent.runtime.tool_events import ToolEvent
    from sake.agent.tools.types import ToolResult
    from sake.provider.types import StreamEvent

    app = _sake_app(tmp_path, monkeypatch)
    async with app.run_test(size=(100, 24)) as pilot:
        await pilot.pause()
        await pilot.app._mount_spinner()
        spinner = pilot.app._active_spinner
        assert spinner is not None

        await pilot.app._on_stream_event(StreamEvent(type="thinking_start"))
        assert spinner.shinobi_state == "think"

        await pilot.app._on_tool_event(
            ToolEvent(
                phase="start",
                tool_call_id="r1",
                tool_name="read",
                arguments={"path": "a.py"},
            )
        )
        assert spinner.shinobi_state == "read"

        await pilot.app._on_tool_event(
            ToolEvent(
                phase="start",
                tool_call_id="b1",
                tool_name="bash",
                arguments={"command": "ls"},
            )
        )
        assert spinner.shinobi_state == "batch"

        await pilot.app._on_tool_event(
            ToolEvent(
                phase="finish",
                tool_call_id="r1",
                tool_name="read",
                arguments={"path": "a.py"},
                result=ToolResult(
                    tool_call_id="r1", tool_name="read", content="x", status="ok"
                ),
            )
        )
        assert spinner.shinobi_state == "run"

        await pilot.app._on_tool_event(
            ToolEvent(
                phase="finish",
                tool_call_id="b1",
                tool_name="bash",
                arguments={"command": "ls"},
                result=ToolResult(
                    tool_call_id="b1",
                    tool_name="bash",
                    content="ok",
                    status="ok",
                    metadata={"exit_code": 0},
                ),
            )
        )
        assert spinner.shinobi_state == "cmdDone"
        assert spinner._data.exit_code == 0
        assert "exit 0" in _static_text(spinner)

        await pilot.app._on_tool_event(
            ToolEvent(
                phase="start",
                tool_call_id="w1",
                tool_name="write",
                arguments={"path": "b.py"},
            )
        )
        assert spinner.shinobi_state == "run"
        assert "⣿" not in _static_text(spinner).split("Writing")[0]
        await pilot.app._on_tool_event(
            ToolEvent(
                phase="finish",
                tool_call_id="w1",
                tool_name="write",
                arguments={"path": "b.py"},
                result=ToolResult(
                    tool_call_id="w1", tool_name="write", content="ok", status="ok"
                ),
            )
        )
        assert spinner.shinobi_state == "save"
        await _wait_for_prefix(pilot, spinner, "⣿")

        await pilot.app._on_tool_event(
            ToolEvent(
                phase="start",
                tool_call_id="b2",
                tool_name="bash",
                arguments={"command": "bad"},
            )
        )
        await pilot.app._on_tool_event(
            ToolEvent(
                phase="finish",
                tool_call_id="b2",
                tool_name="bash",
                arguments={"command": "bad"},
                result=ToolResult(
                    tool_call_id="b2",
                    tool_name="bash",
                    content="boom",
                    status="error",
                    metadata={"exit_code": 1},
                ),
            )
        )
        assert spinner.shinobi_state == "fail"
        await _wait_for_prefix(pilot, spinner, "✗")

        await pilot.app._on_stream_event(StreamEvent(type="text_start"))
        assert spinner.shinobi_state == "generate"
        assert "Writing…" in _static_text(spinner)


@pytest.mark.asyncio
async def test_right_summary_tasks_collapsed_and_f2_expanded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _sake_app(tmp_path, monkeypatch)
    async with app.run_test(size=(100, 24)) as pilot:
        await pilot.pause()
        runtime = pilot.app.runtime
        assert runtime is not None
        for index in range(4):
            runtime.tasks.create(f"task {index}")
        runtime.tasks.apply("complete", id="T1")
        runtime.tasks.apply("complete", id="T2")

        await pilot.app._mount_spinner()
        ui_sync.sync_chrome(pilot.app.controller)
        await pilot.pause()
        spinner = pilot.app._active_spinner
        assert spinner is not None
        assert "Tasks 2/4" in _static_text(spinner)
        assert "F2 ›" in _static_text(spinner)  # noqa: RUF001

        from sake.provider.types import StreamEvent

        await pilot.app._on_stream_event(StreamEvent(type="text_start"))
        await pilot.pause()
        assert "Writing…" in _static_text(spinner)
        assert "Tasks 2/4" in _static_text(spinner)

        await pilot.press("f2")
        await pilot.pause()
        assert "F2 收起" in _static_text(spinner)


@pytest.mark.asyncio
async def test_success_transient_yields_slot_and_all_abandoned_does_not_celebrate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sake.agent.loop import LoopResult, LoopStatus
    from sake.app.tui.turn_settlement import settle_final_turn

    app = _sake_app(tmp_path, monkeypatch)
    async with app.run_test(size=(100, 24)) as pilot:
        await pilot.pause()
        controller = pilot.app.controller
        runtime = pilot.app.runtime
        assert runtime is not None and controller is not None
        runtime.tasks.create("one")
        runtime.tasks.create("two")
        runtime.tasks.apply("complete", id="T1")
        runtime.tasks.apply("complete", id="T2")

        await pilot.app._mount_spinner()
        spinner = pilot.app._active_spinner
        assert spinner is not None
        await settle_final_turn(
            controller,
            LoopResult(status=LoopStatus.COMPLETED, steps=[], assistant_text="done"),
            pilot.app.active_session_id,
            runtime,
            cycle_one_settled=True,
            update_header=lambda _app: None,
        )
        ui_sync.finish_turn_chrome(controller)
        await pilot.pause()
        slot = pilot.app.query_one("#turn-status")
        assert slot.display is True
        assert "2/2 tasks completed" in _static_text(spinner)
        # A stalled event loop can delay the two-second timer, so allow it longer.
        for _ in range(50):
            await pilot.pause(0.2)
            if not slot.display:
                break
        assert slot.display is False
        assert not slot.children

        await pilot.app._mount_spinner()
        await settle_final_turn(
            controller,
            LoopResult(status=LoopStatus.COMPLETED, steps=[], assistant_text="chat"),
            pilot.app.active_session_id,
            runtime,
            cycle_one_settled=True,
            update_header=lambda _app: None,
        )
        ui_sync.finish_turn_chrome(controller)
        await pilot.pause()
        assert slot.display is False
        assert not slot.children

    app2 = _sake_app(tmp_path, monkeypatch)
    async with app2.run_test(size=(100, 24)) as pilot:
        await pilot.pause()
        controller2 = pilot.app.controller
        runtime2 = pilot.app.runtime
        assert runtime2 is not None and controller2 is not None
        runtime2.tasks.create("one")
        runtime2.tasks.create("two")
        runtime2.tasks.apply("abandon", id="T1")
        runtime2.tasks.apply("abandon", id="T2")
        await pilot.app._mount_spinner()
        spinner2 = pilot.app._active_spinner
        assert spinner2 is not None
        await settle_final_turn(
            controller2,
            LoopResult(status=LoopStatus.COMPLETED, steps=[], assistant_text="done"),
            pilot.app.active_session_id,
            runtime2,
            cycle_one_settled=True,
            update_header=lambda _app: None,
        )
        ui_sync.finish_turn_chrome(controller2)
        await pilot.pause()
        slot2 = pilot.app.query_one("#turn-status")
        assert slot2.display is False
        assert not slot2.children


@pytest.mark.asyncio
async def test_approval_leave_restores_running_tool_then_think(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sake.agent.runtime.tool_events import ToolEvent

    app = _sake_app(tmp_path, monkeypatch)
    async with app.run_test(size=(100, 24)) as pilot:
        await pilot.pause()
        controller = pilot.app.controller
        assert controller is not None
        await pilot.app._mount_spinner()
        spinner = pilot.app._active_spinner
        assert spinner is not None
        await pilot.app._on_tool_event(
            ToolEvent(
                phase="start",
                tool_call_id="b1",
                tool_name="bash",
                arguments={"command": "ls"},
            )
        )
        assert spinner.shinobi_state == "run"
        sm = controller._transcript.state_machine
        sm.enter_awaiting()
        ui_sync.sync_chrome(controller)
        await pilot.pause()
        assert spinner.shinobi_state == "wait"
        assert "Waiting for approval…" in _static_text(spinner)
        sm.leave_awaiting()
        ui_sync.sync_chrome(controller)
        await pilot.pause()
        assert spinner.shinobi_state == "run"
        assert "Running shell command…" in _static_text(spinner)
        sm.enter_awaiting()
        ui_sync.sync_chrome(controller)
        await pilot.pause()
        assert spinner.shinobi_state == "wait"
        sm.leave_awaiting(denied=True)
        ui_sync.sync_chrome(controller)
        await pilot.pause()
        assert spinner.shinobi_state == "think"
        assert "Thinking…" in _static_text(spinner)


@pytest.mark.asyncio
async def test_concurrent_finish_and_denied_do_not_cover_running_or_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sake.agent.runtime.tool_events import ToolEvent
    from sake.agent.tools.types import ToolResult

    app = _sake_app(tmp_path, monkeypatch)
    async with app.run_test(size=(100, 24)) as pilot:
        await pilot.pause()
        await pilot.app._mount_spinner()
        spinner = pilot.app._active_spinner
        assert spinner is not None
        await pilot.app._on_tool_event(
            ToolEvent(
                phase="start",
                tool_call_id="b1",
                tool_name="bash",
                arguments={"command": "bad"},
            )
        )
        await pilot.app._on_tool_event(
            ToolEvent(
                phase="start",
                tool_call_id="r1",
                tool_name="read",
                arguments={"path": "a.py"},
            )
        )
        assert spinner.shinobi_state == "batch"
        await pilot.app._on_tool_event(
            ToolEvent(
                phase="finish",
                tool_call_id="b1",
                tool_name="bash",
                arguments={"command": "bad"},
                result=ToolResult(
                    tool_call_id="b1",
                    tool_name="bash",
                    content="boom",
                    status="error",
                    metadata={"exit_code": 1},
                ),
            )
        )
        assert spinner.shinobi_state == "read"
        assert "Reading files…" in _static_text(spinner)
        await pilot.app._on_tool_event(
            ToolEvent(
                phase="finish",
                tool_call_id="r1",
                tool_name="read",
                arguments={"path": "a.py"},
                result=ToolResult(
                    tool_call_id="r1", tool_name="read", content="x", status="ok"
                ),
            )
        )
        assert spinner.shinobi_state == "think"
        await pilot.app._on_tool_event(
            ToolEvent(
                phase="start",
                tool_call_id="b2",
                tool_name="bash",
                arguments={"command": "no"},
            )
        )
        await pilot.app._on_tool_event(
            ToolEvent(
                phase="finish",
                tool_call_id="b2",
                tool_name="bash",
                arguments={"command": "no"},
                result=ToolResult(
                    tool_call_id="b2",
                    tool_name="bash",
                    content="denied",
                    status="denied",
                ),
            )
        )
        assert spinner.shinobi_state == "think"
        assert not _static_text(spinner).startswith("✗")


@pytest.mark.asyncio
async def test_bash_exit2_fail_returns_to_think(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sake.agent.runtime.tool_events import ToolEvent
    from sake.agent.tools.types import ToolResult

    app = _sake_app(tmp_path, monkeypatch)
    async with app.run_test(size=(100, 24)) as pilot:
        await pilot.pause()
        await pilot.app._mount_spinner()
        spinner = pilot.app._active_spinner
        assert spinner is not None
        await pilot.app._on_tool_event(
            ToolEvent(
                phase="start",
                tool_call_id="b1",
                tool_name="bash",
                arguments={"command": "bad"},
            )
        )
        await pilot.app._on_tool_event(
            ToolEvent(
                phase="finish",
                tool_call_id="b1",
                tool_name="bash",
                arguments={"command": "bad"},
                result=ToolResult(
                    tool_call_id="b1",
                    tool_name="bash",
                    content="boom",
                    status="error",
                    metadata={"exit_code": 2},
                ),
            )
        )
        assert spinner.shinobi_state == "fail"
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and not _static_text(spinner).startswith("✗"):
            await pilot.pause(0.05)
        assert _static_text(spinner).startswith("✗")
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and spinner.shinobi_state != "think":
            await pilot.pause(0.05)
        assert spinner.shinobi_state == "think"
        assert "Thinking…" in _static_text(spinner)
        assert spinner._timer is not None


@pytest.mark.asyncio
async def test_rollback_after_undo_command_then_yields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _sake_app(tmp_path, monkeypatch)
    async with app.run_test(size=(100, 24)) as pilot:
        await pilot.pause()
        runtime = pilot.app.runtime
        assert runtime is not None
        tape = runtime.session.tape
        tape.append_user("one")
        await pilot.app.controller._run_command("/checkpoint mark")
        tape.append_user("two")
        await pilot.app.controller._run_command("/undo mark")
        await pilot.pause()
        slot = pilot.app.query_one("#turn-status")
        spinner = pilot.app._active_spinner
        assert slot.display is True
        assert spinner is not None
        assert spinner.shinobi_state == "rollback"
        assert "Undone" in _static_text(spinner)
        await pilot.pause(0.85)
        assert _static_text(spinner).startswith("↺")
        await pilot.pause(1.4)
        assert slot.display is False
        assert not slot.children


@pytest.mark.asyncio
async def test_tape_replay_mounts_no_animation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sake.app.tui.live_sessions import replay_session

    app = _sake_app(tmp_path, monkeypatch)
    async with app.run_test(size=(100, 24)) as pilot:
        await pilot.pause()
        runtime = pilot.app.runtime
        assert runtime is not None
        runtime.session.tape.append_user("hello again")
        await replay_session(pilot.app.controller)
        await pilot.pause()
        assert pilot.app._active_spinner is None
        assert pilot.app.query_one("#turn-status").display is False


@pytest.mark.asyncio
async def test_approval_and_context_warn_visible_together_without_session_grant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sake.agent.harness.ask import Choice, Question

    app = _sake_app(tmp_path, monkeypatch)
    async with app.run_test(size=(100, 24)) as pilot:
        await pilot.pause()
        dock = pilot.app._dock()
        dock.apply_turn_state("awaiting", context_warn=True, ctx_pct=95.0)
        await pilot.pause()
        assert dock.context_warn.display is True

        question = Question(
            prompt="Allow tool `bash`?",
            options=[
                Choice(label="Allow once", value="once"),
                Choice(label="Deny", value="deny"),
            ],
        )
        task = asyncio.create_task(dock.approval_panel.ask_approval(question))
        await pilot.pause()
        try:
            assert dock.approval_panel.styles.display == "block"
            assert dock.context_warn.display is True
            panel_text = _static_text(dock.approval_panel._actions)
            assert "Allow session" not in panel_text
            hints_text = _static_text(dock.key_hints)
            assert "Allow session" not in hints_text
            assert "Allow once" in hints_text
            dock.approval_panel.cancel()
            await task
        finally:
            if not task.done():
                dock.approval_panel.cancel()
                await asyncio.gather(task, return_exceptions=True)
        await pilot.pause()
        assert dock.approval_panel.styles.display == "none"


@pytest.mark.asyncio
async def test_cancelled_settle_shows_interrupt_transient_then_hides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sake.agent.loop import LoopResult, LoopStatus
    from sake.app.tui.turn_settlement import settle_final_turn

    app = _sake_app(tmp_path, monkeypatch)
    async with app.run_test(size=(100, 24)) as pilot:
        await pilot.pause()
        controller = pilot.app.controller
        runtime = pilot.app.runtime
        assert runtime is not None and controller is not None
        await pilot.app._mount_spinner()
        spinner = pilot.app._active_spinner
        assert spinner is not None
        await settle_final_turn(
            controller,
            LoopResult(
                status=LoopStatus.CANCELLED,
                steps=[],
                assistant_text="",
                stop_reason="cancelled",
            ),
            pilot.app.active_session_id,
            runtime,
            cycle_one_settled=True,
            update_header=lambda _app: None,
        )
        ui_sync.finish_turn_chrome(controller)
        await pilot.pause()
        slot = pilot.app.query_one("#turn-status")
        assert slot.display is True
        text = _static_text(spinner)
        assert text.startswith("⊘")
        assert "Interrupted" in text
        await _wait_predicate(lambda: slot.display is False and not slot.children)
        assert spinner._timer is None
        assert spinner._clear_timer is None
        assert pilot.app._active_spinner is None


async def _wait_predicate(predicate: Any, timeout: float = 4.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.05)
    raise AssertionError("condition not met in time")


@pytest.mark.asyncio
async def test_failed_settle_shows_fail_transient_then_hides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sake.agent.loop import LoopResult, LoopStatus
    from sake.app.tui.turn_settlement import settle_final_turn

    app = _sake_app(tmp_path, monkeypatch)
    async with app.run_test(size=(100, 24)) as pilot:
        await pilot.pause()
        controller = pilot.app.controller
        runtime = pilot.app.runtime
        assert runtime is not None and controller is not None
        await pilot.app._mount_spinner()
        spinner = pilot.app._active_spinner
        assert spinner is not None
        await settle_final_turn(
            controller,
            LoopResult(
                status=LoopStatus.TOOL_ERROR,
                steps=[],
                assistant_text="",
                error="provider exploded badly",
                stop_reason="tool_error",
            ),
            pilot.app.active_session_id,
            runtime,
            cycle_one_settled=True,
            update_header=lambda _app: None,
        )
        ui_sync.finish_turn_chrome(controller)
        await _wait_predicate(lambda: _static_text(spinner).startswith("✗"))
        assert "Failed: provider exploded badly" in _static_text(spinner)
        slot = pilot.app.query_one("#turn-status")
        assert slot.display is True
        await _wait_predicate(lambda: slot.display is False and not slot.children)
        assert spinner._timer is None
        assert spinner._clear_timer is None


@pytest.mark.asyncio
async def test_new_submission_replaces_interrupt_transient(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sake.agent.loop import LoopResult, LoopStatus
    from sake.app.tui.turn_settlement import settle_final_turn

    app = _sake_app(tmp_path, monkeypatch)
    async with app.run_test(size=(100, 24)) as pilot:
        await pilot.pause()
        controller = pilot.app.controller
        runtime = pilot.app.runtime
        assert runtime is not None and controller is not None
        await pilot.app._mount_spinner()
        old_spinner = pilot.app._active_spinner
        assert old_spinner is not None
        await settle_final_turn(
            controller,
            LoopResult(
                status=LoopStatus.CANCELLED,
                steps=[],
                assistant_text="",
                stop_reason="cancelled",
            ),
            pilot.app.active_session_id,
            runtime,
            cycle_one_settled=True,
            update_header=lambda _app: None,
        )
        ui_sync.finish_turn_chrome(controller)
        await _wait_predicate(lambda: "Interrupted" in _static_text(old_spinner))
        await pilot.app._mount_spinner()
        slot = pilot.app.query_one("#turn-status")
        await pilot.pause()
        assert old_spinner not in list(slot.children)
        assert pilot.app._active_spinner is not old_spinner
        assert "Interrupted" not in _static_text(pilot.app._active_spinner)


@pytest.mark.asyncio
async def test_double_escape_running_turn_shows_interrupt_then_hides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gate = asyncio.Event()

    class BlockingProvider:
        def __init__(self) -> None:
            from sake.provider.types.provider_config import ProviderConfig

            self.config = ProviderConfig()

        async def stream_chat_completion(self, *args: Any, **kwargs: Any) -> Any:
            await gate.wait()
            yield StreamEvent(type="done", response=_response("late"))

        async def create_chat_completion(self, *args: Any, **kwargs: Any) -> Any:
            await gate.wait()
            return _response("late")

        def request_options(self, **_kwargs: Any) -> dict[str, Any]:
            return {}

    from sake.provider.types import StreamEvent

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=BlockingProvider(),
    )
    app = SakeApp(runtime=runtime)
    async with app.run_test(size=(100, 24)) as pilot:
        await pilot.pause()
        task = asyncio.create_task(app.submit_text("do the long thing"))
        try:
            await _wait_predicate(
                lambda: (
                    pilot.app._active_spinner is not None
                    and pilot.app.host is not None
                    and pilot.app.host.snapshot(
                        pilot.app.active_session_id
                    ).status.value
                    in ("running", "waiting")
                )
            )
            spinner = pilot.app._active_spinner
            assert spinner is not None
            dock = pilot.app._dock()
            dock.focus_input()
            await pilot.press("escape")
            await pilot.pause()
            await pilot.press("escape")
            await _wait_predicate(lambda: "Interrupted" in _static_text(spinner))
            assert _static_text(spinner).startswith("⊘")
            slot = pilot.app.query_one("#turn-status")
            await _wait_predicate(lambda: slot.display is False)
            await task
        finally:
            gate.set()
            if not task.done():
                await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_resumed_complete_ledger_does_not_celebrate_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sake.agent.loop import LoopResult, LoopStatus
    from sake.app.tui.live_sessions import switch_session
    from sake.app.tui.turn_settlement import settle_final_turn

    app = _sake_app(tmp_path, monkeypatch)
    async with app.run_test(size=(100, 24)) as pilot:
        await pilot.pause()
        controller = pilot.app.controller
        runtime = pilot.app.runtime
        assert runtime is not None and controller is not None
        first_id = pilot.app.active_session_id
        assert first_id is not None
        runtime.tasks.create("one")
        runtime.tasks.apply("complete", id="T1")

        other = pilot.app.host.open_session(None)
        await switch_session(controller, other.record.meta.id)
        await switch_session(controller, first_id)
        runtime = pilot.app.runtime
        assert runtime is not None

        await pilot.app._mount_spinner()
        await settle_final_turn(
            controller,
            LoopResult(status=LoopStatus.COMPLETED, steps=[], assistant_text="done"),
            first_id,
            runtime,
            cycle_one_settled=True,
            update_header=lambda _app: None,
        )
        ui_sync.finish_turn_chrome(controller)
        await pilot.pause()
        slot = pilot.app.query_one("#turn-status")
        assert not slot.children

        runtime.tasks.create("two")
        runtime.tasks.apply("complete", id="T2")
        await pilot.app._mount_spinner()
        spinner = pilot.app._active_spinner
        assert spinner is not None
        await settle_final_turn(
            controller,
            LoopResult(status=LoopStatus.COMPLETED, steps=[], assistant_text="done"),
            first_id,
            runtime,
            cycle_one_settled=True,
            update_header=lambda _app: None,
        )
        ui_sync.finish_turn_chrome(controller)
        await pilot.pause()
        assert slot.display is True
        assert "2/2 tasks completed" in _static_text(spinner)


@pytest.mark.asyncio
async def test_startup_adopt_seeds_completed_ledger_no_celebration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sake.agent.loop import LoopResult, LoopStatus
    from sake.app.tui.turn_settlement import settle_final_turn

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=FakeProvider([_response("done"), _response("again")]),
    )
    runtime.tasks.create("one")
    runtime.tasks.apply("complete", id="T1")
    app = SakeApp(runtime=runtime)
    async with app.run_test(size=(100, 24)) as pilot:
        await pilot.pause()
        controller = pilot.app.controller
        assert controller is not None
        first_id = pilot.app.active_session_id
        assert first_id is not None
        live_runtime = pilot.app.runtime
        assert live_runtime is not None

        await pilot.app._mount_spinner()
        await settle_final_turn(
            controller,
            LoopResult(status=LoopStatus.COMPLETED, steps=[], assistant_text="done"),
            first_id,
            live_runtime,
            cycle_one_settled=True,
            update_header=lambda _app: None,
        )
        ui_sync.finish_turn_chrome(controller)
        await pilot.pause()
        slot = pilot.app.query_one("#turn-status")
        assert not slot.children

        live_runtime.tasks.create("two")
        live_runtime.tasks.apply("complete", id="T2")
        await pilot.app._mount_spinner()
        spinner = pilot.app._active_spinner
        assert spinner is not None
        await settle_final_turn(
            controller,
            LoopResult(status=LoopStatus.COMPLETED, steps=[], assistant_text="done"),
            first_id,
            live_runtime,
            cycle_one_settled=True,
            update_header=lambda _app: None,
        )
        ui_sync.finish_turn_chrome(controller)
        await pilot.pause()
        assert slot.display is True
        assert "2/2 tasks completed" in _static_text(spinner)

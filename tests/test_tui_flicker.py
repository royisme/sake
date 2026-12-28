from pathlib import Path

import pytest
from textual.containers import VerticalScroll

from sake.app.build import build_app_runtime
from sake.app.tui import SakeApp
from sake.app.tui.session_bar import SessionBar
from sake.app.tui.statusbar import StatusBar
from sake.session import FileTapeStore
from tests.test_tui import FakeProvider, _response


def _app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SakeApp:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=FakeProvider([_response("done")]),
    )
    return SakeApp(runtime=runtime)


@pytest.mark.asyncio
async def test_turn_does_not_shift_slot_or_transcript_viewport(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(tmp_path, monkeypatch)
    async with app.run_test(size=(90, 24)) as pilot:
        await pilot.pause()
        slot = pilot.app.query_one("#turn-status")
        transcript = pilot.app.query_one("#transcript", VerticalScroll)
        before = (slot.size.height, transcript.size.height)
        assert slot.display is False
        assert slot.size.height == 0

        await pilot.app._mount_spinner()
        await pilot.pause()
        assert slot.display is True
        assert slot.size.height == 1
        assert transcript.size.height == before[1] - 1

        pilot.app._stop_spinner()
        await pilot.pause()
        assert (slot.size.height, transcript.size.height) == before
        assert slot.display is False
        assert not slot.children

        await pilot.app.submit_text("hello")
        await pilot.pause()
        assert (slot.size.height, transcript.size.height) == before
        assert pilot.app._active_spinner is None


@pytest.mark.asyncio
async def test_status_bar_skips_identical_snapshot_and_avoids_layout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(tmp_path, monkeypatch)
    async with app.run_test(size=(90, 24)) as pilot:
        await pilot.pause()
        status = pilot.app.query_one("#status-line", StatusBar)
        calls: list[bool] = []
        original = status.refresh

        def spy(*args: object, **kwargs: object):
            calls.append(bool(kwargs.get("layout", False)))
            return original(*args, **kwargs)

        status.refresh = spy  # type: ignore[method-assign]
        data = status._data
        status.update(data)
        assert calls == []
        status.update(type(data)(pwd=data.pwd + "x"))
        assert calls == [False]


@pytest.mark.asyncio
async def test_wait_line_and_bars_skip_unchanged_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(tmp_path, monkeypatch)
    async with app.run_test(size=(90, 24)) as pilot:
        await pilot.pause()
        await pilot.app._mount_spinner()
        spinner = pilot.app._active_spinner
        assert spinner is not None
        # A zero start pins the elapsed label, which would otherwise tick over.
        spinner._start = 0.0
        spinner._render_active()
        first = spinner._last_text
        spinner._render_active()
        assert spinner._last_text is first

        bar = pilot.app.query_one("#session-bar", SessionBar)
        bar.update_data(bar._data)
        applied = bar._applied_text
        bar.update_data(bar._data)
        assert bar._applied_text is applied


@pytest.mark.asyncio
async def test_turn_end_settles_chrome_and_keeps_sidebar_on_demand(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(tmp_path, monkeypatch)
    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause()
        sidebar = pilot.app.query_one("#sidebar")
        await pilot.app.submit_text("hello")
        await pilot.pause()
        status = pilot.app.query_one("#status-line", StatusBar)
        assert status._data.turn_state != "thinking"
        assert pilot.app._active_spinner is None
        assert sidebar.display is False

        await pilot.app.submit_text("/task add wire the feature")
        await pilot.pause()
        assert sidebar.display is False
        await pilot.press("f2")
        await pilot.pause()
        assert sidebar.display is True

"""Tests for OSC 0 terminal title emission, sanitization, and lifecycle cleanup."""

from __future__ import annotations

import io
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from sake.app.build import build_app_runtime
from sake.app.tui import SakeApp, ui_sync
from sake.app.tui.osc_status import (
    OscTitleReporter,
    build_terminal_title,
    clear_terminal_title,
    emit_terminal_title,
    format_osc_0,
    sanitize_terminal_title,
)
from sake.session import FileTapeStore


class _FakeTty(io.StringIO):
    def isatty(self) -> bool:
        return True


class _FakeDriver:
    def __init__(self) -> None:
        self.writes: list[str] = []
        self.flushed = 0

    def write(self, data: str) -> None:
        self.writes.append(data)

    def flush(self) -> None:
        self.flushed += 1


class HeadlessDriver:
    def __init__(self) -> None:
        self.writes: list[str] = []

    def write(self, data: str) -> None:
        self.writes.append(data)

    def flush(self) -> None:
        pass


def test_sanitize_and_format_osc_0_strips_control_chars() -> None:
    dirty = "my\x1b]0;evil\x07\nproject\r\tname\x9b"
    cleaned = sanitize_terminal_title(dirty)
    assert "\x1b" not in cleaned
    assert "\x07" not in cleaned
    assert "\n" not in cleaned
    assert "\x9b" not in cleaned
    assert cleaned == "my ]0;evil project name"

    seq = format_osc_0("sake · mybot\x07\n")
    assert seq == "\x1b]0;sake · mybot\x07"
    assert format_osc_0(None) == "\x1b]0;\x07"
    assert format_osc_0("") == "\x1b]0;\x07"


def test_build_terminal_title_states_and_truncation() -> None:
    assert build_terminal_title("mybot") == "sake · mybot"
    assert build_terminal_title("mybot", turn_state="running") == "● sake · mybot"
    assert build_terminal_title("mybot", turn_state="thinking") == "● sake · mybot"
    assert build_terminal_title("mybot", turn_state="awaiting") == "◆ sake · mybot"
    assert build_terminal_title("mybot", turn_state="done") == "sake · mybot"

    long_title = "Implement feature alpha beta gamma delta"
    built = build_terminal_title("mybot", session_title=long_title)
    assert built.startswith("sake · mybot · ")
    session_part = built.split(" · ", 2)[2]
    assert len(session_part) <= 32
    assert session_part.endswith("…")


def test_osc_title_emits_without_hc_terminal_id_and_deduplicates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HC_TERMINAL_ID", raising=False)
    fake_tty = _FakeTty()
    original = sys.__stdout__
    try:
        sys.__stdout__ = fake_tty  # type: ignore[assignment]
        reporter = OscTitleReporter()
        assert reporter.emit("sake · mybot") is True
        assert reporter.emit("sake · mybot") is False
        assert reporter.emit("● sake · mybot") is True
        assert reporter.clear() is True
        assert fake_tty.getvalue() == (
            "\x1b]0;sake · mybot\x07\x1b]0;● sake · mybot\x07\x1b]0;\x07"
        )
    finally:
        sys.__stdout__ = original


def test_osc_title_skips_headless_driver_and_uses_real_driver(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HC_TERMINAL_ID", raising=False)
    fake_tty = _FakeTty()
    original = sys.__stdout__
    try:
        sys.__stdout__ = fake_tty  # type: ignore[assignment]
        headless_app = SimpleNamespace(_driver=HeadlessDriver())
        assert emit_terminal_title(headless_app, "sake · mybot") is False
        assert clear_terminal_title(headless_app) is False
        assert headless_app._driver.writes == []
        assert fake_tty.getvalue() == ""
    finally:
        sys.__stdout__ = original

    real_driver = _FakeDriver()
    app = SimpleNamespace(_driver=real_driver)
    assert emit_terminal_title(app, "sake · proj") is True
    assert clear_terminal_title(app) is True
    assert real_driver.writes == ["\x1b]0;sake · proj\x07", "\x1b]0;\x07"]
    assert real_driver.flushed == 2


class _TtyProxyDriver:
    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.writes: list[str] = []

    def write(self, data: str) -> None:
        self.writes.append(data)
        self._inner.write(data)

    def flush(self) -> None:
        self._inner.flush()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


@pytest.mark.asyncio
async def test_app_lifecycle_emits_and_clears_osc_title(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("HC_TERMINAL_ID", raising=False)

    store = FileTapeStore(tmp_path / "sessions")
    record = store.create(cwd=tmp_path, title="Fix auth")
    runtime = build_app_runtime(
        tmp_path, store=store, session_id=record.meta.id, trusted=True
    )

    fake_tty = _FakeTty()
    original = sys.__stdout__
    try:
        sys.__stdout__ = fake_tty  # type: ignore[assignment]
        headless_app = SakeApp(runtime=runtime, workspace=tmp_path, trusted=True)
        async with headless_app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
        assert fake_tty.getvalue() == ""
    finally:
        sys.__stdout__ = original

    app = SakeApp(runtime=runtime, workspace=tmp_path, trusted=True)
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        proxy = _TtyProxyDriver(app._driver)
        app._driver = proxy  # type: ignore[assignment]
        app._osc_title.reset()

        ui_sync.sync_chrome(app.controller)
        assert f"\x1b]0;sake · {tmp_path.name} · Fix auth\x07" in proxy.writes

        sm = app._transcript.state_machine
        sm.start_turn("go")
        ui_sync.sync_chrome(app.controller)
        assert f"\x1b]0;● sake · {tmp_path.name} · Fix auth\x07" in proxy.writes

        app.runtime.record.meta.title = "Renamed task"
        sm.complete_turn()
        ui_sync.sync_chrome(app.controller)
        assert f"\x1b]0;sake · {tmp_path.name} · Renamed task\x07" in proxy.writes

    assert proxy.writes[-1] == "\x1b]0;\x07"

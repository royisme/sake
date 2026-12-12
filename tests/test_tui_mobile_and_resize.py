"""Driver hardening, narrow-viewport responsiveness, and real PTY resize tests."""

from __future__ import annotations

import fcntl
import os
import pty
import re
import select
import signal
import struct
import subprocess
import sys
import termios
import time
from pathlib import Path
from typing import Any

import pytest
from textual.drivers.headless_driver import HeadlessDriver

from sake.app import welcome
from sake.app.build import build_app_runtime
from sake.app.tui.app import SakeApp
from sake.app.tui.blocks import WelcomeBox
from sake.app.tui.driver import SakeLinuxDriver, resolve_tui_driver
from sake.app.tui.screens.modals.login import LoginScreen
from sake.app.tui.screens.modals.sessions import SessionsPicker
from sake.app.tui.session_bar import SessionBar
from sake.app.tui.statusbar import StatusBar
from sake.app.tui.widgets import (
    COMPOSER_PLACEHOLDER,
    COMPOSER_PLACEHOLDER_NARROW,
    Composer,
)
from sake.provider.client import ProviderClient
from sake.provider.types.completion_response import CompletionResponse
from sake.provider.types.message import Message
from sake.session import FileTapeStore, SessionMeta

_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)")


class _StubProvider(ProviderClient):
    def __init__(self, model: str = "anthropic/claude-opus-5-5") -> None:
        self._model = model

    async def create_chat_completion(
        self, messages: list[Any], model: str | None = None, **kwargs: Any
    ) -> CompletionResponse:
        resp = CompletionResponse()
        resp.choices[0].message = Message(role="assistant", content="ok")
        return resp

    async def stream_chat_completion(
        self, messages: list[Any], model: str | None = None, **kwargs: Any
    ):
        if False:
            yield None


def _build_runtime(
    workspace: Path,
    sessions_dir: Path,
    *,
    model: str = "anthropic/claude-opus-5-5",
) -> tuple[Any, FileTapeStore]:
    store = FileTapeStore(sessions_dir)
    provider = _StubProvider()
    runtime = build_app_runtime(workspace, store=store, provider=provider)
    runtime.switch_provider(provider, profile="local", model=model)
    return runtime, store


def _strip_ansi(data: bytes) -> str:
    return _ANSI_RE.sub("", data.decode("utf-8", errors="replace"))


def _set_pty_size(fd: int, rows: int, cols: int) -> None:
    fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))


def _drain_pty(fd: int, duration: float) -> bytes:
    deadline = time.monotonic() + duration
    chunks: list[bytes] = []
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        ready, _, _ = select.select([fd], [], [], min(0.05, remaining))
        if not ready:
            continue
        try:
            chunk = os.read(fd, 65536)
        except OSError:
            break
        if not chunk:
            break
        chunks.append(chunk)
    return b"".join(chunks)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX LinuxDriver only")
def test_sake_linux_driver_never_disables_sigwinch_and_reads_ioctl_size(
    monkeypatch,
) -> None:
    from textual.drivers.linux_driver import LinuxDriver
    from textual.messages import InBandWindowResize

    assert resolve_tui_driver(LinuxDriver) is SakeLinuxDriver
    assert resolve_tui_driver(HeadlessDriver) is HeadlessDriver

    written: list[str] = []
    flushed: list[bool] = []
    driver = SakeLinuxDriver.__new__(SakeLinuxDriver)
    driver._in_band_window_resize = False
    driver.fileno = 1
    driver.write = written.append  # type: ignore[method-assign]
    driver.flush = lambda: flushed.append(True)  # type: ignore[method-assign]

    driver._query_in_band_window_resize()
    driver._enable_in_band_window_resize()
    driver.process_message(InBandWindowResize(True, False))

    assert written == []
    assert driver._in_band_window_resize is False

    monkeypatch.setenv("COLUMNS", "999")
    monkeypatch.setenv("LINES", "999")
    monkeypatch.setattr(
        os,
        "get_terminal_size",
        lambda _fd: os.terminal_size((62, 24)),
    )
    assert driver._get_terminal_size() == (62, 24)

    driver.clear_viewport()
    assert written == ["\x1b[2J\x1b[H"]
    assert flushed == [True]


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX LinuxDriver only")
def test_sake_linux_driver_falls_back_when_ioctl_fails(monkeypatch) -> None:
    from textual.drivers.linux_driver import LinuxDriver

    driver = SakeLinuxDriver.__new__(SakeLinuxDriver)
    driver.fileno = 1

    def _raise(_fd: int) -> os.terminal_size:
        raise OSError("not a tty")

    monkeypatch.setattr(os, "get_terminal_size", _raise)
    monkeypatch.setattr(LinuxDriver, "_get_terminal_size", lambda self: (80, 25))
    assert driver._get_terminal_size() == (80, 25)


def test_welcome_banner_is_narrow_friendly_sake_emblem() -> None:
    text = welcome.welcome_banner(
        "0.1.0",
        workspace="/Volumes/N-Code/software/myproject/python/mybot",
        model="anthropic/claude-opus-5-5",
        compact=True,
    )
    lines = text.splitlines()
    assert any("s a k e" in line for line in lines)
    assert any("乾杯 · cheers" in line for line in lines)
    assert all(len(line) <= 24 for line in lines)


@pytest.mark.asyncio
async def test_narrow_viewport_adapts_welcome_placeholder_cursor_and_modals(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    runtime, store = _build_runtime(ws, tmp_path / "sessions")
    app = SakeApp(runtime=runtime, workspace=ws, store=store, trusted=True)

    async with app.run_test(size=(60, 24)) as pilot:
        await pilot.pause()
        composer = app.query_one("#prompt-input", Composer)
        assert composer.cursor_blink is False
        assert composer.placeholder == COMPOSER_PLACEHOLDER_NARROW
        assert app.screen.has_class("-narrow")

        app.controller._show_welcome_banner()  # type: ignore[union-attr]
        await pilot.pause()
        welcome_text = str(app.query_one("#welcome", WelcomeBox).render())
        assert "s a k e" in welcome_text
        assert "乾杯 · cheers" in welcome_text

        status_text = str(app.query_one("#status-line", StatusBar).render())
        assert "○" in status_text
        assert "workspace" in status_text
        assert "ctx" in status_text
        assert app.query_one(SessionBar) is not None

        app.push_screen(LoginScreen())
        await pilot.pause()
        login_box = app.screen.query_one("#login-box")
        assert login_box.size.width <= 54
        await pilot.press("escape")
        await pilot.pause()

        meta = SessionMeta(id="s1", title="Test session", cwd=str(tmp_path))
        app.push_screen(SessionsPicker([meta]))
        await pilot.pause()
        sessions_box = app.screen.query_one("#sessions-box")
        assert sessions_box.size.width <= 54
        await pilot.press("escape")
        await pilot.pause()


@pytest.mark.asyncio
async def test_wide_viewport_keeps_full_placeholder_and_ctrl_l_redraw(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    runtime, store = _build_runtime(ws, tmp_path / "sessions")
    app = SakeApp(runtime=runtime, workspace=ws, store=store, trusted=True)
    cleared: list[bool] = []

    async with app.run_test(size=(100, 24)) as pilot:
        await pilot.pause()
        composer = app.query_one("#prompt-input", Composer)
        assert composer.placeholder == COMPOSER_PLACEHOLDER
        assert app.screen.has_class("-wide")

        app._driver.clear_viewport = lambda: cleared.append(True)  # type: ignore[attr-defined]
        await pilot.press("ctrl+l")
        await pilot.pause()
        assert cleared == [True]


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX PTY test")
def test_real_pty_survives_mode_2048_reply_sigwinch_resizes_and_idle_silence(
    tmp_path: Path,
) -> None:
    """Real PTY regression for Herdr: 120x30 -> 60x30 -> 60x20 -> 60x30 + idle."""
    home = tmp_path / "sake_home"
    home.mkdir()
    workspace = tmp_path / "mybot"
    workspace.mkdir()

    script = f"""
from pathlib import Path
from sake.app.build import build_app_runtime
from sake.app.tui import SakeApp
from sake.provider.client import ProviderClient
from sake.provider.types.completion_response import CompletionResponse
from sake.provider.types.message import Message
from sake.session import FileTapeStore

class _Stub(ProviderClient):
    def __init__(self) -> None:
        self._model = "anthropic/claude-opus-5-5"

    async def create_chat_completion(self, messages, model=None, **kwargs):
        resp = CompletionResponse()
        resp.choices[0].message = Message(role="assistant", content="ok")
        return resp
    async def stream_chat_completion(self, messages, model=None, **kwargs):
        if False:
            yield None

ws = Path({str(workspace)!r})
store = FileTapeStore(Path({str(home / "sessions")!r}))
provider = _Stub()
rt = build_app_runtime(ws, store=store, provider=provider)
rt.switch_provider(provider, profile="local", model="anthropic/claude-opus-5-5")
SakeApp(runtime=rt, workspace=ws, store=store, trusted=True).run()
"""
    master_fd, slave_fd = pty.openpty()
    _set_pty_size(master_fd, 30, 120)
    env = os.environ.copy()
    env.update(
        {
            "TERM": "xterm-256color",
            "SAKE_HOME": str(home),
            "COLUMNS": "120",
            "LINES": "30",
        }
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", script],
        cwd=str(Path.cwd()),
        stdin=slave_fd,
        stdout=slave_fd,
        stderr=slave_fd,
        env=env,
        close_fds=True,
        start_new_session=True,
    )
    os.close(slave_fd)
    try:
        initial = _drain_pty(master_fd, 1.4)
        assert b"\x1b[?2048$p" not in initial
        assert b"\x1b[?2048h" not in initial
        assert b"\x1b[?1049h" in initial

        os.write(master_fd, b"\x1b[?2048;2$y")
        _drain_pty(master_fd, 0.2)

        _set_pty_size(master_fd, 30, 60)
        os.kill(proc.pid, signal.SIGWINCH)
        narrow_out = _drain_pty(master_fd, 0.8)
        assert b"\x1b[2J\x1b[H" in narrow_out
        narrow_plain = _strip_ansi(narrow_out)
        assert "Ask sake" not in narrow_plain
        assert "sake" in narrow_plain or "ctx" in narrow_plain
        assert "Esc\u00d72 int" not in narrow_plain
        assert "s a k e" in narrow_plain
        assert welcome.format_version_tag() in narrow_plain
        assert "乾杯 · cheers" in narrow_plain

        _set_pty_size(master_fd, 20, 60)
        os.kill(proc.pid, signal.SIGWINCH)
        short_out = _drain_pty(master_fd, 0.6)
        assert b"\x1b[2J\x1b[H" in short_out

        _set_pty_size(master_fd, 30, 60)
        os.kill(proc.pid, signal.SIGWINCH)
        _drain_pty(master_fd, 0.6)

        idle_out = _drain_pty(master_fd, 1.1)
        assert idle_out == b"", f"Unexpected idle redraw bytes: {idle_out[:120]!r}"

        os.write(master_fd, b"\x04")
        proc.wait(timeout=5)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
        os.close(master_fd)


@pytest.mark.asyncio
async def test_first_trust_plays_open_animation_and_typing_settles_immediately(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """First-visit trust=Yes plays 開酒 · open; first keystroke settles timer."""
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.delenv("SAKE_NO_MOTION", raising=False)
    ws = tmp_path / "fresh_ws"
    ws.mkdir()
    store = FileTapeStore(tmp_path / "sessions")
    app = SakeApp(workspace=ws, store=store, provider=_StubProvider(), trusted=None)

    async with app.run_test(size=(80, 26)) as pilot:
        await pilot.pause()
        # Accept the inline trust prompt ("Yes" is the default selection).
        await pilot.press("enter")
        await pilot.pause(0.05)

        box = app.query_one("#welcome", WelcomeBox)
        assert getattr(app, "_welcome_mode", None) == "open"
        assert box._timer is not None
        assert "開酒 · open" in str(box.render())

        # First keystroke in composer immediately settles the welcome animation.
        await pilot.press("h")
        await pilot.pause(0.02)
        assert box._timer is None
        assert "開酒 · open" in str(box.render())


@pytest.mark.asyncio
async def test_returning_visit_plays_pour_and_history_hides_welcome(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Empty returning session plays 乾杯 · cheers; resumed history hides #welcome."""
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.delenv("SAKE_NO_MOTION", raising=False)
    ws = tmp_path / "workspace"
    ws.mkdir()

    runtime, store = _build_runtime(ws, tmp_path / "sessions")
    app = SakeApp(runtime=runtime, workspace=ws, store=store, trusted=True)
    async with app.run_test(size=(80, 26)) as pilot:
        await pilot.pause(0.05)
        box = app.query_one("#welcome", WelcomeBox)
        assert getattr(app, "_welcome_mode", None) == "pour"
        assert "乾杯 · cheers" in str(box.render())
        assert "▀" in str(box.render()) or "▄" in str(box.render())

    # Append a user turn to the tape and relaunch -> welcome must be removed.
    runtime.record.tape.append_user("hello")
    resumed = SakeApp(runtime=runtime, workspace=ws, store=store, trusted=True)
    async with resumed.run_test(size=(80, 26)) as pilot:
        await pilot.pause()
        assert list(resumed.query("#welcome")) == []

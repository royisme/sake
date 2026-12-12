"""Non-blocking Esc-Esc / Ctrl+C turn interrupt watcher over a raw stdin fd."""

from __future__ import annotations

import asyncio
import contextlib
import errno
import os
import sys
import time
from collections.abc import Callable
from typing import Any

_CTRL_C = b"\x03"
_ESC = b"\x1b"


def _readable_stream(stream: Any) -> bool:
    try:
        return bool(stream.isatty()) and isinstance(stream.fileno(), int)
    except (AttributeError, OSError, ValueError):
        return False


class TurnInterruptWatcher:
    """Interrupt a running turn on Ctrl+C or a second Esc inside ``window_s``."""

    def __init__(
        self,
        on_interrupt: Callable[[], None],
        on_arm: Callable[[], None] | None = None,
        *,
        window_s: float = 2.0,
        esc_delay_s: float = 0.03,
        stream: Any = None,
    ) -> None:
        self.on_interrupt = on_interrupt
        self.on_arm = on_arm
        self.window_s = window_s
        self.esc_delay_s = esc_delay_s
        self._stream = stream
        self._active_stream: Any = None
        self._fd: int | None = None
        self._saved: list[Any] | None = None
        self._termios: Any = None
        self._reader_attached = False
        self._suspended = False
        self._armed_until = 0.0
        self._pending_esc = False
        self._esc_timer: asyncio.TimerHandle | None = None

    async def __aenter__(self) -> TurnInterruptWatcher:
        """Start watching when stdin is a real TTY; otherwise stay a no-op."""
        self._active_stream = sys.stdin if self._stream is None else self._stream
        self._attach(self._active_stream)
        return self

    async def __aexit__(self, *exc_info: Any) -> None:
        """Stop the reader, cancel pending timers, and restore stdin attributes."""
        self._suspended = False
        self._active_stream = None
        self._teardown()

    def suspend(self) -> None:
        """Temporarily yield the TTY (e.g. while an inline picker owns stdin)."""
        if self._fd is None:
            return
        self._teardown()
        self._suspended = True

    def resume(self) -> None:
        """Re-attach to the TTY after a prior ``suspend()``."""
        if not self._suspended or self._active_stream is None:
            return
        self._suspended = False
        self._attach(self._active_stream)

    def _attach(self, stream: Any) -> None:
        if not _readable_stream(stream):
            return
        try:
            import termios
            import tty
        except ImportError:
            return
        fd = stream.fileno()
        saved: list[Any] | None = None
        try:
            saved = termios.tcgetattr(fd)
            # cbreak keeps OPOST and line wrap; clearing ISIG keeps Ctrl+C a byte.
            # Never set O_NONBLOCK on fd 0: TTY fds 0/1/2 share one open file
            # description, so O_NONBLOCK would make stdout fail with EAGAIN.
            tty.setcbreak(fd)
            attrs = termios.tcgetattr(fd)
            attrs[3] &= ~termios.ISIG
            termios.tcsetattr(fd, termios.TCSADRAIN, attrs)
            asyncio.get_running_loop().add_reader(fd, self._on_readable)
        except (OSError, RuntimeError, ValueError, NotImplementedError, termios.error):
            if saved is not None:
                with contextlib.suppress(OSError):
                    termios.tcsetattr(fd, termios.TCSADRAIN, saved)
            return
        self._fd = fd
        self._saved = saved
        self._termios = termios
        self._reader_attached = True

    def _teardown(self) -> None:
        try:
            self._cancel_esc_timer()
            self._detach_reader()
        finally:
            self._restore()

    def _detach_reader(self) -> None:
        if self._fd is None or not self._reader_attached:
            return
        with contextlib.suppress(RuntimeError, ValueError, NotImplementedError):
            asyncio.get_running_loop().remove_reader(self._fd)
        self._reader_attached = False

    def _restore(self) -> None:
        fd, saved, termios_mod = self._fd, self._saved, self._termios
        self._fd = self._saved = self._termios = None
        self._reader_attached = False
        self._armed_until = 0.0
        self._cancel_esc_timer()
        if fd is not None and saved is not None and termios_mod is not None:
            with contextlib.suppress(OSError):
                termios_mod.tcsetattr(fd, termios_mod.TCSADRAIN, saved)

    def _cancel_esc_timer(self) -> None:
        if self._esc_timer is not None:
            self._esc_timer.cancel()
            self._esc_timer = None
        self._pending_esc = False

    def _confirm_pending_escape(self) -> None:
        self._esc_timer = None
        if self._pending_esc:
            self._pending_esc = False
            self._press_escape()

    def _schedule_escape(self) -> None:
        if self.esc_delay_s <= 0:
            self._press_escape()
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            self._press_escape()
            return
        self._pending_esc = True
        self._esc_timer = loop.call_later(
            self.esc_delay_s, self._confirm_pending_escape
        )

    def _on_readable(self) -> None:
        if self._fd is None:
            return
        try:
            data = os.read(self._fd, 1024)
        except BlockingIOError:
            return
        except InterruptedError:
            return
        except OSError as exc:
            if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK, errno.EINTR):
                return
            self._detach_reader()
            return
        if not data:
            self._detach_reader()
            return
        self.feed_bytes(data)

    def feed_bytes(self, data: bytes) -> None:
        """Interpret raw stdin bytes, so tests need no real TTY."""
        if not data:
            return
        if _CTRL_C in data:
            self._cancel_esc_timer()
            self._armed_until = 0.0
            self.on_interrupt()
            return
        if not data.strip(_ESC):
            if self._pending_esc:
                self._cancel_esc_timer()
                self._press_escape()
            if len(data) == 1:
                self._schedule_escape()
            else:
                for _ in data:
                    self._press_escape()
            return
        # Any other key, including split CSI/SS3 arrows, cancels and disarms Esc.
        self._cancel_esc_timer()
        self._armed_until = 0.0

    def _press_escape(self) -> None:
        now = time.monotonic()
        if now < self._armed_until:
            self._armed_until = 0.0
            self.on_interrupt()
            return
        self._armed_until = now + self.window_s
        if self.on_arm is not None:
            self.on_arm()


__all__ = ["TurnInterruptWatcher"]

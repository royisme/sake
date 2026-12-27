"""Terminal driver hardening for remote/mobile PTYs (Herdr, Ghostty, tmux)."""

from __future__ import annotations

import os
import sys
from typing import TYPE_CHECKING, Any

from sake.app.tui.terminal_keys import (
    ENABLE_MODIFIED_KEYS,
    RESET_MODIFIED_KEYS,
    install_key_sequences,
)

if TYPE_CHECKING:
    from textual.driver import Driver

if sys.platform != "win32":
    from textual.drivers.linux_driver import LinuxDriver
    from textual.events import AppFocus
    from textual.messages import InBandWindowResize

    class SakeLinuxDriver(LinuxDriver):
        """Linux/macOS driver that keeps POSIX ``SIGWINCH`` active across proxies.

        Textual's default ``LinuxDriver`` enables DEC mode 2048 when the initial
        terminal (such as Ghostty) advertises support, then ignores ``SIGWINCH``.
        Remote terminal proxies like Herdr resize the PTY via ``TIOCSWINSZ`` +
        ``SIGWINCH`` without sending mode-2048 reports, leaving the TUI stuck at
        the desktop width. Disabling mode 2048 and preferring ``os.get_terminal_size``
        keeps resize events live everywhere.
        """

        def start_application_mode(self) -> None:
            super().start_application_mode()
            self.write(ENABLE_MODIFIED_KEYS)
            self.flush()

        def stop_application_mode(self) -> None:
            self.write(RESET_MODIFIED_KEYS)
            super().stop_application_mode()

        def _query_in_band_window_resize(self) -> None:
            return None

        def _enable_in_band_window_resize(self) -> None:
            return None

        def process_message(self, message: Any) -> None:
            if isinstance(message, InBandWindowResize):
                return
            if isinstance(message, AppFocus):
                self.reassert_input_modes()
            super().process_message(message)

        def reassert_input_modes(self) -> None:
            """Resend mouse and bracketed-paste modes to the current viewer.

            A viewer that reattaches to the PTY (Herdr switching tabs or
            reconnecting from mobile) starts without the modes Textual set at
            startup, so wheel/swipe scrolling silently stops working.
            """
            self._enable_mouse_support()
            self._enable_bracketed_paste()
            self.flush()

        def _get_terminal_size(self) -> tuple[int, int]:
            try:
                size = os.get_terminal_size(self.fileno)
            except OSError:
                return super()._get_terminal_size()
            width = size.columns or 80
            height = size.lines or 25
            return width, height

        def clear_viewport(self) -> None:
            """Erase stale cells in the alternate buffer before a full repaint."""
            self.write("\x1b[2J\x1b[H")
            self.reassert_input_modes()

else:  # pragma: no cover - Windows fallback
    SakeLinuxDriver = None  # type: ignore[assignment,misc]


def resolve_tui_driver(default_driver: type[Driver]) -> type[Driver]:
    """Swap Textual's default ``LinuxDriver`` for :class:`SakeLinuxDriver`."""
    install_key_sequences()
    if sys.platform != "win32" and default_driver is LinuxDriver:
        return SakeLinuxDriver
    return default_driver


__all__ = ["SakeLinuxDriver", "resolve_tui_driver"]

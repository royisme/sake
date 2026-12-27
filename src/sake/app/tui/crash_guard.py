"""Keep a running TUI alive when a handler, worker, timer, or render raises."""

from __future__ import annotations

import logging
import time

from textual.app import App
from textual.message import Message
from textual.message_pump import MessagePump
from textual.worker import WorkerFailed

_log = logging.getLogger(__name__)
_REPEAT_WINDOW_S = 5.0


class CrashGuard(App[None]):
    """Report unexpected errors instead of exiting, once the session is usable.

    A failure before that (bad config, compose error) leaves nothing to return
    to, so Textual's exit-with-traceback still applies.
    """

    _last_crash: tuple[str, float] = ("", 0.0)

    def _can_contain_errors(self) -> bool:
        return not self._exit and getattr(self, "mode", None) is not None

    def _handle_exception(self, error: Exception) -> None:
        if not self._can_contain_errors():
            super()._handle_exception(error)
            return
        # ``run_test`` re-raises this, so tests still fail on a contained error.
        if self._exception is None:
            self._exception = error
            self._exception_event.set()
        cause = error.error if isinstance(error, WorkerFailed) else error
        report = f"{type(cause).__name__}: {cause}"
        previous, seen_at = self._last_crash
        now = time.monotonic()
        self._last_crash = (report, now)
        # A broken render or timer raises on every tick; one report is enough.
        if report == previous and now - seen_at < _REPEAT_WINDOW_S:
            return
        _log.error("contained TUI error", exc_info=cause)
        self.notify(
            report,
            title="Unexpected error (details in sake.log)",
            severity="error",
            timeout=15,
            markup=False,
        )


_textual_dispatch = MessagePump._dispatch_message


async def _contained_dispatch(self: MessagePump, message: Message) -> None:
    """Stop a handler error before it reaches the widget's message loop.

    Textual ends that loop on the first error, so reporting alone would leave
    the composer deaf, or an open modal impossible to close.
    """
    try:
        await _textual_dispatch(self, message)
    except Exception as error:
        app = self.app
        if (
            self._closing
            or not isinstance(app, CrashGuard)
            or not app._can_contain_errors()
        ):
            raise
        app._handle_exception(error)


MessagePump._dispatch_message = _contained_dispatch


__all__ = ["CrashGuard"]

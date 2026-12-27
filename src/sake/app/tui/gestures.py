"""Two-press Ctrl+C, Esc, and Ctrl+D gestures for the composer and running turns."""

from __future__ import annotations

import contextlib
import time
from typing import Any

from textual.css.query import NoMatches

from sake.agent.harness.ask import Choice, Question
from sake.app.tui.shell_mode import cancel_shell
from sake.app.tui.turns import _attachment_bar, _has_draft_attachments, is_running
from sake.app.tui.widgets import Composer


def _notice(app: Any, text: str) -> None:
    """Show a short-lived footer prompt; it never enters the transcript."""
    with contextlib.suppress(NoMatches):
        app._dock().key_hints.show_notice(text)


def _clear_notice(app: Any) -> None:
    with contextlib.suppress(NoMatches):
        app._dock().key_hints.clear_notice()


def _clear_draft(app: Any, composer: Composer, bar: Any) -> None:
    composer.clear_draft()
    with contextlib.suppress(Exception):
        if bar is not None:
            bar.clear()
    app._hide_slash_complete()


async def action_ctrl_c(app: Any) -> None:
    """Implement draft-clear, arm, and exit Ctrl+C states.

    A non-empty composer is only ever cleared. With the composer empty the
    first press arms the exit gesture (notification + transcript hint, never a
    steering message); a second press within the interrupt window aborts the
    running turn (if any) and exits. Ctrl+D remains the single-press quit.
    """
    composer = app.query_one("#prompt-input", Composer)
    bar = _attachment_bar(app)
    if composer.text or (bar is not None and bar.has_attachments()):
        _clear_draft(app, composer, bar)
        app._last_ctrl_c = None
        return
    if cancel_shell(app):
        return
    now = time.monotonic()
    within_window = (
        app._last_ctrl_c is not None
        and now - app._last_ctrl_c < app._CTRL_C_INTERRUPT_WINDOW
    )
    if within_window:
        if is_running(app):
            await app._abort_turn()
        await ctrl_d_quit(app)
        app._last_ctrl_c = None
        return
    app._last_ctrl_c = now
    if is_running(app):
        _notice(app, "Press Ctrl+C again to stop the turn and exit")
    else:
        _notice(app, "Press Ctrl+C again to exit")


async def ctrl_d_quit(app: Any) -> None:
    """Quit on Ctrl+D, confirming once when host work is active."""
    composer = app.query_one("#prompt-input", Composer)
    if composer.text or _has_draft_attachments(app):
        return  # don't discard a draft
    active = []
    host = app.host
    if host is not None:
        for meta in host.list_sessions():
            if host.snapshot(meta.id).status.value in ("running", "waiting"):
                active.append(meta)
    if active:
        assert host is not None
        answer = await app.ask_user(
            Question(
                prompt=f"Stop {len(active)} active session(s) and exit?",
                options=[
                    Choice(label="Stop and exit", value="accept"),
                    Choice(label="Keep running", value="deny"),
                ],
            )
        )
        if answer != "accept":
            app._dock().focus_input()
            return
        await host.stop()
    await app._goodbye_exit()


async def action_escape(app: Any) -> None:
    """Two presses of ESC interrupt a running turn, or clear an idle draft.

    A running ``!`` command stops on the first press. Otherwise the first press
    only primes the gesture with a footer notice, and the second press within
    the interrupt window acts.
    """
    if cancel_shell(app):
        return
    running = is_running(app)
    composer = app.query_one("#prompt-input", Composer)
    bar = _attachment_bar(app)
    has_draft = bool(composer.text) or (bar is not None and bar.has_attachments())
    if not running and not has_draft:
        app._last_escape = None
        return
    now = time.monotonic()
    last = getattr(app, "_last_escape", None)
    if last is None or now - last >= app._CTRL_C_INTERRUPT_WINDOW:
        app._last_escape = now
        action = "interrupt" if running else "clear the draft"
        _notice(app, f"Press Esc again to {action}")
        return
    app._last_escape = None
    _clear_notice(app)
    if running:
        await app._abort_turn()
    else:
        _clear_draft(app, composer, bar)

"""Two-press Ctrl+C, Esc, and Ctrl+D gestures for the composer and running turns."""

from __future__ import annotations

import contextlib
import time
from typing import Any

from textual.css.query import NoMatches

from sake.agent.harness.ask import Choice, Question
from sake.app.tui.input_history import tape_prompts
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


def _second_press(app: Any, attribute: str) -> bool:
    """Arm a two-press gesture, or report that this press completes it."""
    now, last = time.monotonic(), getattr(app, attribute, None)
    done = last is not None and now - last < app._CTRL_C_INTERRUPT_WINDOW
    setattr(app, attribute, None if done else now)
    return done


async def action_ctrl_c(app: Any) -> None:
    """Interrupt a running turn, clear the draft, or exit on a second press.

    An interrupt keeps the draft. With nothing running and nothing typed, the
    first press only arms the exit gesture with a footer notice.
    """
    if cancel_shell(app):
        return
    if is_running(app):
        await app._abort_turn()
        return
    composer = app.query_one("#prompt-input", Composer)
    bar = _attachment_bar(app)
    if composer.text or (bar is not None and bar.has_attachments()):
        _clear_draft(app, composer, bar)
        app._last_ctrl_c = None
        return
    if _second_press(app, "_last_ctrl_c"):
        await ctrl_d_quit(app)
    else:
        _notice(app, "Press Ctrl+C again to exit")


async def action_ctrl_d(app: Any) -> None:
    """Exit on the second Ctrl+D; the first one only shows a footer notice."""
    composer = app.query_one("#prompt-input", Composer)
    if composer.text or _has_draft_attachments(app):
        return
    if _second_press(app, "_last_ctrl_d"):
        await ctrl_d_quit(app)
    else:
        _notice(app, "Press Ctrl+D again to exit")


async def ctrl_d_quit(app: Any) -> None:
    """Quit, confirming once when host work is active."""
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
    """Interrupt a running command or turn; when idle, two presses act.

    The second idle press clears the draft, or opens the rewind picker when
    there is none. The first one shows what the second will do.
    """
    if cancel_shell(app):
        return
    if is_running(app):
        app._last_escape = None
        await app._abort_turn()
        return
    composer = app.query_one("#prompt-input", Composer)
    bar = _attachment_bar(app)
    has_draft = bool(composer.text) or (bar is not None and bar.has_attachments())
    if not has_draft and not _can_rewind(app):
        app._last_escape = None
        return
    if not _second_press(app, "_last_escape"):
        action = "clear the draft" if has_draft else "rewind"
        _notice(app, f"Press Esc again to {action}")
        return
    _clear_notice(app)
    if has_draft:
        _clear_draft(app, composer, bar)
    else:
        await app._run_command("/rewind")


def _can_rewind(app: Any) -> bool:
    runtime = app.runtime
    return runtime is not None and bool(tape_prompts(runtime.record.tape))

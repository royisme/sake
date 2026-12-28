"""Change the effort level from the prompt, without opening ``/effort``."""

from __future__ import annotations

from typing import TYPE_CHECKING

from sake.app.commands.effort_cmd import step_effort

if TYPE_CHECKING:
    from textual import events

    from sake.app.tui.widgets import Composer

_STEPS = {"shift+up": 1, "shift+down": -1}
# Second key of Ctrl+X, for terminals that keep Shift+arrows to themselves.
_CHORD_STEPS = {"equals_sign": 1, "minus": -1}


def handle_effort_key(composer: Composer, event: events.Key) -> bool:
    """Apply an effort shortcut; return True when ``event`` was one."""
    after_prefix, composer.effort_prefix = composer.effort_prefix, False
    if event.key == "ctrl+x" and composer.selection.is_empty:
        composer.effort_prefix = True
        _consume(event)
        return True
    step = (_CHORD_STEPS if after_prefix else _STEPS).get(event.key)
    if step is None:
        return False
    _consume(event)
    controller = getattr(composer.app, "controller", None)
    runtime = getattr(controller, "runtime", None)
    if runtime is not None:
        from sake.app.tui import ui_sync
        from sake.app.tui.key_hints import KeyHintBar

        message = step_effort(runtime, step)
        ui_sync.sync_chrome(controller)
        composer.app.query_one(KeyHintBar).show_notice(message)
    return True


def _consume(event: events.Key) -> None:
    event.prevent_default()
    event.stop()


__all__ = ["handle_effort_key"]

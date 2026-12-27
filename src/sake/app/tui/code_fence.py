"""Code fence with a language/copy header for longer or labelled blocks."""

from __future__ import annotations

import contextlib
from typing import Any

from textual.app import ComposeResult
from textual.containers import Horizontal
from textual.css.query import NoMatches
from textual.timer import Timer
from textual.widgets import Button, Label
from textual.widgets._markdown import Markdown, MarkdownBlock, MarkdownFence

_COMPACT_MAX_LINES = 4
_COPY_FEEDBACK_SECONDS = 1.5


class _CopyButton(Button):
    """Copy action that never steals keyboard focus from the composer."""

    can_focus = False
    FOCUS_ON_CLICK = False


class SakeCodeFence(MarkdownFence):
    """Markdown fence that offers a copy action once a block earns a header."""

    DEFAULT_CSS = """
    SakeCodeFence {
        padding: 0;
        margin: 1 0;
        overflow: scroll hidden;
        scrollbar-size-horizontal: 0;
        scrollbar-size-vertical: 0;
        width: 1fr;
        max-width: 100%;
        height: auto;
        color: $foreground;
        background: $surface;
        border-left: tall $border;
        &:light {
            background: $surface;
            color: $foreground;
        }
        &:ansi {
            background: transparent;
            margin: 0;
            & > Label {
                padding: 1 0;
            }
            & .code-fence-header {
                background: transparent;
            }
        }
        & > Label {
            padding: 0 2 1 2;
        }
    }
    SakeCodeFence.-compact {
        margin: 0 0 1 0;
        & > Label {
            padding: 0 2;
        }
    }
    SakeCodeFence .code-fence-header {
        height: 1;
        layout: horizontal;
        padding: 0 2;
        background: $surface;
        color: $text-muted;
    }
    SakeCodeFence .code-fence-language {
        width: 1fr;
        color: $text-secondary;
    }
    SakeCodeFence .code-copy-button {
        width: auto;
        height: 1;
        min-width: 15;
        padding: 0 1;
        background: transparent;
        color: $text-secondary;
        border: none;
        &:hover {
            background: $boost;
            color: $foreground;
        }
    }
    """

    def __init__(self, markdown: Markdown, token: Any, code: str) -> None:
        super().__init__(markdown, token, code)
        self._copy_timer: Timer | None = None

    @property
    def _is_compact(self) -> bool:
        return (
            not self.lexer.strip() and len(self.code.splitlines()) <= _COMPACT_MAX_LINES
        )

    def compose(self) -> ComposeResult:
        with Horizontal(classes="code-fence-header"):
            yield Label(
                self.lexer.strip() or "text",
                classes="code-fence-language",
                markup=False,
            )
            yield _CopyButton("Copy", classes="code-copy-button", compact=True)
        yield Label(self._highlighted_code, id="code-content", expand=True)

    def on_mount(self) -> None:
        self._sync_header()

    def on_unmount(self) -> None:
        self._stop_copy_timer()

    def notify_style_update(self) -> None:
        super().notify_style_update()
        self._sync_header()

    async def _update_from_block(self, block: MarkdownBlock) -> None:
        await super()._update_from_block(block)
        self._sync_header()

    def _sync_header(self) -> None:
        self.set_class(self._is_compact, "-compact")
        with contextlib.suppress(NoMatches):
            self.query_one(".code-fence-header").display = not self._is_compact
            self.query_one(".code-fence-language", Label).update(
                self.lexer.strip() or "text"
            )
        if self._copy_timer is None:
            self._set_copy_label("Copy")

    def _set_copy_label(self, label: str) -> None:
        with contextlib.suppress(NoMatches):
            self.query_one(".code-copy-button", _CopyButton).label = label

    def _stop_copy_timer(self) -> None:
        if self._copy_timer is not None:
            self._copy_timer.stop()
            self._copy_timer = None

    def _reset_copy_button(self) -> None:
        self._stop_copy_timer()
        self._set_copy_label("Copy")

    async def on_button_pressed(self, event: Button.Pressed) -> None:
        if "code-copy-button" not in event.button.classes:
            return
        event.stop()
        app: Any = self.app
        route = await app.deliver_copy(self.code)
        # A terminal never confirms an OSC 52 write, so do not claim it worked.
        self._set_copy_label("Sent to terminal" if route == "terminal" else "Copied")
        self._stop_copy_timer()
        self._copy_timer = self.set_timer(
            _COPY_FEEDBACK_SECONDS, self._reset_copy_button
        )


__all__ = ["SakeCodeFence"]

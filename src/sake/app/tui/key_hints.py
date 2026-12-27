"""State-dependent keyboard hints shown below the input area."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import Any

from rich.cells import cell_len
from rich.text import Text
from textual import events
from textual.visual import VisualType
from textual.widgets import Static

from sake.app.tui.theme import SakeTheme, get_theme, theme_for_app

SHORTCUTS_HELP = (
    "Enter Send/Steer · Ctrl+Q/Alt+Enter Queue · ↑ Recall queued/history · "
    "Ctrl+J Newline · Ctrl+T Focus blocks · ↑/↓ Select block · Enter Toggle block · "
    "Ctrl+O Reasoning/output · Ctrl+B Background · Esc Esc Interrupt · "
    "Alt+R Retry · Alt+F Fix · Shift+Tab Cycle mode · F2 Workspace · "
    "F6 Switch pane · ? / F1 Help · "
    "Ctrl+P Switch model · Ctrl+D Quit · / Commands"
)


@dataclass(frozen=True)
class KeyHint:
    """One key name and its short description."""

    key: str
    label: str


def hints_for_state(
    state: str,
    *,
    context_warn: bool = False,
    narrow: bool = False,
    suggestion: bool = False,
    allow_session: bool = True,
    allow_label: str = "Allow session",
    pending: bool = False,
) -> tuple[list[KeyHint], KeyHint | None]:
    """Return the ``(left, right)`` hints for a turn state."""
    if state in ("idle", "done"):
        help_hint = KeyHint("?", "Help" if narrow else "Shortcuts")
        if context_warn:
            left = [KeyHint("/compact", "Compact"), KeyHint("/new", "New session")]
            if suggestion:
                left = [KeyHint("Tab", "Accept"), *left]
            return (left[:2] if narrow else left), help_hint
        if pending:
            left = [KeyHint("↑", "Queue")]
            if suggestion:
                left = [KeyHint("Tab", "Accept"), *left]
            return left, help_hint
        if not suggestion:
            return [], None
        return [KeyHint("Tab", "Accept")], help_hint
    if state == "thinking":
        left = [
            KeyHint("Esc Esc", "Stop"),
            KeyHint("Enter", "Steer"),
            KeyHint("Ctrl+Q", "Queue"),
            KeyHint("Ctrl+O", "Details"),
        ]
        if narrow:
            return left[:1], KeyHint("?", "Help")
        return left, None
    if state == "running":
        left = [
            KeyHint("Esc Esc", "Stop"),
            KeyHint("Enter", "Steer"),
            KeyHint("Ctrl+Q", "Queue"),
            KeyHint("Ctrl+B", "Background"),
            KeyHint("Ctrl+O", "Details"),
        ]
        if narrow:
            return left[:1], KeyHint("?", "Help")
        return left, None
    if state == "awaiting":
        left = [KeyHint("y", "Allow once")]
        if allow_session:
            left.append(KeyHint("a", allow_label))
        return [*left, KeyHint("e", "Edit"), KeyHint("n", "Deny")], None
    if state == "failed":
        left = [
            KeyHint("Alt+R", "Retry"),
            KeyHint("Alt+F", "Fix with sake"),
            KeyHint("Ctrl+O", "Full stderr"),
        ]
        return (left[:2] if narrow else left), None
    if state == "interrupted":
        return [
            KeyHint("Enter", "Continue"),
            KeyHint("/undo", "Undo turn"),
        ], None
    return [], None


def _hint_text(hints: list[KeyHint], theme: SakeTheme) -> Text:
    out = Text()
    for index, hint in enumerate(hints):
        if index:
            out.append("  ")
        out.append(hint.key, style=theme.get("fg"))
        out.append(" ")
        out.append(hint.label, style=theme.get("muted"))
    return out


def _plain_len(hints: list[KeyHint]) -> int:
    if not hints:
        return 0
    total = sum(cell_len(h.key) + 1 + cell_len(h.label) for h in hints)
    return total + 2 * (len(hints) - 1)


_KNOWN_STATES = frozenset(
    {"idle", "thinking", "running", "awaiting", "done", "failed", "interrupted"}
)


class KeyHintBar(Static):
    """One-line hint bar reflecting the current turn state."""

    DEFAULT_CSS = """
    KeyHintBar {
        height: 1;
        padding: 0 2;
        color: $text-muted;
    }
    """

    def __init__(
        self,
        state: str = "idle",
        *,
        context_warn: bool = False,
        suggestion: bool = False,
        allow_session: bool = True,
        **kwargs: Any,
    ) -> None:
        self._state = state
        self._context_warn = context_warn
        self._suggestion = suggestion
        self._allow_session = allow_session
        self._allow_label = "Allow session"
        self._pending = False
        super().__init__(
            self.build_text(
                state,
                0,
                context_warn=context_warn,
                suggestion=suggestion,
                allow_session=allow_session,
            ),
            **kwargs,
        )
        left, right = hints_for_state(
            state,
            context_warn=context_warn,
            suggestion=suggestion,
            allow_session=allow_session,
        )
        self.display = bool(left or right)

    def _apply_text(self, text: Text) -> None:
        if text == self.__dict__.get("_applied_text"):
            return
        self._applied_text = text
        with contextlib.suppress(RuntimeError):
            super().update(text, layout=False)

    def _refresh(self, width: int) -> None:
        try:
            theme = theme_for_app(self.app)
        except RuntimeError:
            theme = get_theme()
        left, right = hints_for_state(
            self._state,
            context_warn=self._context_warn,
            narrow=0 < width < 100,
            suggestion=self._suggestion,
            allow_session=self._allow_session,
            allow_label=self._allow_label,
            pending=self._pending,
        )
        self.display = bool(left or right)
        self._apply_text(
            self.build_text(
                self._state,
                width,
                context_warn=self._context_warn,
                suggestion=self._suggestion,
                allow_session=self._allow_session,
                allow_label=self._allow_label,
                pending=self._pending,
                theme=theme,
            )
        )

    def on_resize(self, _event: events.Resize) -> None:
        """Re-render at the new width immediately."""
        self._refresh(_event.size.width)

    def set_state(
        self,
        state: str,
        *,
        context_warn: bool = False,
        allow_session: bool | None = None,
    ) -> None:
        """Re-render hints for ``state``."""
        self._state = state
        self._context_warn = context_warn
        if allow_session is not None:
            self._allow_session = allow_session
        self._refresh(self.content_size.width or self.size.width)

    def set_pending(self, active: bool) -> None:
        """Show the queue hint while follow-ups are waiting."""
        normalized = bool(active)
        if self._pending == normalized:
            return
        self._pending = normalized
        self._refresh(self.content_size.width or self.size.width)

    def set_allow_session(self, active: bool, *, label: str = "Allow session") -> None:
        """Toggle and name the ``a`` hint for the current state."""
        if (self._allow_session, self._allow_label) == (bool(active), label):
            return
        self._allow_session, self._allow_label = bool(active), label
        self._refresh(self.content_size.width or self.size.width)

    def set_suggestion(self, active: bool) -> None:
        """Toggle the ``Tab Accept`` hint while keeping the active turn state."""
        normalized = bool(active)
        if self._suggestion == normalized:
            return
        self._suggestion = normalized
        self._refresh(self.content_size.width or self.size.width)

    def update(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, content: VisualType | str = "", *, layout: bool = True
    ) -> None:
        """Update from a state name or a regular renderable."""
        if isinstance(content, str) and content in _KNOWN_STATES:
            self.set_state(content, context_warn=self._context_warn)
        else:
            super().update(content, layout=layout)

    @staticmethod
    def build_text(
        state: str,
        width: int,
        *,
        context_warn: bool = False,
        suggestion: bool = False,
        allow_session: bool = True,
        allow_label: str = "Allow session",
        pending: bool = False,
        theme: SakeTheme | None = None,
    ) -> Text:
        """Build hint text, right-aligning the help hint and dropping overflow."""
        resolved = theme or get_theme()
        narrow = 0 < width < 100
        left, right = hints_for_state(
            state,
            context_warn=context_warn,
            narrow=narrow,
            suggestion=suggestion,
            allow_session=allow_session,
            allow_label=allow_label,
            pending=pending,
        )
        if width <= 0:
            out = _hint_text(left, resolved)
            if right is not None:
                if out.cell_len:
                    out.append("  ")
                out.append_text(_hint_text([right], resolved))
            return out
        while (
            left
            and _plain_len(left)
            + ((_plain_len([right]) + 2) if right is not None and left else 0)
            > width
        ):
            if len(left) == 1 and right is not None:
                right = None
                break
            left = left[:-1]
        out = _hint_text(left, resolved)
        if right is not None:
            right_text = _hint_text([right], resolved)
            if out.cell_len and out.cell_len + 2 + right_text.cell_len > width:
                return out
            gap = width - out.cell_len - right_text.cell_len if out.cell_len else 0
            if out.cell_len:
                out.append(" " * max(2, gap))
            out.append_text(right_text)
        return out


__all__ = ["KeyHint", "KeyHintBar", "hints_for_state"]

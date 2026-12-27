"""State-dependent keyboard hints shown below the input area."""

from __future__ import annotations

import contextlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from rich.text import Text
from textual import events
from textual.timer import Timer
from textual.visual import VisualType
from textual.widgets import Static

from sake.app.tui.statusbar import perm_badge_parts
from sake.app.tui.theme import SakeTheme, get_theme, theme_for_app
from sake.app.tui.voice_state import VoicePhase, VoiceState

SHORTCUTS_HELP = (
    "Enter Send/Steer · Ctrl+Q/Alt+Enter Queue · ↑ Recall queued/history · "
    "Ctrl+R Search history · Shift+Enter/Ctrl+J Newline · ! Shell command · "
    "Ctrl+T Focus blocks · ↑/↓ Select block · Enter Toggle block · "
    "Ctrl+O Reasoning/output · Ctrl+B Background · Esc Esc Interrupt · "
    "Alt+R Retry · Alt+F Fix · Shift+Tab Cycle mode · F2 Workspace · "
    "F6 Switch pane · ? / F1 Help · "
    "Ctrl+P Switch model · Shift+↑/↓ Effort · Ctrl+D Quit · / Commands"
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
        if suggestion:
            return [KeyHint("Tab", "Accept")], help_hint
        return [KeyHint("Shift+Tab", "Mode")], help_hint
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


_KNOWN_STATES = frozenset(
    {"idle", "thinking", "running", "awaiting", "done", "failed", "interrupted"}
)
_LEAD_STATES = frozenset({"awaiting", "failed", "interrupted"})
_NARROW_COLS = 60
NOTICE_SECONDS = 2.0
VOICE_RESULT_SECONDS = 5.0
_SHELL_HINTS = [KeyHint("Enter", "Run command"), KeyHint("Esc", "Back to prompt")]
_SHELL_RUNNING_HINTS = [KeyHint("Esc", "Stop command")]


class KeyHintBar(Static):
    """Left end of the footer: permission mode, then what the keys do now.

    A short notice, voice input, or shell mode takes the line over while it
    lasts, so prompts such as "Press Esc again" never cover the composer.
    """

    DEFAULT_CSS = """
    KeyHintBar {
        height: 1;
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
        self._permission_mode: str | None = None
        self._mode_badge: str | None = None
        self._shell_mode = False
        self._shell_running = False
        self._voice = VoiceState()
        self._menu: tuple[object, list[KeyHint]] | None = None
        self._notice = ""
        self._notice_timer: Timer | None = None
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
        if (special := self._special_text(theme)) is not None:
            if width > 0:
                special.truncate(width, overflow="ellipsis")
            self._apply_text(special)
            return
        self._apply_text(
            self.build_text(
                self._state,
                width,
                context_warn=self._context_warn,
                suggestion=self._suggestion,
                allow_session=self._allow_session,
                allow_label=self._allow_label,
                pending=self._pending,
                permission_mode=self._permission_mode,
                mode_badge=self._mode_badge,
                theme=theme,
            )
        )

    def _special_text(self, theme: SakeTheme) -> Text | None:
        if self._notice:
            return Text(self._notice, style=theme.get("yellow"))
        if self._voice.active:
            return self._voice.text(theme)
        if self._menu is not None:
            return _hint_text(self._menu[1], theme)
        if self._shell_running:
            return _hint_text(_SHELL_RUNNING_HINTS, theme)
        if self._shell_mode:
            out = Text()
            out.append("Shell", theme.style("yellow", bold=not theme.no_color))
            return out.append("  ").append_text(_hint_text(_SHELL_HINTS, theme))
        return None

    def _refresh_now(self) -> None:
        self._refresh(self.content_size.width or self.size.width)

    def show_notice(self, text: str, *, seconds: float = NOTICE_SECONDS) -> None:
        """Show ``text`` in place of the hints for ``seconds``."""
        if self._notice_timer is not None:
            self._notice_timer.stop()
        self._notice = text
        self._notice_timer = self.set_timer(seconds, self.clear_notice)
        self._refresh_now()

    def clear_notice(self) -> None:
        """Bring the hints back."""
        if self._notice_timer is not None:
            self._notice_timer.stop()
            self._notice_timer = None
        self._notice = ""
        self._refresh_now()

    def set_menu(self, owner: object, hints: Sequence[KeyHint]) -> None:
        """Show the keys of the menu ``owner`` has just opened."""
        self._menu = (owner, list(hints))
        self.clear_notice()

    def clear_menu(self, owner: object) -> None:
        """Drop ``owner``'s keys unless another menu has taken over."""
        if self._menu is not None and self._menu[0] is owner:
            self._menu = None
            self._refresh_now()

    def set_mode(self, permission_mode: str | None, badge: str | None) -> None:
        """Show the active permission mode and any extra mode badge."""
        if (self._permission_mode, self._mode_badge) == (permission_mode, badge):
            return
        self._permission_mode, self._mode_badge = permission_mode, badge
        self._refresh_now()

    def set_shell_mode(self, active: bool) -> None:
        """Explain the ``!`` prompt while it is active."""
        self._shell_mode = active
        self._refresh_now()

    def set_shell_running(self, active: bool) -> None:
        """Show how to stop a running ``!`` command."""
        self._shell_running = active
        self._refresh_now()

    def set_voice(
        self, phase: VoicePhase, *, level: float, elapsed: float, message: str
    ) -> None:
        """Show voice input progress; an idle ``message`` stays up for a moment."""
        started = phase != "idle" and not self._voice.active
        self._voice.update(phase, level=level, elapsed=elapsed, message=message)
        if phase == "idle" and message:
            self.show_notice(message, seconds=VOICE_RESULT_SECONDS)
        elif started:
            self.clear_notice()
        else:
            self._refresh_now()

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
        self._refresh_now()

    def set_pending(self, active: bool) -> None:
        """Show the queue hint while follow-ups are waiting."""
        normalized = bool(active)
        if self._pending == normalized:
            return
        self._pending = normalized
        self._refresh_now()

    def set_allow_session(self, active: bool, *, label: str = "Allow session") -> None:
        """Toggle and name the ``a`` hint for the current state."""
        if (self._allow_session, self._allow_label) == (bool(active), label):
            return
        self._allow_session, self._allow_label = bool(active), label
        self._refresh_now()

    def set_suggestion(self, active: bool) -> None:
        """Toggle the ``Tab Accept`` hint while keeping the active turn state."""
        normalized = bool(active)
        if self._suggestion == normalized:
            return
        self._suggestion = normalized
        self._refresh_now()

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
        permission_mode: str | None = None,
        mode_badge: str | None = None,
        theme: SakeTheme | None = None,
    ) -> Text:
        """Build the mode badge and hints, dropping hints that do not fit."""
        resolved = theme or get_theme()
        left, right = hints_for_state(
            state,
            context_warn=context_warn,
            narrow=0 < width < _NARROW_COLS,
            suggestion=suggestion,
            allow_session=allow_session,
            allow_label=allow_label,
            pending=pending,
        )
        lead: list[Text] = []
        if state in _LEAD_STATES:
            visual = resolved.state(state)
            lead.append(
                Text(f"{visual.glyph} {visual.label}", resolved.state_color(state))
            )
        if (mode := perm_badge_parts(permission_mode, resolved)) is not None:
            lead.append(Text(mode[0], style=mode[1]))
        if mode_badge:
            lead.append(Text(mode_badge, style=resolved.get("teal")))
        out = Text("  ").join(lead)
        for hint in [*left, *([right] if right is not None else [])]:
            text = _hint_text([hint], resolved)
            gap = 2 if out.cell_len else 0
            if width > 0 and out.cell_len + gap + text.cell_len > width:
                break
            out.append(" " * gap).append_text(text)
        return out


__all__ = ["KeyHint", "KeyHintBar", "hints_for_state"]

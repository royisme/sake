"""Small display widgets for the TUI: transcript messages, composer, footer."""

import asyncio
from collections.abc import Callable
from inspect import isawaitable
from pathlib import Path
from typing import Any

from textual import events
from textual.css.query import NoMatches
from textual.message import Message
from textual.widgets import TextArea

from sake.agent.harness.queues import BusyMode
from sake.app.tui.attachments import AttachmentBar
from sake.app.tui.clipboard import extract_pasted_file_paths
from sake.app.tui.composer_edit import (
    SHELL_PREFIXES,
    Location,
    delete_paste_token,
    has_open_overlay,
    insert_dictation,
    newline_from_backslash,
    paste_text,
    replace_dictation,
)
from sake.app.tui.file_complete import handle_file_mention_key
from sake.app.tui.input_history import InputHistory
from sake.app.tui.paste_store import PasteStore
from sake.app.tui.slash_complete import SlashAutocomplete
from sake.app.tui.transcript_widgets import (
    ActionSpinner,
    AssistantMessageView,
    InlineRadioSelect,
    MessageView,
)

# Textual 8.2.8 only renders `TextArea.suggestion` when `placeholder` is empty.
COMPOSER_PLACEHOLDER = ""
COMPOSER_PLACEHOLDER_NARROW = ""

PLACEHOLDERS_BY_STATE: dict[str, tuple[str, str]] = {
    state: ("", "")
    for state in ("idle", "done", "thinking", "running", "failed", "interrupted")
}


class Composer(TextArea):
    """Multi-line input editor in the dock zone."""

    _MAX_LINES = 10

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs.setdefault("placeholder", COMPOSER_PLACEHOLDER)
        cursor_blink = kwargs.pop("cursor_blink", False)
        super().__init__(*args, **kwargs)
        self.cursor_blink = cursor_blink
        self._turn_state = "idle"
        self._narrow = False
        self._pending_controller_tasks: set[asyncio.Task[Any]] = set()
        self._input_history = InputHistory()
        self.pastes = PasteStore()
        self.shell_mode = False

    @property
    def input_history_browsing(self) -> bool:
        """Whether the composer is currently recalling tape input history."""
        return self._input_history.browsing

    def reset_input_history(self) -> None:
        """Exit input history browsing and discard any cached snapshot."""
        self._input_history.reset()

    @property
    def draft_text(self) -> str:
        """The draft as the user would retype it: ``!`` prefix, pastes expanded."""
        text = self.pastes.expand(self.text)
        return f"! {text}" if self.shell_mode else text

    def recallable_prompts(self, runtime: Any) -> list[str]:
        """Return this session's prompts and cleared drafts, oldest first."""
        return self._input_history.prompts(runtime)

    def set_shell_mode(self, active: bool) -> None:
        """Switch between a prompt for the model and a command for the shell."""
        if active == self.shell_mode:
            return
        self.shell_mode = active
        self.suggestion = ""
        self.post_message(self.ShellModeToggled(active))

    def load_prompt(self, text: str) -> None:
        """Replace the draft with an earlier prompt, ready to edit."""
        self.reset_input_history()
        self._apply_history_text(text)

    def clear_draft(self) -> None:
        """Empty the composer, keeping the draft one Up press away."""
        if self.text.strip():
            self._input_history.remember_draft(
                getattr(self.app, "runtime", None), self.draft_text
            )
        self.clear_after_submit()

    def clear_after_submit(self) -> None:
        """Empty the composer and leave shell mode and history browsing."""
        self.reset_input_history()
        self.text = ""
        self.suggestion = ""
        self.set_shell_mode(False)

    def insert_dictation(self, text: str) -> tuple[Location, Location]:
        """Insert dictated text at the cursor; return the range it occupies."""
        return insert_dictation(self, text)

    def replace_dictation(
        self, start: Location, end: Location, expected: str, text: str
    ) -> bool:
        """Swap dictated text unless the user already edited that range."""
        return replace_dictation(self, start, end, expected, text)

    def _apply_history_text(self, text: str) -> None:
        is_shell = text.startswith(SHELL_PREFIXES)
        if is_shell:
            text = text[1:].lstrip()
            self._input_history.shown_as(text)
        self.set_shell_mode(is_shell)
        self.text = text
        self.suggestion = ""
        self.move_cursor(self.document.end)

    def _has_attachments(self) -> bool:
        try:
            bar = self.app.query_one("#attachment-bar", AttachmentBar)
        except NoMatches:
            return False
        return bar.has_attachments()

    def _has_pending_queue(self) -> bool:
        try:
            if getattr(self.app.query_one("#pending-queue-bar"), "items", ()):
                return True
        except NoMatches:
            pass
        runtime = getattr(self.app, "runtime", None)
        return any(
            getattr(runtime, a, None) for a in ("steering_queue", "follow_up_queue")
        )

    def _refresh_placeholder(self) -> None:
        wide, narrow = PLACEHOLDERS_BY_STATE.get(
            self._turn_state, PLACEHOLDERS_BY_STATE["idle"]
        )
        self.placeholder = narrow if self._narrow else wide

    def _schedule_controller_call(self, callback: Callable[[], Any]) -> None:
        result = callback()
        if isawaitable(result):
            task = asyncio.ensure_future(result)
            self._pending_controller_tasks.add(task)
            task.add_done_callback(self._pending_controller_tasks.discard)

    def apply_width_mode(self, *, narrow: bool) -> None:
        """Refresh the placeholder for the current turn state and width."""
        self._narrow = narrow
        self._refresh_placeholder()

    def apply_turn_state(self, state: str, *, narrow: bool | None = None) -> None:
        """Set the turn state and refresh the placeholder."""
        self._turn_state = state
        if narrow is not None:
            self._narrow = narrow
        self._refresh_placeholder()

    class Submitted(Message):
        """Posted when the user presses Enter on a non-empty composer."""

        def __init__(self, value: str, busy_mode: BusyMode = "steer") -> None:
            super().__init__()
            self.value = value
            self.busy_mode: BusyMode = busy_mode

    class RecallPendingRequested(Message):
        def __init__(
            self,
            revision: int | None,
            mode: BusyMode | None,
            runtime: Any,
        ) -> None:
            super().__init__()
            self.revision = revision
            self.mode: BusyMode | None = mode
            self.runtime = runtime

    class TextChanged(Message):
        """Posted on every edit; carries the full composer text."""

        def __init__(self, value: str) -> None:
            super().__init__()
            self.value = value

    class PasteClipboardRequested(Message):
        """Posted when the user asks to paste from the OS clipboard."""

        def __init__(self, *, image_only: bool = False) -> None:
            super().__init__()
            self.image_only = image_only

    class PasteFilePaths(Message):
        """Posted when pasted text resolves cleanly to local file paths."""

        def __init__(self, images: tuple[Path, ...], files: tuple[Path, ...]) -> None:
            super().__init__()
            self.images = images
            self.files = files

    class PopAttachmentRequested(Message):
        """Posted when Backspace/Ctrl+Backspace should remove the last attachment."""

    class SuggestionToggled(Message):
        """Posted when ghost-suggestion presence flips between empty and active."""

        def __init__(self, active: bool) -> None:
            super().__init__()
            self.active = active

    class ShellModeToggled(Message):
        """Posted when a leading ``!`` turns shell mode on, or it is left."""

        def __init__(self, active: bool) -> None:
            super().__init__()
            self.active = active

    def watch_suggestion(self, old: str, new: str) -> None:
        if bool(old) != bool(new):
            self.post_message(self.SuggestionToggled(bool(new)))

    def update_suggestion(self) -> None:
        if not self.text:
            self.suggestion = ""

    def on_mount(self) -> None:
        self._max_lines = self._MAX_LINES
        self.styles.height = 1
        self._pending_escape: Any = None
        self._pending_ctrl_d: Any = None

    def apply_viewport_height(self, height: int) -> None:
        """Cap auto-grow lines on short viewports so the composer stays on-screen."""
        if height <= 0:
            return
        self._max_lines = max(1, min(self._MAX_LINES, height - 8))
        self._fit_height()

    def _trigger_shortcuts(self) -> bool:
        try:
            app = self.app
        except RuntimeError:
            return False
        action = getattr(app, "action_show_shortcuts", None)
        if not callable(action):
            controller = getattr(app, "controller", None)
            action = getattr(controller, "action_show_shortcuts", None)
        if not callable(action):
            return False
        self._schedule_controller_call(action)
        return True

    def _handle_autocomplete_key(
        self, ac: SlashAutocomplete, event: events.Key
    ) -> bool:
        actions = {
            "up": ac.action_cursor_up,
            "shift+tab": ac.action_cursor_up,
            "down": ac.action_cursor_down,
            "escape": ac.action_cancel,
        }
        if event.key == "enter" and ac.selected_command is not None:
            action = ac.action_select_current
        else:
            action = actions.get(event.key)
        if action is None:
            return False
        event.prevent_default()
        event.stop()
        action()
        return True

    async def _on_key(self, event: events.Key) -> None:
        try:
            ac = self.app.query_one(SlashAutocomplete)
        except NoMatches:
            ac = None
        if (
            event.character == "?"
            and not self.text
            and not self._has_attachments()
            and not self.input_history_browsing
            and (ac is None or not ac.display)
            and not has_open_overlay(self)
            and self._trigger_shortcuts()
        ):
            event.prevent_default()
            event.stop()
            return
        if (ac is None or not ac.display) and handle_file_mention_key(self, event):
            return
        if event.key == "tab":
            event.prevent_default()
            event.stop()
            if ac is not None and ac.display:
                if ac.selected_command is not None:
                    ac.action_complete_current()
                return
            if self.suggestion:
                self.insert(self.suggestion)
            return
        if ac is not None and ac.display and self._handle_autocomplete_key(ac, event):
            return
        if (
            event.key == "up"
            and self.selection.is_empty
            and not self.text
            and not self._has_attachments()
            and not self.input_history_browsing
            and self._has_pending_queue()
        ):
            event.prevent_default()
            event.stop()
            rev, mode, rt = None, None, getattr(self.app, "runtime", None)
            try:
                bar = self.app.query_one("#pending-queue-bar")
                rev = getattr(bar, "revision", None)
                mode = getattr(bar, "bottom_mode", None)
                rt = getattr(bar, "runtime_ref", rt)
            except NoMatches:
                pass
            self.post_message(self.RecallPendingRequested(rev, mode, rt))
            return
        if event.key in ("up", "down") and self.selection.is_empty:
            loc, runtime = self.cursor_location, getattr(self.app, "runtime", None)
            if event.key == "up" and self.navigator.is_first_wrapped_line(loc):
                if (item := self._input_history.older(runtime, self.text)) is not None:
                    self._apply_history_text(item)
                event.prevent_default()
                event.stop()
                return
            if (
                event.key == "down"
                and self.navigator.is_last_wrapped_line(loc)
                and (item := self._input_history.newer(runtime, self.text)) is not None
            ):
                self._apply_history_text(item)
                event.prevent_default()
                event.stop()
                return
        if (
            event.key == "enter"
            and self._turn_state == "interrupted"
            and not self.text
            and not self._has_attachments()
            and (ac is None or not ac.display)
        ):
            controller = getattr(self.app, "controller", None)
            action = getattr(controller, "action_continue_interrupted", None)
            if callable(action):
                event.prevent_default()
                event.stop()
                self._schedule_controller_call(action)
                return
        if self.shell_mode and not self.text and event.key in ("escape", "backspace"):
            event.prevent_default()
            event.stop()
            self.set_shell_mode(False)
            return
        # ESC interrupts from the focused composer only, so modal ESC still works.
        if event.key == "escape":
            event.prevent_default()
            event.stop()
            cancel_voice = getattr(self.app, "cancel_voice", None)
            if callable(cancel_voice) and cancel_voice():
                return
            controller = getattr(self.app, "controller", None)
            if controller is not None:
                # Retain task reference so it is not GC'd mid-run (RUF006).
                self._pending_escape = asyncio.create_task(controller.action_escape())
            return
        if event.key == "alt+enter":
            event.prevent_default()
            event.stop()
            if ac is None or not ac.display:
                self.post_message(self.Submitted(self.text, busy_mode="follow_up"))
            return
        if event.key == "enter":
            event.prevent_default()
            event.stop()
            if newline_from_backslash(self):
                return
            self.post_message(self.Submitted(self.text, busy_mode="steer"))
            return
        if event.key == "ctrl+d":
            event.prevent_default()
            event.stop()
            controller = getattr(self.app, "controller", None)
            if controller is not None:
                self._pending_ctrl_d = asyncio.create_task(controller.action_ctrl_d())
            return
        simple_keys: dict[str, Callable[[], Any]] = {
            "ctrl+j": lambda: self.insert("\n"),
            "shift+enter": lambda: self.insert("\n"),
            "ctrl+r": lambda: self._schedule_controller_call(self._search_history),
            "ctrl+v": lambda: self.post_message(
                self.PasteClipboardRequested(image_only=False)
            ),
            "ctrl+backspace": lambda: self.post_message(self.PopAttachmentRequested()),
        }
        if (handler := simple_keys.get(event.key)) is not None:
            event.prevent_default()
            event.stop()
            handler()
            return
        if event.key == "backspace" and not self.text and self._has_attachments():
            event.prevent_default()
            event.stop()
            self.post_message(self.PopAttachmentRequested())
            return
        if event.key == "backspace" and delete_paste_token(self):
            event.prevent_default()
            event.stop()
            return
        await super()._on_key(event)

    async def _search_history(self) -> None:
        from sake.app.tui.history_search import search_history

        controller = getattr(self.app, "controller", None)
        if controller is not None:
            await search_history(controller)

    async def _on_paste(self, event: events.Paste) -> None:
        if not event.text:
            event.prevent_default()
            event.stop()
            self.post_message(self.PasteClipboardRequested(image_only=True))
            return
        images, files = extract_pasted_file_paths(event.text)
        if images or files:
            event.prevent_default()
            event.stop()
            self.post_message(self.PasteFilePaths(tuple(images), tuple(files)))
            return
        if paste_text(self, event.text):
            event.prevent_default()
            event.stop()
            return
        # Textual dispatches _on_paste along the MRO; returning without
        # prevent_default() lets TextArea._on_paste insert plain text once.

    def on_mouse_up(self, _event: events.MouseUp) -> None:
        # Captured only when the drag began here, not when it merely ended here.
        copy = getattr(self.app, "copy_dragged", None)
        if self.app.mouse_captured is self and copy is not None:
            copy(self)

    def on_text_area_changed(self, _event: TextArea.Changed) -> None:
        if not self.shell_mode and self.text.startswith(SHELL_PREFIXES):
            row, column = self.cursor_location
            self.text = self.text[1:].lstrip(" ")
            self.move_cursor((row, max(0, column - 1) if row == 0 else column))
            self.set_shell_mode(True)
            return
        self._input_history.note_text(self.text)
        self._fit_height()
        self.post_message(self.TextChanged(self.text))

    def on_resize(self, _event: events.Resize) -> None:
        self.call_after_refresh(self._fit_height)

    def _fit_height(self) -> None:
        self.styles.height = min(self.wrapped_document.height, self._max_lines)


__all__ = [
    "COMPOSER_PLACEHOLDER",
    "COMPOSER_PLACEHOLDER_NARROW",
    "PLACEHOLDERS_BY_STATE",
    "ActionSpinner",
    "AssistantMessageView",
    "Composer",
    "InlineRadioSelect",
    "MessageView",
]

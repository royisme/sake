"""Small display widgets for the TUI: transcript messages, composer, footer."""

import asyncio
from collections.abc import Callable
from inspect import isawaitable
from pathlib import Path
from typing import Any, ClassVar

from textual import events
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Vertical
from textual.css.query import NoMatches
from textual.message import Message
from textual.widgets import Label, Markdown, OptionList, Static, TextArea
from textual.widgets.option_list import Option

from sake.app.tui.attachments import AttachmentBar
from sake.app.tui.clipboard import extract_pasted_image_paths
from sake.app.tui.input_history import InputHistory
from sake.app.tui.motion import WaitLine
from sake.app.tui.slash_complete import SlashAutocomplete

# Textual 8.2.8 only renders `TextArea.suggestion` when `placeholder` is empty.
COMPOSER_PLACEHOLDER = ""
COMPOSER_PLACEHOLDER_NARROW = ""

PLACEHOLDERS_BY_STATE: dict[str, tuple[str, str]] = {
    state: ("", "")
    for state in ("idle", "done", "thinking", "running", "failed", "interrupted")
}


class Composer(TextArea):
    """Multi-line input editor (dock zone).

    Enter submits the turn; Ctrl+J inserts a newline. The box grows with its
    content up to ``_MAX_LINES`` then scrolls internally.

    Posts :class:`TextChanged` on every edit so the app can drive the
    slash-autocomplete dropdown.
    """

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

    @property
    def input_history_browsing(self) -> bool:
        """Whether the composer is currently recalling tape input history."""
        return self._input_history.browsing

    def reset_input_history(self) -> None:
        """Exit input history browsing and discard any cached snapshot."""
        self._input_history.reset()

    def _apply_history_text(self, text: str) -> None:
        self.text = text
        self.suggestion = ""
        self.move_cursor(self.document.end)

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

        def __init__(self, value: str) -> None:
            super().__init__()
            self.value = value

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

    class PasteImagePaths(Message):
        """Posted when pasted text resolves cleanly to local image file paths."""

        def __init__(self, paths: tuple[Path, ...]) -> None:
            super().__init__()
            self.paths = paths

    class PopAttachmentRequested(Message):
        """Posted when Backspace/Ctrl+Backspace should remove the last attachment."""

    class SuggestionToggled(Message):
        """Posted when ghost-suggestion presence flips between empty and active."""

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
        self.styles.height = min(self.text.count("\n") + 1, self._max_lines)

    async def _on_key(self, event: events.Key) -> None:
        # Keep focus in Composer while delegating keys to the visible dropdown.
        try:
            ac = self.app.query_one(SlashAutocomplete)
        except NoMatches:
            ac = None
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
        if ac is not None and ac.display:
            if event.key == "enter":
                if ac.selected_command is not None:
                    event.prevent_default()
                    event.stop()
                    ac.action_select_current()
                    return
                # No highlighted command (empty-state dropdown) — fall through
                # to the normal Enter-submit path below so the user can still
                # submit the typed text (e.g. an unknown /command).
            elif event.key == "up":
                event.prevent_default()
                event.stop()
                ac.action_cursor_up()
                return
            elif event.key == "down":
                event.prevent_default()
                event.stop()
                ac.action_cursor_down()
                return
            elif event.key == "escape":
                event.prevent_default()
                event.stop()
                ac.action_cancel()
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
            and (ac is None or not ac.display)
        ):
            controller = getattr(self.app, "controller", None)
            action = getattr(controller, "action_continue_interrupted", None)
            if callable(action):
                event.prevent_default()
                event.stop()
                self._schedule_controller_call(action)
                return
        # ESC: close the slash dropdown if open (handled above); otherwise
        # interrupt a running turn (two-press, MiMo-style). Routed through the
        # controller's action_escape — idle ESC is a no-op there. Done here in
        # the Composer (the focused widget) rather than as an app-level
        # priority binding so modal/dialog ESC (sessions picker, login) keeps
        # working: those dialogs aren't focused, so this never fires while a
        # dialog is up.
        if event.key == "escape":
            event.prevent_default()
            event.stop()
            controller = getattr(self.app, "controller", None)
            if controller is not None:
                # Retain task reference so it is not GC'd mid-run (RUF006).
                self._pending_escape = asyncio.create_task(controller.action_escape())
            return
        if event.key == "enter":
            event.prevent_default()
            event.stop()
            self.post_message(self.Submitted(self.text))
            return
        if event.key == "ctrl+d":
            event.prevent_default()
            event.stop()
            controller = getattr(self.app, "controller", None)
            if controller is not None:
                self._pending_ctrl_d = asyncio.create_task(controller.action_ctrl_d())
            return
        if event.key == "ctrl+j":
            event.prevent_default()
            event.stop()
            self.insert("\n")
            return
        if event.key == "ctrl+v":
            event.prevent_default()
            event.stop()
            self.post_message(self.PasteClipboardRequested(image_only=False))
            return
        if event.key == "ctrl+backspace":
            event.prevent_default()
            event.stop()
            self.post_message(self.PopAttachmentRequested())
            return
        if event.key == "backspace" and not self.text:
            try:
                bar = self.app.query_one("#attachment-bar", AttachmentBar)
            except NoMatches:
                bar = None
            if bar is not None and bar.has_attachments():
                event.prevent_default()
                event.stop()
                self.post_message(self.PopAttachmentRequested())
                return
        await super()._on_key(event)

    async def _on_paste(self, event: events.Paste) -> None:
        if not event.text:
            event.prevent_default()
            event.stop()
            self.post_message(self.PasteClipboardRequested(image_only=True))
            return
        paths = extract_pasted_image_paths(event.text)
        if paths:
            event.prevent_default()
            event.stop()
            self.post_message(self.PasteImagePaths(tuple(paths)))
            return
        # Textual dispatches _on_paste along the MRO; returning without
        # prevent_default() lets TextArea._on_paste insert plain text once.

    def on_text_area_changed(self, _event: TextArea.Changed) -> None:
        self._input_history.note_text(self.text)
        self.styles.height = min(self.text.count("\n") + 1, self._max_lines)
        self.post_message(self.TextChanged(self.text))


class MessageView(Static):
    """One transcript message."""

    # ponytail: 8.x `ALLOW_SELECT` opt-in; without this Static does not respond
    # to drag-select and the terminal cannot copy. Mirrors pi-tui's "free
    # selection" — Textual owns the selection range, we just turn the bit on.
    ALLOW_SELECT = True

    # ponytail: Static's default BINDINGS is empty, so ctrl+a / ctrl+shift+c
    # never reach the widget. Add select-all (works with the app's existing
    # ctrl+shift+c copy binding) so the user can grab an entire message
    # without drag-select.
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("ctrl+a", "select_all", "Select all", show=False),
    ]

    def __init__(self, content: str = "", **kwargs: Any) -> None:
        super().__init__(content, **kwargs)
        self.text = content

    def set_text(self, content: str) -> None:
        """Update the rendered content and test-visible text."""
        self.text = content
        self.update(content)

    def action_select_all(self) -> None:
        # ponytail: `text_select_all` is the 8.x entry point that
        # populates `Widget.text_selection`; `get_selected_text` on the
        # screen then returns this widget's content.
        self.text_select_all()


class AssistantMessageView(Markdown):
    """Assistant message rendered as Markdown (streaming-friendly).

    Subclasses Textual's ``Markdown`` widget so the agent's streamed output is
    rendered incrementally via ``Markdown.get_stream()`` / ``MarkdownStream``
    (low-jitter, auto-batching, syntax-highlighted code blocks). Unlike
    ``Static`` it parses **markdown** (markdown-it), not Rich console markup,
    so literal ``[`` in content is safe — no markup-injection.

    Constructed with no initial markdown (lazy parse). A ``.text`` property
    mirrors ``Markdown.source`` so existing test helpers that read
    ``view.text`` keep working transparently.
    """

    # ponytail: same rationale as MessageView — opt the markdown render tree
    # into Textual's selection API so Ctrl+Shift+C / drag-select works.
    ALLOW_SELECT = True

    # ponytail: same ctrl+a binding as MessageView. See note there.
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("ctrl+a", "select_all", "Select all", show=False),
    ]

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

    @property
    def text(self) -> str:
        """Accumulated markdown source (compat with ``MessageView.text``)."""
        return self.source

    def action_select_all(self) -> None:
        self.text_select_all()


class ActionSpinner(WaitLine):
    """Transcript waiting widget shown while the agent works.

    Compatibility wrapper over :class:`WaitLine` (kind ``model_wait``):
    ``stop()`` settles a factual completion line and ``interrupt()`` settles
    ``✗ Interrupted (Ns)``.
    """

    def __init__(self, label: str | None = None, **kwargs: Any) -> None:
        super().__init__(label=label, kind="model_wait", **kwargs)


class InlineRadioSelect(Vertical):
    """In-transcript radio prompt: question label + focusable OptionList.

    Usage::

        widget = InlineRadioSelect("Trust this directory?", ["Yes", "No"])
        await parent.mount(widget)
        answer = await widget.ask()   # suspends until user selects

    The widget focuses its inner OptionList on mount and removes itself once
    a selection is made. The asyncio.Future is set with the *string* value of
    the chosen option.
    """

    DEFAULT_CSS = """
    InlineRadioSelect {
        height: auto;
    }
    InlineRadioSelect OptionList {
        height: auto;
    }
    """

    def __init__(
        self,
        question: str,
        options: list[str],
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._question = question
        self._options = options
        # Created lazily on mount (inside the running loop) — not in __init__,
        # so constructing the widget outside a loop (REPL/inspection) is safe
        # and we never hit the deprecated asyncio.get_event_loop().
        self.result: asyncio.Future[str] | None = None

    def compose(self) -> ComposeResult:
        yield Label(self._question)
        yield OptionList(
            *[Option(opt, id=f"opt_{i}") for i, opt in enumerate(self._options)],
        )

    def on_mount(self) -> None:
        # Create the future here: Textual mounts inside a running event loop,
        # so get_running_loop() is valid. Done here (not __init__) to keep
        # __init__ loop-free and avoid the deprecated get_event_loop().
        if self.result is None:
            self.result = asyncio.get_running_loop().create_future()
        self.query_one(OptionList).focus()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        """Resolve the future with the selected option's prompt text."""
        if self.result is not None and not self.result.done():
            self.result.set_result(str(event.option.prompt))
        self.remove()

    async def ask(self) -> str:
        """Await until the user makes a selection. Returns the chosen option text."""
        assert self.result is not None, "ask() called before mount"
        return await self.result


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

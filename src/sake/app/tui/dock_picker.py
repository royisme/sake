"""Dock-anchored choice picker — a floating dropdown above the input bar.

Appears as a small OptionList above #input-bar (same visual zone as
SlashAutocomplete) when ask() is called. Hidden by default via
styles.display = "none". Does NOT push a screen — no dimming, no takeover.
"""

from __future__ import annotations

import asyncio
from contextlib import suppress
from typing import Any

from textual.app import ComposeResult
from textual.containers import Vertical
from textual.widgets import Input, OptionList, Static
from textual.widgets.option_list import Option

from sake.agent.harness.ask import Choice, Question
from sake.app.commands.picker import PickerOption, PickerRequest
from sake.app.tui.level_slider import LevelSlider
from sake.app.tui.menu_list import MenuList

PickerInput = Question | PickerRequest

CUSTOM = "__custom__"
SESSION_NEW = "__session_new__"
SESSION_REFRESH = "__session_refresh__"
SESSION_CANCEL = "__session_cancel__:"

_CUSTOM_LABEL = "+ Custom model…"
_CUSTOM_PLACEHOLDER = "Type model id and press Enter"


class _PickerFilterInput(Input):
    """Filter input that forwards session shortcuts before Input consumes Ctrl+D."""

    async def _on_key(self, event: Any) -> None:
        parent = self.parent
        if (
            isinstance(parent, DockPicker)
            and parent._session_controls
            and event.key in ("ctrl+n", "ctrl+r", "ctrl+d")
        ):
            event.prevent_default()
            event.stop()
            parent._handle_session_shortcut(event.key)
            return
        await super()._on_key(event)


class DockPicker(Vertical):
    """Floating option picker mounted in #dock, shown/hidden on demand.

    Call ``ask(question)`` to show it and await the user's selection.
    Enter resolves with the highlighted choice value; Esc resolves with the
    cancel sentinel (deny value, or options[0].value if no deny option).

    Call ``ask_nullable(question)`` to get ``None`` on Esc instead of the
    cancel sentinel — used by the sessions flow where cancellation means
    "do nothing".

    Set ``question.allow_custom = True`` to append a ``+ Custom model…``
    sentinel entry.  Selecting it switches to a free-text Input; Enter
    confirms (trims, rejects empty), Esc cancels and returns the cancel
    sentinel.  The ``CUSTOM`` constant never leaks to callers via ``ask()``.
    """

    DEFAULT_CSS = """
    DockPicker {
        display: none;
        height: auto;
        max-height: 14;
        min-height: 1;
        padding: 0 2 0 0;
        background: transparent;
        border: none;
    }
    DockPicker Static#picker-prompt {
        padding-left: 2;
        color: $text-muted;
        height: auto;
        display: none;
    }
    DockPicker Static#picker-prompt.visible {
        display: block;
    }
    DockPicker Input#picker-filter-input {
        display: none;
        height: 1;
        margin-top: 0;
        border: none;
        padding: 0 0 0 2;
        background: transparent;
        color: $text;
    }
    DockPicker Input#picker-filter-input.visible {
        display: block;
    }
    DockPicker OptionList#picker-options {
        height: auto;
        max-height: 12;
        background: transparent;
        border: none;
        padding: 0;
    }
    DockPicker Input#picker-custom-input {
        display: none;
        height: 1;
        margin-top: 0;
        border: none;
        padding: 0 0 0 2;
        background: transparent;
        color: $text;
    }
    DockPicker Input#picker-custom-input.visible {
        display: block;
    }
    DockPicker Static#picker-footer {
        display: none;
        height: auto;
        color: $text-muted;
        padding-left: 2;
    }
    DockPicker Static#picker-footer.visible {
        display: block;
    }
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._future: asyncio.Future[str] | None = None
        self._choices: list[Choice | PickerOption] = []
        self._cancel_value: str = ""
        self._in_custom_mode: bool = False
        self._cancelled: bool = False
        self._allow_custom: bool = False
        self._custom_label: str = _CUSTOM_LABEL
        self._searchable: bool = False
        self._session_controls: bool = False
        self._slider: bool = False

    @property
    def is_open(self) -> bool:
        return self._future is not None and not self._future.done()

    def compose(self) -> ComposeResult:
        yield Static("", id="picker-prompt")
        yield _PickerFilterInput(id="picker-filter-input", placeholder="Filter…")
        yield LevelSlider(id="picker-slider")
        yield MenuList(id="picker-options", markup=False)
        yield Input(
            placeholder=_CUSTOM_PLACEHOLDER,
            id="picker-custom-input",
        )
        yield Static("", id="picker-footer")

    @property
    def _option_list(self) -> OptionList:
        return self.query_one("#picker-options", OptionList)

    @property
    def _level_slider(self) -> LevelSlider:
        return self.query_one("#picker-slider", LevelSlider)

    @property
    def _custom_input(self) -> Input:
        return self.query_one("#picker-custom-input", Input)

    @property
    def _filter_input(self) -> Input:
        return self.query_one("#picker-filter-input", Input)

    @property
    def _prompt_label(self) -> Static:
        return self.query_one("#picker-prompt", Static)

    @property
    def _footer_label(self) -> Static:
        return self.query_one("#picker-footer", Static)

    async def ask(
        self,
        question: PickerInput,
    ) -> str:
        """Show picker for ``Question`` or ``PickerRequest``; return chosen value."""
        self._choices = list(question.options)
        if isinstance(question, PickerRequest):
            self._session_controls = question.session_controls
            self._custom_label = question.custom_label
            custom_placeholder = question.custom_placeholder
            footer_hint = question.footer_hint
        else:
            self._session_controls = question.prompt == "Select a session"
            self._custom_label = _CUSTOM_LABEL
            custom_placeholder = _CUSTOM_PLACEHOLDER
            footer_hint = None
        self._in_custom_mode = False
        self._cancelled = False

        deny = next((c.value for c in self._choices if c.value == "deny"), None)
        if deny is not None:
            self._cancel_value = deny
        elif self._choices:
            self._cancel_value = self._choices[0].value
        else:
            self._cancel_value = ""

        prompt_label = self._prompt_label
        if question.prompt:
            prompt_label.update(question.prompt)
            prompt_label.add_class("visible")
        else:
            prompt_label.remove_class("visible")

        footer_label = self._footer_label
        if footer_hint:
            footer_label.update(footer_hint)
            footer_label.add_class("visible")
        else:
            footer_label.remove_class("visible")

        self._allow_custom = question.allow_custom
        self._rebuild_options("")
        ol = self._option_list
        if ol.option_count > 0:
            ol.highlighted = 0
        self._slider = isinstance(question, PickerRequest) and question.slider
        ol.display = not self._slider
        slider = self._level_slider
        slider.display = self._slider
        if isinstance(question, PickerRequest) and question.slider:
            slider.set_options(question.options, question.initial)

        ci = self._custom_input
        ci.value = ""
        ci.placeholder = custom_placeholder
        ci.remove_class("visible")

        # Reset / show filter input (only for searchable questions)
        self._searchable = question.searchable
        fi = self._filter_input
        fi.value = ""
        if question.searchable:
            fi.add_class("visible")
        else:
            fi.remove_class("visible")

        # Create future (must be inside running loop)
        self._future = asyncio.get_running_loop().create_future()
        self.styles.display = "block"
        self._focus_active_input()
        self.call_after_refresh(self._focus_active_input)

        try:
            return await self._future
        finally:
            self._future = None
            self.styles.display = "none"
            self._in_custom_mode = False
            # Restore focus to composer
            with suppress(Exception):
                from sake.app.tui.views.dock import DockView

                self.app.query_one(DockView).focus_input()

    async def ask_nullable(self, question: PickerInput) -> str | None:
        """Like ask() but returns None on Esc instead of the cancel sentinel.

        Used by the sessions flow: Esc means "do nothing" rather than picking
        the first/deny option.
        """
        result = await self.ask(question)
        return None if self._cancelled else result

    def _focus_active_input(self) -> None:
        if not self.is_open:
            return
        if self._in_custom_mode:
            self._custom_input.focus()
        elif self._slider:
            self._level_slider.focus()
        elif self._searchable:
            self._filter_input.focus()
        else:
            self._option_list.focus()

    def _resolve(self, value: str) -> None:
        if self._future is not None and not self._future.done():
            self._future.set_result(value)

    def _rebuild_options(self, filter_text: str) -> None:
        """Rebuild the OptionList from ``_choices`` filtered by ``filter_text``.

        Substring match on the label (case-insensitive). The ``+ Custom
        model…`` sentinel is re-appended whenever ``allow_custom`` is set so it
        survives a filter being cleared. Filtering never throws away the
        underlying choices — clearing the filter restores the full list.
        """
        ol = self._option_list
        ol.clear_options()
        needle = filter_text.strip().lower()
        matched = [c for c in self._choices if not needle or needle in c.label.lower()]
        options: list[Option] = [Option(c.label, id=c.value) for c in matched]
        if self._allow_custom:
            options.append(Option(self._custom_label, id=CUSTOM))
        if options:
            ol.add_options(options)
            ol.highlighted = 0

    def _enter_custom_mode(self) -> None:
        """Hide the option list and show the free-text input."""
        self._in_custom_mode = True
        self._option_list.display = False
        ci = self._custom_input
        ci.add_class("visible")
        ci.value = ""
        ci.focus()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        """Enter or click: resolve with the option's id (== choice value)."""
        event.stop()
        self._select_option(str(event.option.id))

    def on_level_slider_chosen(self, event: LevelSlider.Chosen) -> None:
        """Resolve with the level the slider settled on."""
        event.stop()
        self._resolve(event.value)

    def on_input_changed(self, event: Input.Changed) -> None:
        """Filter the option list as the user types in the filter input."""
        if event.input.id != "picker-filter-input":
            return
        event.stop()
        self._rebuild_options(event.value)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        """Enter handling depends on which input is active.

        Filter input → confirm the highlighted option (no-op if none matched).
        Custom input → trim, reject empty, resolve with the typed model id.
        """
        if event.input.id == "picker-filter-input":
            event.stop()
            ol = self._option_list
            if ol.highlighted is None:
                return
            try:
                option = ol.get_option_at_index(ol.highlighted)
            except IndexError:
                return
            if option.id is None:
                return
            self._select_option(option.id)
            return
        if not self._in_custom_mode:
            return
        text = event.value.strip()
        if not text:
            # Empty — stay, do not resolve
            return
        event.stop()
        self._resolve(text)

    def _select_option(self, option_id: str) -> None:
        """Resolve a selection by option id (shared by click + filter Enter)."""
        if option_id == CUSTOM:
            self._enter_custom_mode()
            return
        self._resolve(option_id)

    def _handle_session_shortcut(self, key: str) -> None:
        if key == "ctrl+n":
            self._resolve(SESSION_NEW)
            return
        if key == "ctrl+r":
            self._resolve(SESSION_REFRESH)
            return
        ol = self._option_list
        if ol.option_count == 0 or ol.highlighted is None:
            return
        try:
            option = ol.get_option_at_index(ol.highlighted)
        except IndexError:
            return
        if option.id not in (None, SESSION_NEW, CUSTOM):
            self._resolve(f"{SESSION_CANCEL}{option.id}")

    def on_key(self, event: Any) -> None:  # textual.events.Key
        if (
            self._searchable
            and not self._in_custom_mode
            and self.app.focused is self._filter_input
            and event.key in ("up", "down")
        ):
            event.prevent_default()
            event.stop()
            if event.key == "up":
                self._option_list.action_cursor_up()
            else:
                self._option_list.action_cursor_down()
            return
        if self._session_controls and event.key in ("ctrl+n", "ctrl+d", "ctrl+r"):
            event.prevent_default()
            event.stop()
            self._handle_session_shortcut(event.key)
            return
        if event.key == "escape":
            event.prevent_default()
            event.stop()
            self._cancelled = True
            self._resolve(self._cancel_value)


__all__ = [
    "CUSTOM",
    "SESSION_CANCEL",
    "SESSION_NEW",
    "SESSION_REFRESH",
    "DockPicker",
]

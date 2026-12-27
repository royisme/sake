"""Dock region widgets and composer/slash interactions for the TUI."""

from __future__ import annotations

import asyncio
import contextlib
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.css.query import NoMatches
from textual.widgets import Static, TextArea

from sake.agent.harness.queues import BusyMode
from sake.app.extensions.models import Skill
from sake.app.tui import chrome
from sake.app.tui.approval_panel import ApprovalPanel
from sake.app.tui.attachments import AttachmentBar, AttachmentChip
from sake.app.tui.clipboard import (
    extract_pasted_file_paths,
    read_clipboard_image,
    read_clipboard_text,
)
from sake.app.tui.context_warn import ContextWarnBanner
from sake.app.tui.dock_picker import DockPicker
from sake.app.tui.file_complete import (
    FileMentionAutocomplete,
    apply_file_mention_selection,
    format_at_token,
    hide_file_complete,
    sync_file_mention_dropdown,
)
from sake.app.tui.key_hints import KeyHintBar
from sake.app.tui.pending_queue_bar import PendingQueueBar
from sake.app.tui.slash_complete import SlashAutocomplete
from sake.app.tui.statusbar import StatusBar
from sake.app.tui.widgets import Composer
from sake.provider.media import (
    ImageAttachmentError,
    attach_image_file,
    store_image_bytes,
)
from sake.provider.model_registry import vision_support
from sake.provider.types import ImageAttachment

if TYPE_CHECKING:
    from sake.app.tui.app import SakeApp
    from sake.app.tui.session_controller import SessionController


class DockView(Vertical):
    """Fixed bottom region containing composer, completion, picker, and footer."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._turn_state: str = "idle"

    def on_mount(self) -> None:
        with contextlib.suppress(Exception):
            self.turn_status.display = False

    def compose(self) -> ComposeResult:
        yield SlashAutocomplete(
            skills_provider=self._skills,
            custom_commands_provider=self._custom_commands,
            id="slash-complete",
        )
        yield FileMentionAutocomplete(id="file-complete")
        yield DockPicker(id="dock-picker")
        yield Vertical(id="turn-status")
        yield ContextWarnBanner(id="context-warn")
        yield AttachmentBar(id="attachment-bar")
        yield PendingQueueBar(id="pending-queue-bar")
        yield ApprovalPanel(id="approval-panel")
        with Horizontal(id="input-bar"):
            yield Static("›", id="prompt-caret")  # noqa: RUF001
            yield Composer(show_line_numbers=False, id="prompt-input")
        yield KeyHintBar(id="key-hints")
        yield Static("", id="goal-bar")
        yield StatusBar(id="status-line")

    @property
    def _controller(self) -> SessionController | None:
        return cast("SakeApp", self.app).controller

    def _skills(self) -> list[Skill]:
        runtime = getattr(self.app, "runtime", None)
        return list(getattr(runtime, "skills", None) or [])

    def _custom_commands(self) -> dict[str, object]:
        runtime = getattr(self.app, "runtime", None)
        commands = getattr(runtime, "commands", None)
        return dict(commands) if commands else {}

    @property
    def composer(self) -> Composer:
        return self.query_one("#prompt-input", Composer)

    @property
    def slash_complete(self) -> SlashAutocomplete:
        return self.query_one("#slash-complete", SlashAutocomplete)

    @property
    def file_complete(self) -> FileMentionAutocomplete:
        return self.query_one("#file-complete", FileMentionAutocomplete)

    @property
    def dock_picker(self) -> DockPicker:
        return self.query_one("#dock-picker", DockPicker)

    @property
    def attachment_bar(self) -> AttachmentBar:
        return self.query_one("#attachment-bar", AttachmentBar)

    @property
    def turn_status(self) -> Vertical:
        return self.query_one("#turn-status", Vertical)

    @property
    def approval_panel(self) -> ApprovalPanel:
        return self.query_one("#approval-panel", ApprovalPanel)

    @property
    def key_hints(self) -> KeyHintBar:
        return self.query_one("#key-hints", KeyHintBar)

    @property
    def context_warn(self) -> ContextWarnBanner:
        return self.query_one("#context-warn", ContextWarnBanner)

    @property
    def pending_queue(self) -> PendingQueueBar:
        return self.query_one("#pending-queue-bar", PendingQueueBar)

    def enqueue_pending(
        self,
        raw_text: str,
        *,
        display_text: str | None = None,
        mode: str = "follow_up",
    ) -> None:
        """Show one queued user message in the pending strip."""
        self.pending_queue.enqueue(raw_text, display_text=display_text, mode=mode)
        self.key_hints.set_pending(bool(self.pending_queue.items))

    def consume_pending(
        self, raw_text: str, *, display_text: str | None = None
    ) -> bool:
        """Remove one injected user message from the pending strip by text."""
        removed = self.pending_queue.consume_matching(
            raw_text, display_text=display_text
        )
        self.key_hints.set_pending(bool(self.pending_queue.items))
        return removed

    def sync_pending_from_runtime(self, runtime: Any) -> None:
        """Sync the pending strip with the active session's pending queues."""
        self.pending_queue.sync_from_runtime(runtime)
        with contextlib.suppress(Exception):
            self.key_hints.set_pending(bool(self.pending_queue.items))

    def focus_input(self) -> None:
        """Focus the composer when no dock overlay hides or replaces it."""
        if self.dock_picker.is_open or self.approval_panel.is_open:
            return
        with contextlib.suppress(NoMatches):
            if self.query_one("#input-bar", Horizontal).display:
                self.composer.focus()

    def apply_turn_state(
        self,
        state: str,
        *,
        context_warn: bool = False,
        ctx_pct: float | None = None,
        narrow: bool = False,
    ) -> None:
        """Morph the dock for ``state``: hints, warning, and input bar."""
        was_awaiting = self._turn_state == "awaiting"
        self._turn_state = state
        if state not in ("idle", "done"):
            self.composer.suggestion = ""
        self.key_hints.set_state(state, context_warn=context_warn)
        self.key_hints.set_pending(bool(self.pending_queue.items))
        self.context_warn.update_usage(ctx_pct)
        input_bar = self.query_one("#input-bar", Horizontal)
        if state == "awaiting":
            input_bar.set_class(False, "-busy")
            input_bar.display = False
        else:
            input_bar.display = True
            input_bar.set_class(state in ("thinking", "running"), "-busy")
            self.composer.apply_turn_state(state, narrow=narrow)
            if was_awaiting:
                self.call_after_refresh(self.focus_input)

    def apply_viewport_height(self, height: int) -> None:
        """Keep the composer and status bar on-screen on short viewports."""
        if height <= 0:
            return
        self.composer.apply_viewport_height(height)
        ac_max = max(3, min(10, height - 8))
        self.slash_complete.styles.max_height = ac_max
        self.file_complete.styles.max_height = ac_max
        picker_max = max(4, min(14, height - 8))
        self.dock_picker.styles.max_height = picker_max
        self.dock_picker.query_one("#picker-options").styles.max_height = max(
            2, picker_max - 2
        )

    def hide_slash_complete(self, *, refocus: bool = True) -> None:
        """Hide and clear the slash autocomplete dropdown."""
        autocomplete = self.slash_complete
        was_visible = autocomplete.styles.display != "none"
        autocomplete.styles.display = "none"
        autocomplete.clear_options()
        if refocus and was_visible and not self.dock_picker.is_open:
            self.focus_input()

    def update_slash_complete(self, text: str) -> None:
        """Show or hide slash and ``@`` file autocomplete for the composer."""
        if text.startswith("/") and " " not in text.lstrip("/"):
            hide_file_complete(self, refocus=False)
            autocomplete = self.slash_complete
            autocomplete.update_query(text)
            autocomplete.styles.display = "block"
        else:
            self.hide_slash_complete(refocus=False)
            sync_file_mention_dropdown(self)

    def _add_attachment(self, attachment: ImageAttachment) -> None:
        idx = self.attachment_bar.add(attachment)
        chrome.settle_welcome(self.app)
        details = attachment.summary_details()
        suffix = f" ({details})" if details else ""
        self.app.notify(f"Attached image #{idx}: {attachment.display_name}{suffix}")

    def _attach_paths(self, paths: tuple[Path, ...]) -> None:
        # ponytail: sync because file-mention and paste-path callers are sync; a
        # >1536 px image blocks the UI for a few hundred ms. Move to a worker if felt.
        for path in paths:
            try:
                attachment = attach_image_file(path)
            except ImageAttachmentError as exc:
                self.app.notify(str(exc), severity="warning")
                continue
            self._add_attachment(attachment)

    def _apply_pasted_file_paths(
        self, images: tuple[Path, ...], files: tuple[Path, ...]
    ) -> None:
        if images:
            self._attach_paths(images)
        if files:
            self.composer.insert("".join(format_at_token(str(path)) for path in files))

    async def on_composer_paste_clipboard_requested(
        self,
        event: Composer.PasteClipboardRequested,
    ) -> None:
        """Read an image (or fallback text/paths) from the OS clipboard."""
        clip = await read_clipboard_image()
        if clip is not None:
            data, media_type, name = clip
            try:
                attachment = await asyncio.to_thread(
                    store_image_bytes, data, media_type=media_type, name=name
                )
            except ImageAttachmentError as exc:
                self.app.notify(str(exc), severity="warning")
                return
            self._add_attachment(attachment)
            return

        if event.image_only:
            self.app.notify(
                "Clipboard has no supported image (PNG, JPEG, WebP, GIF).",
                severity="warning",
            )
            return

        text = await read_clipboard_text()
        if not text:
            self.app.notify("Clipboard is empty.", severity="warning")
            return
        images, files = extract_pasted_file_paths(text)
        if images or files:
            self._apply_pasted_file_paths(tuple(images), tuple(files))
            return
        self.composer.insert(text)

    def on_composer_paste_file_paths(self, event: Composer.PasteFilePaths) -> None:
        """Attach pasted/dropped images and insert ``@path`` tokens for other files."""
        self._apply_pasted_file_paths(event.images, event.files)

    def on_composer_pop_attachment_requested(
        self,
        _event: Composer.PopAttachmentRequested,
    ) -> None:
        """Remove the last queued image attachment."""
        removed = self.attachment_bar.pop_last()
        if removed is not None:
            self.app.notify(f"Removed attachment: {removed.display_name}")

    def on_attachment_chip_removed(self, event: AttachmentChip.Removed) -> None:
        """Remove the clicked image attachment chip."""
        removed = self.attachment_bar.remove_at(event.index)
        if removed is not None:
            self.app.notify(f"Removed attachment: {removed.display_name}")
        self.focus_input()

    def _check_vision_gate(
        self,
        controller: SessionController,
        images: tuple[ImageAttachment, ...],
        text: str,
    ) -> bool:
        if not images or text.strip().startswith("/"):
            return True
        runtime = controller.runtime
        model = getattr(runtime, "model", None) if runtime is not None else None
        support = vision_support(model)
        if support is False:
            self.app.notify(
                f"Model {model} does not support image input. "
                "Switch model (/model) or remove attachments.",
                severity="warning",
            )
            return False
        if support is None and model:
            self.app.notify(
                f"Model {model} vision support is unverified; sending image(s) anyway."
            )
        return True

    def submit_composer(
        self, *, busy_mode: BusyMode = "steer", value: str | None = None
    ) -> None:
        """Submit composer text and queued image attachments."""
        controller = self._controller
        if controller is None:
            return
        text = self.composer.text if value is None else value
        images = self.attachment_bar.attachments
        if not text.strip() and not images:
            return
        if not self._check_vision_gate(controller, images, text):
            return
        self.hide_slash_complete(refocus=False)
        hide_file_complete(self, refocus=False)
        self.composer.reset_input_history()
        self.composer.text = ""
        self.composer.suggestion = ""
        self.attachment_bar.clear()
        controller._start_turn(text, images=images, busy_mode=busy_mode)

    def on_composer_submitted(self, event: Composer.Submitted) -> None:
        self.submit_composer(busy_mode=event.busy_mode, value=event.value)

    def _recall_pending_message(
        self,
        *,
        expected_rev: int | None,
        expected_mode: BusyMode | None,
        expected_runtime: Any,
    ) -> None:
        controller = self._controller
        if controller is None:
            return
        runtime = controller.runtime
        if runtime is None:
            return
        if (
            self.dock_picker.is_open
            or self.approval_panel.is_open
            or self.slash_complete.display
            or self.file_complete.display
        ):
            return
        if expected_runtime is not runtime or expected_rev is None:
            self.sync_pending_from_runtime(runtime)
            self.app.notify("Queue changed — refreshed.")
            return
        pop_pending = getattr(runtime, "pop_pending", None)
        if not callable(pop_pending):
            return
        item: Any = pop_pending(expected_rev=expected_rev, expected_mode=expected_mode)
        self.sync_pending_from_runtime(runtime)
        if item is None:
            self.app.notify("Queue changed — refreshed.")
            return
        composer = self.composer
        draft = composer.text
        if composer.input_history_browsing:
            draft = getattr(composer._input_history, "_draft", "") or ""
            composer.reset_input_history()
        recalled = str(item.text)
        parts = [part for part in (recalled, draft) if part]
        composer.text = "\n".join(parts)
        recalled_images = tuple(getattr(item, "images", ()) or ())
        if recalled_images:
            self.attachment_bar.prepend_all(recalled_images)
        composer.reset_input_history()
        composer.suggestion = ""
        self.hide_slash_complete(refocus=False)
        hide_file_complete(self, refocus=False)
        composer.move_cursor(composer.document.end)
        self.focus_input()

    def on_composer_recall_pending_requested(
        self, event: Composer.RecallPendingRequested
    ) -> None:
        self._recall_pending_message(
            expected_rev=event.revision,
            expected_mode=event.mode,
            expected_runtime=event.runtime,
        )

    def on_pending_queue_bar_recall_requested(
        self, event: PendingQueueBar.RecallRequested
    ) -> None:
        self._recall_pending_message(
            expected_rev=event.revision,
            expected_mode=event.mode,
            expected_runtime=event.runtime,
        )

    def on_composer_text_changed(self, event: Composer.TextChanged) -> None:
        """Drive slash autocomplete from composer edits and settle welcome motion."""
        if self._controller is None:
            return
        if event.value:
            chrome.settle_welcome(self.app)
        self.update_slash_complete(event.value)

    def on_composer_suggestion_toggled(self, event: Composer.SuggestionToggled) -> None:
        """Update key hints when ghost suggestion presence flips."""
        self.key_hints.set_suggestion(event.active)

    def on_slash_autocomplete_selected(self, event: SlashAutocomplete.Selected) -> None:
        """Run the selected slash command, or prefill composer if args are required."""
        controller = self._controller
        if controller is None:
            return
        if event.requires_args:
            self.hide_slash_complete()
            composer = self.composer
            composer.text = f"/{event.command} "
            composer.action_cursor_line_end()
            self.focus_input()
            return
        self.hide_slash_complete()
        self.composer.text = ""
        controller._start_turn(f"/{event.command}")

    def on_slash_autocomplete_completed(
        self, event: SlashAutocomplete.Completed
    ) -> None:
        """Fill the selected slash command without running it."""
        if self._controller is None:
            return
        self.hide_slash_complete()
        composer = self.composer
        composer.text = f"/{event.command} "
        composer.action_cursor_line_end()
        self.focus_input()

    def on_text_area_selection_changed(self, event: TextArea.SelectionChanged) -> None:
        """Keep ``@`` file autocomplete aligned when the composer cursor moves."""
        if self._controller is not None and event.text_area is self.composer:
            sync_file_mention_dropdown(self)

    def on_slash_autocomplete_dismissed(
        self, _event: SlashAutocomplete.Dismissed
    ) -> None:
        """Dismiss the slash autocomplete dropdown."""
        if self._controller is not None:
            self.hide_slash_complete()

    def on_file_mention_autocomplete_selected(
        self, event: FileMentionAutocomplete.Selected
    ) -> None:
        """Insert the selected ``@path`` token or attach the selected image."""
        if self._controller is not None:
            apply_file_mention_selection(self, event.rel_path)

    def on_file_mention_autocomplete_dismissed(
        self, _event: FileMentionAutocomplete.Dismissed
    ) -> None:
        """Dismiss the ``@`` file-mention dropdown."""
        if self._controller is not None:
            hide_file_complete(self)

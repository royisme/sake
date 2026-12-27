"""Dock operations on queued messages and attachments."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sake.agent.harness.queues import BusyMode
from sake.app.tui.file_complete import hide_file_complete
from sake.provider.model_registry import vision_support
from sake.provider.types import ImageAttachment

if TYPE_CHECKING:
    from sake.app.tui.session_controller import SessionController
    from sake.app.tui.views.dock import DockView


def check_vision_gate(
    dock: DockView,
    controller: SessionController,
    images: tuple[ImageAttachment, ...],
    text: str,
) -> bool:
    """Warn about image input the model rejects; return whether to send."""
    if not images or text.strip().startswith("/"):
        return True
    runtime = controller.runtime
    model = getattr(runtime, "model", None) if runtime is not None else None
    support = vision_support(model)
    if support is False:
        dock.app.notify(
            f"Model {model} does not support image input. "
            "Switch model (/model) or remove attachments.",
            severity="warning",
        )
        return False
    if support is None and model:
        dock.app.notify(
            f"Model {model} vision support is unverified; sending image(s) anyway."
        )
    return True


def recall_pending_message(
    dock: DockView,
    *,
    expected_rev: int | None,
    expected_mode: BusyMode | None,
    expected_runtime: Any,
) -> None:
    """Pop the newest queued message back into the composer above the draft."""
    controller = dock._controller
    if controller is None:
        return
    runtime = controller.runtime
    if runtime is None:
        return
    if (
        dock.dock_picker.is_open
        or dock.approval_panel.is_open
        or dock.slash_complete.display
        or dock.file_complete.display
    ):
        return
    if expected_runtime is not runtime or expected_rev is None:
        dock.sync_pending_from_runtime(runtime)
        dock.app.notify("Queue changed — refreshed.")
        return
    pop_pending = getattr(runtime, "pop_pending", None)
    if not callable(pop_pending):
        return
    item: Any = pop_pending(expected_rev=expected_rev, expected_mode=expected_mode)
    dock.sync_pending_from_runtime(runtime)
    if item is None:
        dock.app.notify("Queue changed — refreshed.")
        return
    composer = dock.composer
    draft = composer.text
    if composer.input_history_browsing:
        draft = getattr(composer._input_history, "_draft", "") or ""
        composer.reset_input_history()
    recalled = str(item.text)
    parts = [part for part in (recalled, draft) if part]
    composer.text = "\n".join(parts)
    recalled_images = tuple(getattr(item, "images", ()) or ())
    if recalled_images:
        dock.attachment_bar.prepend_all(recalled_images)
    composer.reset_input_history()
    composer.suggestion = ""
    dock.hide_slash_complete(refocus=False)
    hide_file_complete(dock, refocus=False)
    composer.move_cursor(composer.document.end)
    dock.focus_input()


__all__ = ["check_vision_gate", "recall_pending_message"]

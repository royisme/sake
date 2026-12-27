"""Image attachment bar widget and transcript formatting helpers for the TUI."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from textual.containers import Horizontal
from textual.message import Message
from textual.widgets import Static

from sake.provider.types.media import ImageAttachment


def format_user_transcript(
    text: str,
    images: Sequence[ImageAttachment] | None = None,
) -> str:
    """Format user text plus attached image badges for transcript display/replay."""
    lines: list[str] = []
    if images:
        for idx, img in enumerate(images, start=1):
            details = img.summary_details()
            suffix = f" ({details})" if details else ""
            lines.append(f"[Image #{idx}: {img.display_name}{suffix}]")
    body = text.strip()
    if body:
        lines.append(body)
    return "\n".join(lines)


def parse_entry_images(payload: dict[str, Any]) -> list[ImageAttachment]:
    """Hydrate ``ImageAttachment`` models from a persisted tape entry payload."""
    raw = payload.get("images")
    if not isinstance(raw, list) or not raw:
        return []
    out: list[ImageAttachment] = []
    for item in raw:
        if isinstance(item, ImageAttachment):
            out.append(item)
        elif isinstance(item, dict):
            out.append(ImageAttachment.model_validate(item))
    return out


class AttachmentChip(Static):
    """Clickable chip showing one queued image attachment with a remove affordance."""

    class Removed(Message):
        """Posted when the user clicks a chip to remove that attachment."""

        def __init__(self, index: int) -> None:
            super().__init__()
            self.index = index

    def __init__(
        self,
        index: int,
        attachment: ImageAttachment,
        **kwargs: Any,
    ) -> None:
        details = attachment.summary_details()
        detail_part = f" · {details}" if details else ""
        label = f"#{index + 1} {attachment.display_name}{detail_part} [x]"
        super().__init__(label, classes="attachment-chip", **kwargs)
        self.index = index
        self.attachment = attachment
        self.tooltip = "Click to remove image attachment"

    def on_click(self) -> None:
        self.post_message(self.Removed(self.index))


class AttachmentBar(Horizontal):
    """Horizontal strip above the composer displaying pending image attachments."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._items: list[ImageAttachment] = []

    @property
    def attachments(self) -> tuple[ImageAttachment, ...]:
        """Return an immutable snapshot of queued image attachments."""
        return tuple(self._items)

    def has_attachments(self) -> bool:
        """Return True when at least one image is queued for the next turn."""
        return bool(self._items)

    def add(self, attachment: ImageAttachment) -> int:
        """Append one attachment and return its 1-based display number."""
        self._items.append(attachment)
        self._sync()
        return len(self._items)

    def prepend_all(self, attachments: Sequence[ImageAttachment]) -> None:
        """Prepend attachments in order ahead of existing draft images."""
        if not attachments:
            return
        self._items = [*attachments, *self._items]
        self._sync()

    def remove_at(self, index: int) -> ImageAttachment | None:
        """Remove and return the attachment at ``index``, if valid."""
        if not (0 <= index < len(self._items)):
            return None
        removed = self._items.pop(index)
        self._sync()
        return removed

    def pop_last(self) -> ImageAttachment | None:
        """Remove and return the most recently added attachment."""
        if not self._items:
            return None
        removed = self._items.pop()
        self._sync()
        return removed

    def clear(self) -> list[ImageAttachment]:
        """Remove and return all queued attachments."""
        items = list(self._items)
        self._items.clear()
        self._sync()
        return items

    def _sync(self) -> None:
        self.styles.display = "block" if self._items else "none"
        if not self.is_mounted:
            return
        self.call_after_refresh(self._rebuild_chips)

    async def _rebuild_chips(self) -> None:
        await self.remove_children()
        if not self._items:
            return
        for idx, item in enumerate(self._items):
            await self.mount(AttachmentChip(idx, item))
        await self.mount(
            Static("click [x] or Backspace to remove", classes="attachment-hint")
        )

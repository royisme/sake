"""Pending-queue strip displayed above the composer while a run is active."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from rich.text import Text
from textual.widgets import Static

from sake.agent.loop.types import QueuedUserMessage
from sake.app.tui.attachments import format_user_transcript
from sake.app.tui.theme import SakeTheme, get_theme, theme_for_app


@dataclass(frozen=True)
class PendingQueueItem:
    """One queued user message waiting to be injected into the active session."""

    raw_text: str
    display_text: str
    mode: str = "follow_up"


def _one_line(text: str, limit: int = 80) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[: max(0, limit - 1)].rstrip() + "…"


def _extract_queue_items(runtime: Any) -> list[PendingQueueItem]:
    items: list[PendingQueueItem] = []
    for mode, attr in (("steer", "steering_queue"), ("follow_up", "follow_up_queue")):
        queue = getattr(runtime, attr, None)
        if not queue:
            continue
        for entry in list(queue):
            if isinstance(entry, QueuedUserMessage):
                raw_text = entry.text
                display_text = format_user_transcript(entry.text, entry.images)
            elif isinstance(entry, str):
                raw_text = entry
                display_text = entry
            else:
                continue
            items.append(
                PendingQueueItem(
                    raw_text=raw_text,
                    display_text=display_text,
                    mode=mode,
                )
            )
    return items


class PendingQueueBar(Static):
    """Strip above the composer listing queued steer/follow-up messages."""

    DEFAULT_CSS = """
    PendingQueueBar {
        display: none;
        height: auto;
        padding: 0 1;
        margin: 0 2 0 2;
        background: $surface;
        color: $text-muted;
        border-left: tall $secondary;
    }
    Screen.-narrow PendingQueueBar {
        margin: 0 1;
    }
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__("", **kwargs)
        self._items: list[PendingQueueItem] = []
        self.display = False

    @property
    def items(self) -> tuple[PendingQueueItem, ...]:
        """Return an immutable snapshot of currently queued items."""
        return tuple(self._items)

    def _theme(self) -> SakeTheme:
        try:
            return theme_for_app(self.app)
        except RuntimeError:
            return get_theme()

    @staticmethod
    def build_text(
        items: list[PendingQueueItem], theme: SakeTheme | None = None
    ) -> Text:
        """Render all pending queued messages into compact single-line rows."""
        resolved = theme or get_theme()
        muted = resolved.style("muted")
        accent = resolved.style("teal")
        fg = resolved.style("fg")
        text = Text()
        for idx, item in enumerate(items):
            if idx:
                text.append("\n")
            tag = "steer" if item.mode == "steer" else "queued"
            text.append("◷ ", style=accent)
            text.append(f"{tag}: ", style=muted)
            text.append(_one_line(item.display_text or item.raw_text), style=fg)
        return text

    def _sync(self) -> None:
        if not self._items:
            self.display = False
            self.update("")
            return
        self.update(self.build_text(self._items, self._theme()))
        self.display = True

    def enqueue(
        self,
        raw_text: str,
        *,
        display_text: str | None = None,
        mode: str = "follow_up",
    ) -> None:
        """Append one queued user message to the bar."""
        self._items.append(
            PendingQueueItem(
                raw_text=raw_text,
                display_text=raw_text if display_text is None else display_text,
                mode=mode,
            )
        )
        self._sync()

    def consume_matching(
        self, raw_text: str, *, display_text: str | None = None
    ) -> bool:
        """Remove the first queued item matching ``raw_text``; return True if found."""
        for idx, item in enumerate(self._items):
            if item.raw_text != raw_text:
                continue
            if (
                raw_text == ""
                and display_text is not None
                and item.display_text != display_text
            ):
                continue
            self._items.pop(idx)
            self._sync()
            return True
        return False

    def sync_from_runtime(self, runtime: Any) -> None:
        """Replace displayed items with the active session's pending queues."""
        self._items = _extract_queue_items(runtime) if runtime is not None else []
        self._sync()

    def clear(self) -> None:
        """Clear all displayed pending items."""
        self._items.clear()
        self._sync()

    def refresh_theme(self) -> None:
        """Re-render with the current theme colors."""
        if self._items:
            self.update(self.build_text(self._items, self._theme()))


__all__ = ["PendingQueueBar", "PendingQueueItem"]

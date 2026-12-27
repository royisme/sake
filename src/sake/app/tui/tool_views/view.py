"""ToolCallView widget: frozen data carrier, renderer protocol, and widget."""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal, Protocol

from rich.text import Text
from textual.timer import Timer
from textual.widgets import Static

from sake.app.tui.selection_copy import has_selection
from sake.app.tui.tool_views.formatters import extract_duration_s

if TYPE_CHECKING:
    from sake.app.tui.tool_views.registry import ToolViewRegistry

PREVIEW_LINES = 20

FOLD_GLYPHS: dict[str, str] = {
    "success": "✓ ",
    "error": "✗ ",
    "pending": "● ",
}


def truncate_preview(text: str, max_lines: int = PREVIEW_LINES) -> str:
    """Tail-preview: keep last ``max_lines``, prefix '…N more lines' if truncated."""
    lines = text.split("\n")
    if len(lines) <= max_lines:
        return text
    hidden = len(lines) - max_lines
    return f"…{hidden} more lines\n" + "\n".join(lines[-max_lines:])


@dataclass(frozen=True)
class ToolCallViewData:
    """Pure state carrier — the contract between assembly and renderers."""

    tool_name: str
    arguments: dict
    phase: Literal["start", "update", "finish"] = "start"
    status: Literal["pending", "success", "error"] = "pending"
    content: str = ""
    metadata: dict = field(default_factory=dict)
    expanded: bool = False
    detail: str | None = None
    started_at: float | None = None
    duration_s: float | None = None


class ToolViewRenderer(Protocol):
    """Structural type for a renderer: accepts ToolCallViewData, returns Rich Text."""

    def render(self, data: ToolCallViewData) -> Text: ...


_STATUS_CLASSES = ("status-pending", "status-success", "status-error")


class ToolCallView(Static):
    """Interactive tool-call card with status rail, fold chevron, and live timer.

    Default collapsed; click directly or press ``Ctrl+T`` + ``Enter`` to toggle.
    Fold state lives on the widget (``_expanded``) so updates never overwrite it.
    """

    can_focus = True
    FOCUS_ON_CLICK = False

    DEFAULT_CSS = """
    ToolCallView {
        margin-top: 0;
        margin-bottom: 0;
        padding: 0 1;
    }
    ToolCallView.status-pending {
        border-left: thick $warning;
        background: $boost;
    }
    ToolCallView.status-success {
        border-left: thick $success;
        background: transparent;
    }
    ToolCallView.status-error {
        border-left: thick $error;
        background: $error 10%;
    }
    ToolCallView:hover {
        background: $boost;
    }
    ToolCallView:focus {
        border-left: thick $accent;
        background: $boost;
    }
    """

    def __init__(
        self,
        tool_name: str,
        *,
        registry: ToolViewRegistry | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(markup=False, **kwargs)
        self._data = ToolCallViewData(tool_name=tool_name, arguments={})
        self._expanded = False
        self._elapsed_timer: Timer | None = None
        if registry is None:
            from sake.app.tui.tool_views.registry import default_registry

            registry = default_registry
        self._registry = registry

    @property
    def data(self) -> ToolCallViewData:
        return self._data

    @property
    def expanded(self) -> bool:
        return self._expanded

    def on_mount(self) -> None:
        if self._data.status == "pending" and self._data.started_at is None:
            self._data = replace(self._data, started_at=time.monotonic())
        self._sync_timer()

    def on_unmount(self) -> None:
        self._cancel_timer()

    def on_click(self) -> None:
        """Toggle folded/expanded view when clicked with the mouse."""
        if not has_selection(self):
            self.toggle_expand()

    def toggle_expand(self) -> None:
        """Flip fold state and re-render."""
        self._expanded = not self._expanded
        self._refresh_state()

    def update(self, data: ToolCallViewData) -> None:  # type: ignore[override]
        """Swap data, track timing, switch status class, and re-render."""
        prev_started = self._data.started_at
        if data.status == "pending" and data.started_at is None:
            started = prev_started if prev_started is not None else time.monotonic()
            data = replace(data, started_at=started)
        elif data.phase == "finish" and data.duration_s is None:
            started = data.started_at if data.started_at is not None else prev_started
            duration_s = extract_duration_s(data.metadata, started)
            if duration_s is not None:
                data = replace(data, started_at=started, duration_s=duration_s)
        self._data = data
        self._refresh_state()
        self._sync_timer()

    def _sync_timer(self) -> None:
        if self._data.status == "pending" and self.is_mounted:
            if self._elapsed_timer is None:
                self._elapsed_timer = self.set_interval(1.0, self._tick_elapsed)
        else:
            self._cancel_timer()

    def _tick_elapsed(self) -> None:
        if self._data.status != "pending":
            self._cancel_timer()
            return
        self._refresh_state()

    def _cancel_timer(self) -> None:
        if self._elapsed_timer is not None:
            self._elapsed_timer.stop()
            self._elapsed_timer = None

    def _refresh_state(self) -> None:
        self.remove_class(*_STATUS_CLASSES)
        self.add_class(f"status-{self._data.status}")
        data = replace(self._data, expanded=self._expanded)
        rendered: Text = self._registry.get(data.tool_name).render(data)
        super().update(rendered)


__all__ = [
    "FOLD_GLYPHS",
    "PREVIEW_LINES",
    "ToolCallView",
    "ToolCallViewData",
    "ToolViewRenderer",
    "truncate_preview",
]

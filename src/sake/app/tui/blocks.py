"""Pure transcript block widgets for the TUI.

These are non-interactive ``Static`` subclasses used as transcript blocks: a
welcome panel, a task tree, and a todo checklist. ``TaskTree`` / ``TodoChecklist``
hold no state machines or timers; ``WelcomeBox`` plays a finite welcome ritual
through the motion layer (its only timer, owned by ``AnimatedStatic``). The
integration layer mounts them and feeds them data.
"""

from __future__ import annotations

import re
from typing import Any

from rich.text import Text
from textual.widgets import Static

from sake.app.tui.motion import AnimatedStatic

_CHECKED_RE = re.compile(r"^\s*(?:-\s+)?\[x\]\s*(.*)$", re.IGNORECASE)
_UNCHECKED_RE = re.compile(r"^\s*(?:-\s+)?\[\s\]\s*(.*)$")


class WelcomeBox(AnimatedStatic):
    """Minimal centered sake-pouring emblem that settles cleanly in open space."""

    DEFAULT_CSS = """
    WelcomeBox {
        border: none;
        background: transparent;
        width: 100%;
        height: 1fr;
        content-align: center middle;
        text-align: left;
        padding: 1;
    }
    """

    def __init__(self, content: str = "sake ready", **kwargs: Any) -> None:
        # markup=False so literal "[" in version/workspace strings renders verbatim.
        super().__init__(content, markup=False, **kwargs)


class TaskTree(Static):
    """A header line plus a list of child lines, joined with box-drawing chars.

    The last child uses ``└``; earlier children use ``├``. Pure formatting —
    no expand/collapse state.
    """

    def __init__(
        self,
        header: str,
        children: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        self._header = header
        self._children: list[str] = list(children) if children else []
        # markup=False: header/children come from tool args (model-controlled),
        # which may contain literal "[" that Rich would misread as a tag.
        super().__init__(self._build_text(), markup=False, **kwargs)

    def _build_text(self) -> str:
        lines = [self._header]
        last = len(self._children) - 1
        for i, child in enumerate(self._children):
            prefix = "└ " if i == last else "├ "
            lines.append(f"{prefix}{child}")
        return "\n".join(lines)

    def update_children(self, header: str, children: list[str]) -> None:
        """Replace the header and child lines and re-render."""
        self._header = header
        self._children = list(children)
        self.update(self._build_text())


class TodoChecklist(Static):
    """Checklist that renders ``[x]``/``[ ]`` (and ``- [x]``/``- [ ]``) lines.

    Completed items are rendered struck-through prefixed with ``✓``; pending
    items get an ``○`` marker. The widget is built from ``rich.text.Text``
    objects with explicit ``strike`` styling (no markup parsing), so literal
    ``[`` in item text (model/user-controlled) renders verbatim instead of
    being misread as a Rich tag or silently dropped.
    """

    def __init__(self, lines: list[str] | None = None, **kwargs: Any) -> None:
        self._items: list[str] = list(lines) if lines else []
        # Keep the built Text on the instance so it is inspectable without a
        # running app (Static.visual needs an active app console when the
        # content is a renderable). The same Text feeds the widget render.
        self.renderable_text: Text = self._build_text()
        super().__init__(self.renderable_text, markup=False, **kwargs)

    @classmethod
    def _format_item(cls, line: str) -> Text:
        """Build a styled Text for one checklist line (no markup parsing)."""
        m = _CHECKED_RE.match(line)
        if m:
            text = m.group(1).strip() or ""
            return cls._styled_item("✓ ", text, strike=True)
        m = _UNCHECKED_RE.match(line)
        if m:
            text = m.group(1).strip() or ""
            return cls._styled_item("○ ", text, strike=False)
        # Not a checklist line — render as-is with a pending marker.
        return cls._styled_item("○ ", line.strip(), strike=False)

    @staticmethod
    def _styled_item(marker: str, text: str, *, strike: bool) -> Text:
        item = Text(marker)
        item.append(text, style="strike" if strike else "")
        return item

    def _build_text(self) -> Text:
        """Compose all items into a single multi-line Text."""
        result = Text()
        for i, item in enumerate(self._items):
            if i > 0:
                result.append("\n")
            result.append_text(self._format_item(item))
        return result

    def update_items(self, lines: list[str]) -> None:
        """Replace the checklist contents and re-render."""
        self._items = list(lines)
        self.renderable_text = self._build_text()
        # self.update() needs an active app loop; skip when not yet mounted
        # (e.g. constructing/inspecting in tests). renderable_text is the
        # source of truth either way.
        if self.is_running:
            self.update(self.renderable_text)


__all__ = [
    "TaskTree",
    "TodoChecklist",
    "WelcomeBox",
]

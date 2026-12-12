"""One-row session bar showing project, session, turn, and model."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rich.cells import cell_len
from rich.text import Text
from textual import events
from textual.visual import VisualType
from textual.widgets import Static

from sake.app.tui.theme import SakeTheme, get_theme, theme_for_app


@dataclass(frozen=True)
class SessionBarData:
    """Snapshot rendered by :class:`SessionBar`."""

    project: str
    session_label: str = ""
    turn_number: int = 0
    model: str | None = None
    provider: str | None = None


def _truncate_plain(text: str, max_width: int) -> str:
    if max_width <= 0:
        return ""
    if cell_len(text) <= max_width:
        return text
    if max_width == 1:
        return "…"
    budget = max_width - 1
    out: list[str] = []
    used = 0
    for ch in text:
        width = cell_len(ch)
        if used + width > budget:
            break
        out.append(ch)
        used += width
    return "".join(out) + "…"


def _left_segments(data: SessionBarData, theme: SakeTheme, *, suffix: bool) -> Text:
    out = Text()
    out.append("✦ sake", style=theme.style("agent_identity", bold=True))
    out.append(" │ ", style=theme.get("muted"))
    out.append(data.project, style=theme.get("fg2"))
    if suffix:
        if data.session_label:
            out.append(f" {data.session_label}", style=theme.get("muted"))
        if data.turn_number > 0:
            out.append(f" · Turn {data.turn_number}", style=theme.get("muted"))
    return out


def _right_text(data: SessionBarData, theme: SakeTheme) -> Text:
    out = Text()
    if not data.model:
        return out
    out.append("/model", style=theme.get("muted"))
    out.append(f" {data.model}", style=theme.get("fg2"))
    if data.provider:
        out.append(f" via {data.provider}", style=theme.get("muted"))
    return out


def _truncate_text(text: Text, width: int) -> Text:
    if width <= 0:
        return Text()
    if text.cell_len <= width:
        return text
    plain = _truncate_plain(text.plain, width)
    out = Text()
    style = text.spans[0].style if text.spans else None
    out.append(plain, style=style)
    return out


class SessionBar(Static):
    """Top bar naming the project, session, turn, and active model."""

    DEFAULT_CSS = """
    SessionBar {
        height: 1;
        background: $panel;
        padding: 0 2;
        color: $text;
    }
    """

    def __init__(self, data: SessionBarData | None = None, **kwargs: Any) -> None:
        self._data = data or SessionBarData(project=Path.cwd().name)
        super().__init__(self.build_text(self._data, 0), **kwargs)

    def _apply_text(self, text: Text) -> None:
        if text == self.__dict__.get("_applied_text"):
            return
        self._applied_text = text
        with contextlib.suppress(RuntimeError):
            super().update(text, layout=False)

    def on_resize(self, _event: events.Resize) -> None:
        """Re-render at the new width immediately."""
        try:
            theme = theme_for_app(self.app)
        except RuntimeError:
            theme = get_theme()
        self._apply_text(self.build_text(self._data, _event.size.width, theme))

    def update_data(self, data: SessionBarData) -> None:
        """Re-render the bar from ``data``."""
        self._data = data
        try:
            theme = theme_for_app(self.app)
        except RuntimeError:
            theme = get_theme()
        width = self.content_size.width or self.size.width
        self._apply_text(self.build_text(data, width, theme))

    def update(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, content: VisualType | SessionBarData = "", *, layout: bool = True
    ) -> None:
        """Update from ``SessionBarData`` or a regular renderable."""
        if isinstance(content, SessionBarData):
            self.update_data(content)
        else:
            super().update(content, layout=layout)

    @staticmethod
    def build_text(
        data: SessionBarData, width: int, theme: SakeTheme | None = None
    ) -> Text:
        """Build the bar text, degrading right/suffix sections when narrow."""
        resolved = theme or get_theme()
        left = _left_segments(data, resolved, suffix=True)
        right = _right_text(data, resolved)
        if width <= 0:
            if right.cell_len:
                left.append("  ")
                left.append_text(right)
            return left
        if 0 < width < 100:
            if left.cell_len <= width:
                return left
            core = _left_segments(data, resolved, suffix=False)
            return _truncate_text(core, width)
        if not right.cell_len:
            return _truncate_text(left, width)
        if left.cell_len + right.cell_len + 2 > width:
            return _truncate_text(left, width)
        gap = width - left.cell_len - right.cell_len
        left.append(" " * gap)
        left.append_text(right)
        return left


def _short_session_id(runtime: Any) -> str:
    record = getattr(runtime, "record", None)
    meta = getattr(record, "meta", None)
    for candidate in (
        getattr(runtime, "session_id", None),
        getattr(meta, "session_id", None),
        getattr(record, "session_id", None),
        getattr(runtime, "id", None),
    ):
        if candidate:
            return str(candidate)[:8]
    return ""


def _provider_name(runtime: Any, model: str | None) -> str | None:
    """Resolve a provider display label via the model registry."""
    from sake.provider.model_registry import lookup, provider_label

    info = lookup(model)
    label = getattr(info, "provider_label", None)
    if label is None:
        kind = getattr(info, "provider_kind", None)
        if kind is not None:
            label = provider_label(kind)
    if label is None:
        provider = getattr(runtime, "provider", None)
        if isinstance(provider, str):
            label = provider_label(provider) or provider
        elif provider is not None:
            meta = getattr(provider, "METADATA", None)
            name = getattr(meta, "name", None)
            if name is not None:
                label = provider_label(name)
    return label if isinstance(label, str) and label else None


def build_session_bar_data(
    runtime: Any, *, turn_number: int = 0, session_index: int | None = None
) -> SessionBarData:
    """Extract bar fields from a session runtime object."""
    record = getattr(runtime, "record", None)
    meta = getattr(record, "meta", None)
    cwd = (
        getattr(meta, "cwd", None)
        or getattr(runtime, "cwd", None)
        or getattr(record, "cwd", None)
        or Path.cwd()
    )
    project = Path(str(cwd)).name or str(cwd)
    session_label = (
        f"Session #{session_index}"
        if session_index is not None
        else _short_session_id(runtime)
    )
    raw_model = getattr(runtime, "model", None)
    model = raw_model if isinstance(raw_model, str) and raw_model else None
    return SessionBarData(
        project=project,
        session_label=session_label,
        turn_number=turn_number,
        model=model,
        provider=_provider_name(runtime, model),
    )


__all__ = ["SessionBar", "SessionBarData", "build_session_bar_data"]

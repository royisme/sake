"""One-row session bar showing project, optional title, and short model."""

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

from sake.app.tui.statusbar_data import _runtime_reasoning
from sake.app.tui.textutil import truncate_plain as _truncate_plain
from sake.app.tui.theme import SakeTheme, get_theme, theme_for_app


@dataclass(frozen=True)
class SessionBarData:
    """Snapshot rendered by :class:`SessionBar`."""

    project: str
    session_label: str = ""
    turn_number: int = 0
    model: str | None = None
    provider: str | None = None
    title: str | None = None
    effort: str | None = None


def _left_segments(
    data: SessionBarData, theme: SakeTheme, *, suffix: bool, title: str | None = None
) -> Text:
    out = Text()
    out.append("✦ sake", style=theme.style("agent_identity", bold=True))
    out.append("   ", style=theme.get("muted"))
    out.append(data.project, style=theme.get("fg2"))
    effective_title = data.title if title is None else title
    if suffix and effective_title:
        out.append(f" / {effective_title}", style=theme.get("muted"))
    return out


def _short_model_name(model: str) -> str:
    if "/" in model:
        return model.rsplit("/", 1)[-1]
    return model


def _right_text(
    data: SessionBarData, theme: SakeTheme, *, compact: bool = False
) -> Text:
    out = Text()
    if not data.model:
        return out
    out.append(_short_model_name(data.model), style=theme.get("fg2"))
    if data.effort:
        out.append(f" · {data.effort}", style=theme.get("muted"))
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
    """Top bar naming the project, session title, and active model."""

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
        width = self.content_size.width or _event.size.width
        self._apply_text(self.build_text(self._data, width, theme))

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
        """Build the bar text, truncating the title before project or model."""
        resolved = theme or get_theme()
        right = _right_text(data, resolved, compact=True)
        if width <= 0:
            left = _left_segments(data, resolved, suffix=True)
            if right.cell_len:
                left.append("  ")
                left.append_text(right)
            return left
        core = _left_segments(data, resolved, suffix=False)
        if data.title:
            gap = 2 if right.cell_len else 0
            title_budget = width - core.cell_len - 3 - right.cell_len - gap
            if title_budget >= 4 or title_budget >= cell_len(data.title):
                fitted = _left_segments(
                    data,
                    resolved,
                    suffix=True,
                    title=_truncate_plain(data.title, title_budget),
                )
                if right.cell_len:
                    fitted.append(
                        " " * max(2, width - fitted.cell_len - right.cell_len)
                    )
                    fitted.append_text(right)
                return fitted
        if not right.cell_len:
            return _truncate_text(core, width)
        if core.cell_len + right.cell_len + 2 <= width:
            core.append(" " * (width - core.cell_len - right.cell_len))
            core.append_text(right)
            return core
        if width < 28:
            return _truncate_text(core, width)
        max_right = min(right.cell_len, max(10, width // 2 - 2))
        short_right = _truncate_text(right, max_right)
        if core.cell_len + short_right.cell_len + 2 > width:
            return _truncate_text(core, width)
        fitted_core = _truncate_text(core, width - short_right.cell_len - 2)
        fitted_core.append(
            " " * max(2, width - fitted_core.cell_len - short_right.cell_len)
        )
        fitted_core.append_text(short_right)
        return fitted_core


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
    raw_title = getattr(meta, "title", None)
    title = (
        raw_title.strip() if isinstance(raw_title, str) and raw_title.strip() else None
    )
    return SessionBarData(
        project=project,
        session_label=session_label,
        turn_number=turn_number,
        model=model,
        provider=_provider_name(runtime, model),
        title=title,
        effort=_runtime_reasoning(runtime),
    )


__all__ = ["SessionBar", "SessionBarData", "build_session_bar_data"]

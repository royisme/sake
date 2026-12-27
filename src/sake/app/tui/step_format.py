"""Fixed-column Rich ``Text`` builders for turn/step rows."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import suppress
from typing import Any, Protocol

from rich.cells import cell_len
from rich.text import Text

from sake.app.tui.diff_format import format_diff_stats, format_diff_stats_text
from sake.app.tui.turn_state import (
    StepRecord,
    StepState,
    step_counts_summary,
    truncate_cols,
)


class StateLike(Protocol):
    """Glyph/color/label triple for a named state."""

    @property
    def glyph(self) -> str: ...

    @property
    def color_token(self) -> str: ...

    @property
    def label(self) -> str: ...


class ThemeLike(Protocol):
    """Structural subset of the session theme used by step formatting."""

    @property
    def no_color(self) -> bool: ...

    def get(self, role_or_token: str) -> str: ...

    def style(
        self,
        fg: str | None = None,
        *,
        bg: str | None = None,
        bold: bool = False,
        italic: bool = False,
    ) -> str: ...

    def state(self, name: str) -> StateLike: ...

    def state_color(self, name: str) -> str: ...


_FALLBACK_GLYPHS: dict[str, str] = {
    "idle": "○",
    "queued": "○",
    "thinking": "◐",
    "running": "●",
    "awaiting": "◆",
    "done": "✓",
    "failed": "✗",
    "interrupted": "⊘",
    "denied": "✕",
}

_FALLBACK_TOKENS: dict[str, str] = {
    "idle": "muted",
    "queued": "muted",
    "thinking": "magenta",
    "running": "blue",
    "awaiting": "yellow",
    "done": "green",
    "failed": "red",
    "interrupted": "orange",
    "denied": "yellow",
}


class _FallbackState:
    def __init__(self, name: str) -> None:
        self.glyph = _FALLBACK_GLYPHS.get(name, "●")
        self.color_token = _FALLBACK_TOKENS.get(name, "muted")
        self.label = name


class _FallbackTheme:
    @property
    def no_color(self) -> bool:
        return True

    def get(self, role_or_token: str) -> str:
        return ""

    def style(
        self,
        fg: str | None = None,
        *,
        bg: str | None = None,
        bold: bool = False,
        italic: bool = False,
    ) -> str:
        return ""

    def state(self, name: str) -> _FallbackState:
        return _FallbackState(name)

    def state_color(self, name: str) -> str:
        return ""


def _resolve_theme(theme: ThemeLike | None) -> ThemeLike:
    if theme is not None:
        return theme
    try:
        from sake.app.tui.theme import get_theme
    except ImportError:
        return _FallbackTheme()
    resolved: Any = get_theme()
    return resolved  # type: ignore[return-value]


def pad_right(text: str, cols: int) -> str:
    """Pad on the right to exactly ``cols`` cells (truncating if needed)."""
    clipped = truncate_cols(text, cols) if cell_len(text) > cols else text
    return clipped + " " * max(0, cols - cell_len(clipped))


def pad_left(text: str, cols: int) -> str:
    """Pad on the left to exactly ``cols`` cells (truncating if needed)."""
    clipped = truncate_cols(text, cols) if cell_len(text) > cols else text
    return " " * max(0, cols - cell_len(clipped)) + clipped


def _style(
    theme: ThemeLike,
    token: str | None = None,
    *,
    fg: str | None = None,
    bold: bool = False,
    italic: bool = False,
) -> str:
    if theme.no_color:
        return ""
    color = fg
    if color is None and token is not None:
        color = theme.get(token)
    try:
        return theme.style(fg=color or None, bold=bold, italic=italic)
    except (KeyError, ValueError):
        return theme.style(fg=token or fg, bold=bold, italic=italic)


def _state_glyph(theme: ThemeLike, name: str) -> str:
    try:
        return theme.state(name).glyph
    except (AttributeError, KeyError, TypeError, ValueError):
        return _FALLBACK_GLYPHS.get(name, "●")


def _state_style(theme: ThemeLike, name: str) -> str:
    if theme.no_color:
        return ""
    token = _FALLBACK_TOKENS.get(name, "muted")
    with suppress(AttributeError, KeyError, TypeError, ValueError):
        token = theme.state(name).color_token
    try:
        color = theme.state_color(name)
    except (AttributeError, KeyError, TypeError, ValueError):
        color = theme.get(token)
    try:
        return theme.style(fg=color or None)
    except (KeyError, ValueError):
        return theme.style(fg=token)


def _step_state_name(step: StepRecord) -> str:
    return step.state.value


def format_step_duration(duration_s: float | None) -> str:
    """Format a step duration as ``124ms``, ``1.3s``, or ``1m02s``."""
    if duration_s is None:
        return ""
    clamped = max(0.0, duration_s)
    if clamped < 1.0:
        return f"{round(clamped * 1000)}ms"
    if clamped < 60.0:
        return f"{clamped:.1f}s"
    minutes, seconds = divmod(int(clamped), 60)
    return f"{minutes}m{seconds:02d}s"


def _exit_text(step: StepRecord) -> tuple[str, str | None]:
    if step.state is StepState.INTERRUPTED:
        return "stopped", "orange"
    if step.state is StepState.DENIED:
        return "denied", "yellow"
    if step.exit_code is not None:
        if step.exit_code != 0:
            return f"exit {step.exit_code}", "red"
        return f"exit {step.exit_code}", "muted"
    if step.state is StepState.FAILED:
        return "failed", "red"
    if step.tool_name == "run_code" and step.dispatch_count is not None:
        unit = "call" if step.dispatch_count == 1 else "calls"
        return f"{step.dispatch_count} {unit}", "muted"
    return "", None


def _append_diff_stats_col(
    text: Text, diff: dict[str, Any] | None, cols: int, theme: ThemeLike
) -> None:
    plain = format_diff_stats(diff)
    styled = format_diff_stats_text(diff, theme)
    if not plain or styled is None:
        text.append(" " * cols)
        return
    if cell_len(plain) > cols:
        text.append(truncate_cols(plain, cols), style=_style(theme, "muted"))
        return
    text.append(" " * (cols - cell_len(plain)))
    text.append_text(styled)


def format_step_row(
    step: StepRecord, width: int, theme: ThemeLike | None = None
) -> Text:
    """Build one fixed-column step row at the given terminal width."""
    resolved = _resolve_theme(theme)
    effective = width if width > 0 else 100
    show_lines = effective >= 100
    show_exit = effective >= 84
    diff_plain = format_diff_stats(step.diff)
    narrow_diff = not show_exit and bool(diff_plain)
    right_cols = max(9, cell_len(diff_plain) + 1) if narrow_diff else 9
    if show_exit:
        right_cols += 10
    if show_lines:
        right_cols += 10
    args_cols = max(0, effective - 2 - 8 - 1 - right_cols)
    text = Text()
    glyph = pad_right(_state_glyph(resolved, _step_state_name(step)), 2)
    text.append(glyph, style=_state_style(resolved, _step_state_name(step)))
    text.append(
        pad_right(truncate_cols(step.tool_name, 8), 8),
        style=_style(resolved, "code_identifier"),
    )
    text.append(" ")
    text.append(
        pad_right(truncate_cols(step.args_summary, args_cols), args_cols),
        style=_style(resolved, "fg"),
    )
    exit_text, exit_token = _exit_text(step)
    if show_exit:
        text.append(" ")
        if diff_plain and not exit_text:
            _append_diff_stats_col(text, step.diff, 9, resolved)
        else:
            text.append(pad_left(exit_text, 9), style=_style(resolved, exit_token))
    if show_lines:
        lines_text = f"{step.line_count} lines" if step.line_count is not None else ""
        text.append(" ")
        text.append(pad_left(lines_text, 9), style=_style(resolved, "muted"))
    text.append(" ")
    if narrow_diff:
        _append_diff_stats_col(text, step.diff, right_cols - 1, resolved)
    else:
        text.append(
            pad_left(format_step_duration(step.duration_s), 8),
            style=_style(resolved, "muted"),
        )
    return text


def _tail_lines(step: StepRecord, max_lines: int) -> list[str]:
    if max_lines <= 0:
        return []
    if step.output_lines:
        return list(step.output_lines[-max_lines:])
    non_empty = [
        line.rstrip() for line in step.full_output.splitlines() if line.strip()
    ]
    return non_empty[-max_lines:]


def format_step_tail(
    step: StepRecord,
    theme: ThemeLike | None = None,
    *,
    max_lines: int = 3,
    indent: int = 10,
) -> list[Text]:
    """Build live/failed output tail lines prefixed with ``│``."""
    resolved = _resolve_theme(theme)
    prefix = " " * max(0, indent) + "│ "
    muted = _style(resolved, "muted")
    if step.state is StepState.FAILED:
        lines: list[str] = []
        if step.error_reason:
            reason_lines = [
                line.rstrip() for line in step.error_reason.splitlines() if line.strip()
            ]
            lines.extend(reason_lines)
        lines.extend(_tail_lines(step, max_lines))
        seen: list[str] = []
        for line in lines:
            if line not in seen:
                seen.append(line)
        result: list[Text] = []
        for index, line in enumerate(seen[:max_lines]):
            row = Text()
            row.append(prefix, style=muted)
            token = "red" if index == 0 else "muted"
            row.append(line, style=_style(resolved, token))
            result.append(row)
        return result
    if step.state is not StepState.RUNNING:
        return []
    result = []
    for line in _tail_lines(step, max_lines):
        row = Text()
        row.append(prefix, style=muted)
        row.append(line, style=muted)
        result.append(row)
    return result


def _header_state_name(steps: Sequence[StepRecord]) -> str:
    if any(step.state is StepState.FAILED for step in steps):
        return "failed"
    if any(step.state is StepState.AWAITING for step in steps):
        return "awaiting"
    if any(step.state is StepState.RUNNING for step in steps):
        return "running"
    if steps and all(step.state is StepState.DONE for step in steps):
        return "done"
    if any(step.state is StepState.INTERRUPTED for step in steps):
        return "interrupted"
    if any(step.state is StepState.DENIED for step in steps):
        return "denied"
    return "running"


def format_activity_header(
    steps: Sequence[StepRecord],
    *,
    expanded: bool,
    width: int,
    theme: ThemeLike | None = None,
    elapsed_s: float | None = None,
) -> Text:
    """Build the collapsible activity-group header line."""
    resolved = _resolve_theme(theme)
    effective = width if width > 0 else 100
    chevron = "▾" if expanded else "▸"
    state_name = _header_state_name(steps)
    glyph = _state_glyph(resolved, state_name)
    duration_source = elapsed_s
    if duration_source is None:
        durations = [s.duration_s for s in steps if s.duration_s is not None]
        duration_source = sum(durations) if durations else None
    duration_text = format_step_duration(duration_source)
    count = len(steps)

    text = Text()
    text.append(glyph + " ", style=_state_style(resolved, state_name))
    unit = "step" if count == 1 else "steps"
    nested_calls = sum(
        s.dispatch_count
        for s in steps
        if s.tool_name == "run_code" and s.dispatch_count
    )
    nested_suffix = (
        f" · {nested_calls} {'call' if nested_calls == 1 else 'calls'}"
        if nested_calls > 0
        else ""
    )
    if effective < 100:
        main = f"{chevron} Activity · {count} {unit}{nested_suffix}"
        if duration_text and cell_len(main) + cell_len(duration_text) + 3 <= effective:
            main += f" · {duration_text}"
        text.append(main, style=_style(resolved, "fg", bold=True))
        return text

    main = f"{chevron} Activity · {count} {unit}{nested_suffix}"
    if duration_text:
        main += f" · {duration_text}"
    counts = step_counts_summary(steps)
    text.append(main, style=_style(resolved, "fg", bold=True))
    if counts:
        text.append("   " + counts, style=_style(resolved, "muted"))
    gap = effective - text.cell_len - cell_len(chevron)
    if gap >= 1:
        text.append(" " * gap)
        text.append(chevron, style=_style(resolved, "muted"))
    return text


def format_turn_divider(
    wall_time: str, width: int, theme: ThemeLike | None = None
) -> Text:
    """Build a lightweight timestamp hairline separating conversation turns."""
    resolved = _resolve_theme(theme)
    muted = _style(resolved, "muted")
    row = Text()
    if not wall_time:
        dash_count = width if width > 0 else 20
        row.append("─" * dash_count, style=muted)
        return row
    if width <= 0:
        row.append("────────── " + wall_time, style=muted)
        return row
    dash_count = width - 1 - cell_len(wall_time)
    if dash_count < 1:
        row.append(wall_time, style=muted)
        return row
    row.append("─" * dash_count + " " + wall_time, style=muted)
    return row


__all__ = [
    "StateLike",
    "ThemeLike",
    "format_activity_header",
    "format_step_duration",
    "format_step_row",
    "format_step_tail",
    "format_turn_divider",
    "pad_left",
    "pad_right",
    "truncate_cols",
]

"""Turn-centric transcript widgets: dividers, headers, thinking, activity."""

from __future__ import annotations

import contextlib
import time
from typing import Any

from rich.text import Text
from textual import events
from textual.widgets import Static

from sake.app.tui.diff_format import (
    DEFAULT_DIFF_PREVIEW_LINES,
    FULL_DIFF_LINES,
    format_diff_lines,
)
from sake.app.tui.selection_copy import has_selection
from sake.app.tui.statusbar_format import format_tokens
from sake.app.tui.step_format import (
    format_activity_header,
    format_step_duration,
    format_step_row,
    format_step_tail,
    format_turn_divider,
    truncate_cols,
)
from sake.app.tui.theme import SakeTheme, get_theme, theme_for_app
from sake.app.tui.turn_state import (
    StepRecord,
    StepState,
    TurnRecord,
    TurnState,
    interrupted_summary,
)


class _BaseView(Static):
    """Shared theme/width resolution and mount-safe refresh."""

    FOCUS_ON_CLICK = False

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(Text(), **kwargs)

    def _theme(self) -> SakeTheme:
        try:
            return theme_for_app(self.app)
        except RuntimeError:
            return get_theme()

    def _width(self) -> int:
        return self.size.width or self.region.width

    def _build(self, theme: SakeTheme, width: int) -> Text:
        raise NotImplementedError

    def _refresh(self) -> None:
        text = self._build(self._theme(), self._width())
        with contextlib.suppress(RuntimeError):
            super().update(text)

    def refresh_theme(self) -> None:
        """Rebuild cached Rich ``Text`` with the current theme's colors."""
        self._refresh()

    def on_mount(self) -> None:
        self._refresh()

    def on_resize(self, event: events.Resize) -> None:
        self._refresh()


class TurnDivider(_BaseView):
    """Lightweight timestamp hairline opening a conversation turn."""

    def __init__(self, wall_time: str = "", **kwargs: Any) -> None:
        self._wall_time = wall_time
        super().__init__(**kwargs)

    def _build(self, theme: SakeTheme, width: int) -> Text:
        return format_turn_divider(self._wall_time, width, theme)


def _step_index(turn: TurnRecord, step_index: int | None) -> int:
    if step_index is not None:
        return step_index
    for index, step in enumerate(turn.steps, start=1):
        if step.state in (StepState.RUNNING, StepState.AWAITING):
            return index
    return len(turn.steps)


class TurnHeader(_BaseView):
    """The ``✦ sake`` header line for the current turn, keyed by its state."""

    def __init__(self, turn: TurnRecord | None = None, **kwargs: Any) -> None:
        self._turn = turn
        self._elapsed_s: float | None = None
        self._step_index: int | None = None
        super().__init__(**kwargs)

    def update_turn(
        self,
        turn: TurnRecord,
        *,
        elapsed_s: float | None = None,
        step_index: int | None = None,
    ) -> None:
        """Re-render the header for ``turn`` with live progress overrides."""
        self._turn = turn
        self._elapsed_s = elapsed_s
        self._step_index = step_index
        self._refresh()

    def _build(self, theme: SakeTheme, width: int) -> Text:
        if self._turn is None:
            return Text()
        return self.build_text(
            self._turn,
            width,
            theme,
            elapsed_s=self._elapsed_s,
            step_index=self._step_index,
        )

    @staticmethod
    def build_text(
        turn: TurnRecord,
        width: int,
        theme: SakeTheme,
        *,
        elapsed_s: float | None = None,
        step_index: int | None = None,
    ) -> Text:
        """Build the header text for one turn state at ``width``."""
        text = Text()
        text.append("✦ sake", style=theme.style("agent_identity", bold=True))
        state = theme.state(turn.state.value)
        muted = theme.style("muted")
        meta = ""
        label = state.label
        if turn.state is TurnState.THINKING:
            elapsed = format_step_duration(
                elapsed_s
                if elapsed_s is not None
                else turn.thinking_duration_s or turn.duration_s
            )
            meta = f"  {elapsed}" if elapsed else ""
        elif turn.state is TurnState.RUNNING:
            index = _step_index(turn, step_index)
            total = len(turn.steps)
            if 0 < width < 100:
                text.append("  " + state.glyph, style=theme.style(state.color_token))
                text.append(f" {index}/{total}", style=muted)
                return text
            meta = f"  Step {index}/{total}" if total or step_index is not None else ""
        elif turn.state is TurnState.AWAITING:
            label = "Awaiting approval"
        elif turn.state is TurnState.DONE:
            parts: list[str] = []
            duration = format_step_duration(
                elapsed_s if elapsed_s is not None else turn.duration_s
            )
            if duration:
                parts.append(duration)
            token_parts: list[str] = []
            if turn.token_in:
                token_parts.append(f"↑{format_tokens(turn.token_in)}")
            if turn.token_out:
                token_parts.append(f"↓{format_tokens(turn.token_out)}")
            if token_parts:
                parts.append(" ".join(token_parts))
            meta = "  · " + " · ".join(parts) if parts else ""
        elif turn.state is TurnState.FAILED:
            label = "Step failed"
            meta = "  Paused — waiting for your action"
        elif turn.state is TurnState.INTERRUPTED:
            meta = "  " + interrupted_summary(turn)
        text.append(
            "  " + state.glyph + " " + label, style=theme.style(state.color_token)
        )
        if meta:
            text.append(meta, style=muted)
        return text


class ThinkingBlock(_BaseView):
    """Collapsible reasoning block with a live one-line summary while streaming."""

    can_focus = True

    def __init__(
        self, text: str = "", *, finished: bool = False, **kwargs: Any
    ) -> None:
        self._text = text
        self._finished = finished
        self._expanded = False
        self._duration_s: float | None = None
        self._started_at: float | None = time.monotonic() if text else None
        super().__init__(**kwargs)

    @property
    def expanded(self) -> bool:
        """Whether the full reasoning text is shown."""
        return self._expanded

    @property
    def text(self) -> str:
        """The accumulated reasoning text."""
        return self._text

    @property
    def finished(self) -> bool:
        """Whether reasoning has finished."""
        return self._finished

    def append_delta(self, delta: str) -> None:
        """Append streamed reasoning text and refresh the summary."""
        if self._started_at is None:
            self._started_at = time.monotonic()
        self._text += delta
        self._refresh()

    def finish(self, duration_s: float | None = None) -> None:
        """Mark reasoning finished, recording its duration."""
        self._finished = True
        if duration_s is not None:
            self._duration_s = duration_s
        elif self._duration_s is None and self._started_at is not None:
            self._duration_s = max(0.0, time.monotonic() - self._started_at)
        self._refresh()

    def toggle_expand(self) -> None:
        """Toggle between summary and full reasoning text."""
        self._expanded = not self._expanded
        self._refresh()

    def set_expanded(self, flag: bool) -> None:
        """Show the full reasoning text or only the summary."""
        self._expanded = flag
        self._refresh()

    def on_click(self, event: events.Click | None = None) -> None:
        if not has_selection(self):
            self.toggle_expand()

    def _lines(self, theme: SakeTheme, *, indent: str, leading: bool = True) -> Text:
        style = theme.style("muted", italic=True)
        out = Text()
        for index, line in enumerate(self._text.splitlines() or [""]):
            prefix = "\n" if leading or index else ""
            out.append(prefix + indent + "┆ " + line, style=style)
        return out

    def _build(self, theme: SakeTheme, width: int) -> Text:
        muted = theme.style("muted")
        if not self._finished:
            if self._expanded:
                return self._lines(theme, indent="", leading=False)
            last = ""
            for line in reversed(self._text.splitlines()):
                if line.strip():
                    last = line.strip()
                    break
            budget = width - 2 if width > 2 else 44
            text = Text()
            text.append(
                "┆ " + truncate_cols(last, budget),
                style=theme.style("muted", italic=True),
            )
            return text
        duration = format_step_duration(self._duration_s)
        label = f"Thought {duration}" if duration else "Thought"
        text = Text()
        text.append("✓ ", style=theme.style("green"))
        text.append(label, style=theme.style("fg2"))
        hint = "hide reasoning" if self._expanded else "show reasoning"
        text.append(f"   Ctrl+O {hint}", style=muted)
        if self._expanded:
            text.append_text(self._lines(theme, indent="  "))
        return text


class ActivityGroupView(_BaseView):
    """One collapsible group merging consecutive tool calls in a turn."""

    can_focus = True

    def __init__(self, steps: list[StepRecord] | None = None, **kwargs: Any) -> None:
        self._steps: list[StepRecord] = list(steps or [])
        self._expanded = True
        self._user_toggled = False
        self._full_output = False
        super().__init__(**kwargs)

    @property
    def steps(self) -> list[StepRecord]:
        """The steps rendered in this group."""
        return list(self._steps)

    @property
    def expanded(self) -> bool:
        """Whether individual step rows are shown."""
        return self._expanded

    @property
    def full_output(self) -> bool:
        """Whether full step output (up to 40 lines) replaces the tail."""
        return self._full_output

    def upsert_step(self, step: StepRecord) -> None:
        """Insert or replace a step by ``call_id``, then auto-collapse if done."""
        for index, existing in enumerate(self._steps):
            if existing.call_id == step.call_id:
                self._steps[index] = step
                break
        else:
            self._steps.append(step)
        if (
            self._steps
            and all(s.state is StepState.DONE for s in self._steps)
            and not self._user_toggled
        ):
            self._expanded = False
        self._refresh()

    def toggle_expand(self) -> None:
        """Toggle step rows, remembering the manual choice."""
        self._user_toggled = True
        self._expanded = not self._expanded
        self._refresh()

    def toggle_full_output(self) -> None:
        """Toggle full step output, expanding the group when enabling it."""
        self.set_full_output(not self._full_output)

    def set_full_output(self, flag: bool) -> None:
        """Show full step output (or restore the 2-3 line tail)."""
        self._full_output = flag
        if flag:
            self._expanded = True
        self._refresh()

    def on_click(self, event: events.Click | None = None) -> None:
        if not has_selection(self):
            self.toggle_expand()

    def _build(self, theme: SakeTheme, width: int) -> Text:
        return self.build_text(
            self._steps,
            expanded=self._expanded,
            full_output=self._full_output,
            width=width,
            theme=theme,
            collapse_done_while_running=not self._user_toggled,
        )

    @staticmethod
    def build_text(
        steps: list[StepRecord],
        *,
        expanded: bool,
        full_output: bool,
        width: int,
        theme: SakeTheme,
        collapse_done_while_running: bool = False,
    ) -> Text:
        """Build the activity header plus per-step rows and tails."""
        done_steps = [s for s in steps if s.state is StepState.DONE]
        running_steps = [s for s in steps if s.state is StepState.RUNNING]
        if (
            expanded
            and not full_output
            and collapse_done_while_running
            and running_steps
            and done_steps
        ):
            compact = Text()
            durations = [s.duration_s for s in done_steps if s.duration_s is not None]
            duration = format_step_duration(sum(durations)) if durations else ""
            compact.append("✓ ", style=theme.style("green"))
            unit = "step" if len(done_steps) == 1 else "steps"
            line = f"▸ Activity · {len(done_steps)} {unit}"
            if duration:
                line += f" · {duration}"
            compact.append(line, style=theme.style("fg", bold=True))
            for step in running_steps:
                compact.append("\n")
                compact.append_text(format_step_row(step, width, theme))
                for tail in format_step_tail(step, theme, max_lines=3):
                    compact.append("\n")
                    compact.append_text(tail)
            return compact
        text = format_activity_header(
            steps, expanded=expanded, width=width, theme=theme
        )
        if not expanded:
            return text
        for step in steps:
            text.append("\n")
            text.append_text(format_step_row(step, width, theme))
            if step.progress_lines:
                limit = len(step.progress_lines) if full_output else 6
                for line in step.progress_lines[:limit]:
                    text.append("\n          │ " + line, style=theme.style("muted"))
            if step.diff is not None:
                diff_limit = (
                    FULL_DIFF_LINES if full_output else DEFAULT_DIFF_PREVIEW_LINES
                )
                for row in format_diff_lines(
                    step.diff,
                    width=width,
                    max_lines=diff_limit,
                    theme=theme,
                    expanded_full=full_output,
                ):
                    text.append("\n")
                    text.append_text(row)
            elif full_output and step.full_output:
                for line in step.full_output.splitlines()[:40]:
                    text.append("\n          │ " + line, style=theme.style("muted"))
            elif step.state in (StepState.RUNNING, StepState.FAILED):
                for tail in format_step_tail(step, theme, max_lines=3):
                    text.append("\n")
                    text.append_text(tail)
        return text


__all__ = [
    "ActivityGroupView",
    "ThinkingBlock",
    "TurnDivider",
    "TurnHeader",
]

"""Timer-owning widgets in the motion system: ``AnimatedStatic`` and ``WaitLine``.

Theme ``$variables`` are resolved into concrete Rich colors here and never
embedded as raw ``$`` markup.
"""

import contextlib
import time
from dataclasses import replace
from typing import Any

from rich.cells import cell_len
from rich.text import Text
from textual.timer import Timer
from textual.widgets import Static

from sake.app.tui.motion.capabilities import is_motion_disabled, resolve_glyph_tier
from sake.app.tui.motion.copy import SakeMotionCopy
from sake.app.tui.motion.shinobi_data import (
    ShinobiStateSpec,
    load_shinobi_states,
    pad_glyph_slot,
)
from sake.app.tui.motion.types import (
    FrameSequence,
    MotionKind,
    ShinobiState,
    WaitLineData,
)
from sake.app.tui.theme import get_theme, theme_for_app
from sake.app.tui.turn_state import truncate_cols


class AnimatedStatic(Static):
    """Generic frame player. Owns exactly one timer; copy-agnostic.

    ``start(sequence)`` plays ``FrameSequence``. A looping sequence cycles
    forever; a finite one settles on ``final_frame`` (or its last frame) and
    stops. Frames are ``Text`` — never Rich-markup strings.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._seq: FrameSequence | None = None
        self._idx = 0
        self._timer: Timer | None = None

    def start(self, sequence: FrameSequence) -> None:
        """Play ``sequence`` from the first frame."""
        self._cancel_timer()
        self._seq = sequence
        self._idx = 0
        if sequence.frames:
            self.update(sequence.frames[0])
        self._timer = self.set_interval(sequence.interval, self._tick)

    def _tick(self) -> None:
        seq = self._seq
        if seq is None or not seq.frames:
            return
        self._idx += 1
        if self._idx >= len(seq.frames):
            if seq.loop:
                self._idx = 0
            else:
                self.stop(seq.final_frame or seq.frames[-1])
                return
        self.update(seq.frames[self._idx])

    def stop(self, final: Text | str | None = None) -> None:
        """Stop ticking; render ``final`` if given."""
        self._cancel_timer()
        if final is not None:
            self.update(final)

    def settle(self) -> None:
        """Skip any remaining frames and jump straight to the settled final frame."""
        if self._timer is None:
            return
        seq = self._seq
        final = (
            seq.final_frame or (seq.frames[-1] if seq.frames else None)
            if seq is not None
            else None
        )
        self.stop(final)

    def _cancel_timer(self) -> None:
        if self._timer is not None:
            self._timer.stop()
            self._timer = None

    def on_unmount(self) -> None:
        self._cancel_timer()


class WaitLine(Static):
    """Single-line live waiting indicator with elapsed time and interrupt hint."""

    def __init__(
        self,
        data: WaitLineData | None = None,
        *,
        label: str | None = None,
        kind: MotionKind = "model_wait",
        copy: SakeMotionCopy | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._copy = copy or SakeMotionCopy()
        base = data or WaitLineData(primary=self._copy.primary(kind), kind=kind)
        if label is not None:
            base = replace(base, primary=label)
        self._data = base
        self._start = 0.0
        self._frame_idx = 0
        self._timer: Timer | None = None
        self._clear_timer: Timer | None = None
        self._return_timer: Timer | None = None
        self._oneshot_gen = 0
        self._interval_s: float | None = None
        self._done = False
        self._transient = False
        self._oneshot_settled = False
        self._last_text: Text | None = None

    @property
    def shinobi_state(self) -> ShinobiState:
        return self._data.resolved_shinobi_state

    @property
    def current_shinobi_state(self) -> ShinobiState:
        return self.shinobi_state

    def _spec(self) -> ShinobiStateSpec:
        return load_shinobi_states()[self._data.resolved_shinobi_state]

    def _motion_disabled(self) -> bool:
        with contextlib.suppress(RuntimeError, AttributeError):
            return is_motion_disabled(self.app)
        return is_motion_disabled()

    def on_mount(self) -> None:
        self._start = time.monotonic()
        self._arm_timer_for_current()
        self._render_active()

    def _arm_timer_for_current(self) -> None:
        spec = self._spec()
        if self._motion_disabled():
            self._cancel_timer()
            self._interval_s = spec.interval_s
            if not spec.loop:
                self._oneshot_settled = True
                self._schedule_oneshot_return()
            return
        if self._timer is not None and self._interval_s == spec.interval_s:
            return
        self._cancel_timer()
        self._interval_s = spec.interval_s
        self._timer = self.set_interval(spec.interval_s, self._tick)

    def update_data(self, data: WaitLineData) -> None:
        """Swap the waiting state (e.g. live token counts); re-render if active."""
        previous = self._data
        new_state = data.resolved_shinobi_state
        old_state = previous.resolved_shinobi_state
        same_render = (
            new_state == old_state
            and data.primary == previous.primary
            and data.kind == previous.kind
            and data.token_in == previous.token_in
            and data.token_out == previous.token_out
            and data.exit_code == previous.exit_code
        )
        if same_render:
            self._data = data
            if not self._done and data.right_summary != previous.right_summary:
                self._render_active()
            return
        self._cancel_clear_timer()
        self._cancel_return_timer()
        self._oneshot_gen += 1
        self._transient = False
        self._data = data
        if self._done:
            return
        if new_state != old_state or (
            not load_shinobi_states()[new_state].loop
            and previous.primary != data.primary
        ):
            self._frame_idx = 0
            self._oneshot_settled = False
            self._arm_timer_for_current()
        self._render_active()

    def play_transient(self, data: WaitLineData, *, duration_s: float = 2.0) -> None:
        """Play ``data`` as a short-lived result, then yield the turn-status slot."""
        self._done = False
        self._transient = True
        self._data = data
        self._frame_idx = 0
        self._oneshot_settled = False
        self._cancel_clear_timer()
        self._cancel_return_timer()
        self._oneshot_gen += 1
        self._arm_timer_for_current()
        self._render_active()
        self._arm_clear_timer(duration_s)

    def _schedule_oneshot_return(self) -> None:
        if (
            self._done
            or self._transient
            or self._data.resolved_shinobi_state not in ("save", "cmdDone", "fail")
        ):
            return
        self._cancel_return_timer()
        generation = self._oneshot_gen
        with contextlib.suppress(RuntimeError, AttributeError):
            self._return_timer = self.set_timer(
                0.6, lambda: self._return_to_think(generation)
            )

    def _return_to_think(self, generation: int) -> None:
        self._return_timer = None
        if generation != self._oneshot_gen or self._done or self._transient:
            return
        if self._data.resolved_shinobi_state not in ("save", "cmdDone", "fail"):
            return
        self.update_data(
            replace(
                self._data,
                primary="Thinking…",
                kind="model_wait",
                shinobi_state="think",
                exit_code=None,
            )
        )

    def _expire_transient(self) -> None:
        self._clear_timer = None
        self._transient = False
        self._cancel_timer()
        self._cancel_return_timer()
        if not self.is_mounted:
            return
        root: Any = getattr(self.app, "controller", None) or self.app
        if getattr(root, "_active_spinner", None) is not self:
            return
        parent: Any = self.parent
        root._active_spinner = None
        if parent is not None and parent.id == "turn-status":
            with contextlib.suppress(RuntimeError, AttributeError, LookupError):
                parent.remove_children([self])
            remaining = [child for child in parent.children if child is not self]
            if not remaining:
                parent.display = False

    def _tick(self) -> None:
        if self._done:
            return
        spec = self._spec()
        frames = spec.frames_for(resolve_glyph_tier())
        if not frames:
            return
        self._frame_idx += 1
        if spec.loop:
            self._frame_idx %= len(frames)
        elif self._frame_idx >= len(frames):
            self._oneshot_settled = True
            self._cancel_timer()
            self._schedule_oneshot_return()
        self._render_active()

    def _elapsed(self) -> int:
        return int(time.monotonic() - self._start) if self._start else 0

    def _render_active(self) -> None:
        data = replace(self._data, elapsed_s=self._elapsed())
        text = self._build_wait_text(data)
        if text != self._last_text:
            self._last_text = text
            self.update(text, layout=False)

    def _current_glyph(self, spec: ShinobiStateSpec) -> str:
        tier = resolve_glyph_tier()
        if self._oneshot_settled or (self._motion_disabled() and not spec.loop):
            final = spec.final_for(tier)
            if final is not None:
                return final
        frames = spec.frames_for(tier)
        if not frames:
            return ""
        return frames[self._frame_idx % len(frames)]

    def _build_wait_text(self, data: WaitLineData) -> Text:
        c = self._colors()
        spec = load_shinobi_states()[data.resolved_shinobi_state]
        glyph = pad_glyph_slot(self._current_glyph(spec))
        status = data.primary or self._copy.primary(data.kind)

        metrics = [f"{data.elapsed_s}s"]
        if data.token_out is not None:
            metrics.append(f"↓ {data.token_out} tokens")
        if data.token_in is not None:
            metrics.append(f"↑ {data.token_in} tokens")
        meta = " · ".join(metrics)
        suffix = f"  ({meta})"
        width = self._line_width()
        if width > 0:
            reserved = 3 + cell_len(suffix)
            if reserved >= width:
                status = ""
            elif cell_len(status) > width - reserved:
                status = truncate_cols(status, width - reserved)

        line = Text(f"{glyph} ", style=c["glyph"])
        line.append(status, style=c["primary"])
        line.append(suffix, style=c["metrics"])
        right = data.right_summary
        if right:
            line.append_text(self._right_summary_text(right, line.plain, c["metrics"]))
        return line

    def _line_width(self) -> int:
        width = 0
        with contextlib.suppress(RuntimeError, AttributeError):
            width = int(self.content_size.width or self.size.width or 0)
        if width <= 0:
            with contextlib.suppress(RuntimeError, AttributeError):
                width = int(self.app.size.width or 0)
        return width

    def _right_summary_text(self, right: str, left_plain: str, style: str) -> Text:
        out = Text(style=style)
        width = self._line_width()
        if width <= 0:
            out.append("   " + right)
            return out
        left_len = cell_len(left_plain)
        right_len = cell_len(right)
        if left_len + 1 + right_len <= width:
            out.append(" " * (width - left_len - right_len) + right)
            return out
        remaining = width - left_len - 1
        if remaining <= 0:
            return out
        truncated = ""
        used = 0
        for char in right:
            char_width = cell_len(char)
            if used + char_width > remaining:
                break
            truncated += char
            used += char_width
        if truncated:
            out.append(" " + truncated)
        return out

    def stop(self, final: Text | str | None = None) -> None:
        """Settle on a static success line (or ``final`` if given)."""
        self._done = True
        self._transient = False
        self._cancel_timer()
        self._cancel_clear_timer()
        self._cancel_return_timer()
        if final is not None:
            self.update(final)
            return
        c = self._colors()
        elapsed = self._elapsed()
        mark = "+" if resolve_glyph_tier() == "ascii" else "✓"
        slot = pad_glyph_slot(mark)
        if self._data.kind == "model_wait" and self._data.shinobi_state is None:
            label = f"{slot} Thought for {elapsed}s"
        else:
            done = (
                self._data.primary
                if self._oneshot_settled and self._data.primary
                else (self._copy.phrase("success") or "Done")
            )
            label = f"{slot} {done} ({elapsed}s)"
        self.update(Text(label, style=c["success"]))

    def _arm_clear_timer(self, duration_s: float = 2.0) -> None:
        self._cancel_clear_timer()
        with contextlib.suppress(RuntimeError, AttributeError):
            self._clear_timer = self.set_timer(duration_s, self._expire_transient)

    def interrupt(self) -> None:
        """Settle on an orange ``Interrupted`` line, distinct from failure."""
        self._done = True
        self._transient = True
        self._cancel_timer()
        self._cancel_return_timer()
        c = self._colors()
        phrase = self._copy.phrase("cancelled") or "Interrupted"
        mark = "!" if resolve_glyph_tier() == "ascii" else "⊘"
        self.update(
            Text(
                f"{pad_glyph_slot(mark)} {phrase} ({self._elapsed()}s)",
                style=c["warning"],
            )
        )
        self._arm_clear_timer()

    def fail(self, detail: str | None = None) -> None:
        """Play the ``fail`` oneshot and settle on its final mark."""
        phrase = self._copy.phrase("error") or "Failed"
        suffix = f": {detail}" if detail else ""
        self._done = False
        self._transient = True
        self._cancel_return_timer()
        self._cancel_clear_timer()
        self._oneshot_gen += 1
        self._frame_idx = 0
        self._oneshot_settled = False
        self._data = replace(
            self._data,
            primary=f"{phrase}{suffix}",
            kind="error",
            shinobi_state="fail",
        )
        if self._motion_disabled():
            self._oneshot_settled = True
            self._cancel_timer()
            self._render_active()
            self._done = True
            self._arm_clear_timer()
            return
        self._arm_timer_for_current()
        self._render_active()
        self._arm_clear_timer()

    def _cancel_timer(self) -> None:
        if self._timer is not None:
            self._timer.stop()
            self._timer = None

    def _cancel_clear_timer(self) -> None:
        if self._clear_timer is not None:
            self._clear_timer.stop()
            self._clear_timer = None

    def _cancel_return_timer(self) -> None:
        if self._return_timer is not None:
            self._return_timer.stop()
            self._return_timer = None

    def on_unmount(self) -> None:
        self._cancel_timer()
        self._cancel_clear_timer()
        self._cancel_return_timer()

    def _colors(self) -> dict[str, str]:
        """Resolve theme roles into concrete Rich styles, honoring NO_COLOR."""
        try:
            theme = theme_for_app(self.app)
        except (RuntimeError, AttributeError, LookupError):
            theme = get_theme()
        spec = self._spec()
        glyph_style = theme.get(spec.color_role)
        return {
            "primary": "",
            "glyph": glyph_style,
            "phrase": glyph_style,
            "metrics": "dim",
            "success": theme.get("green"),
            "error": theme.get("red"),
            "warning": theme.get("orange"),
        }


__all__ = ["AnimatedStatic", "WaitLine"]

"""Timer-owning widgets in the motion system: ``AnimatedStatic`` and ``WaitLine``.

Theme ``$variables`` are resolved into concrete Rich colors here and never
embedded as raw ``$`` markup.
"""

import time
from dataclasses import replace
from typing import Any

from rich.text import Text
from textual.timer import Timer
from textual.widgets import Static

from sake.app.tui.motion.copy import SakeMotionCopy
from sake.app.tui.motion.prefs import motion_disabled
from sake.app.tui.motion.types import FrameSequence, MotionKind, WaitLineData
from sake.app.tui.theme import theme_for_app

_TICK_S = 0.12
_STILL_TICK_S = 1.0
# Blank cells between sheen passes, so the line rests before the next sweep.
_SHEEN_GAP = 10


def _append_sheen(
    line: Text, label: str, frame_index: int, tiers: tuple[str, str, str]
) -> None:
    """Append ``label`` with a highlight ``(base, near, peak)`` sweeping across it."""
    base, near, peak = tiers
    center = frame_index % (len(label) + _SHEEN_GAP)
    for index, char in enumerate(label):
        distance = abs(index - center)
        line.append(
            char, style=peak if distance == 0 else near if distance <= 2 else base
        )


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
        self._done = False
        self._still = False
        self._last_text: Text | None = None

    def on_mount(self) -> None:
        self._start = time.monotonic()
        self._still = motion_disabled()
        self._render_active()
        self._timer = self.set_interval(
            _STILL_TICK_S if self._still else _TICK_S, self._tick
        )

    def update_data(self, data: WaitLineData) -> None:
        """Swap the waiting state (e.g. live token counts); re-render if active."""
        self._data = data
        if not self._done:
            self._render_active()

    def _tick(self) -> None:
        if self._done:
            return
        if not self._still:
            self._frame_idx += 1
        self._render_active()

    def _elapsed(self) -> int:
        return int(time.monotonic() - self._start)

    def _render_active(self) -> None:
        data = replace(self._data, elapsed_s=self._elapsed())
        text = self._build_wait_text(data)
        if text != self._last_text:
            self._last_text = text
            self.update(text, layout=False)

    def _build_wait_text(self, data: WaitLineData) -> Text:
        c = self._colors()
        glyph = self._copy.wave(data.kind, self._frame_idx)
        status = data.primary or self._copy.primary(data.kind)

        metrics = [f"{data.elapsed_s}s"]
        if data.token_out is not None:
            metrics.append(f"↓ {data.token_out} tokens")
        if data.token_in is not None:
            metrics.append(f"↑ {data.token_in} tokens")
        meta = " · ".join(metrics)

        line = Text(f"{glyph} ", style=c["glyph"])
        theme = theme_for_app(self.app)
        if self._still or theme.no_color or data.kind == "approval":
            line.append(status, style=c["primary"])
        else:
            tiers = (
                theme.get("fg2"),
                theme.get("fg"),
                theme.style("yellow", bold=True),
            )
            _append_sheen(line, status, self._frame_idx, tiers)
        line.append(f"  ({meta})", style=c["metrics"])
        return line

    def stop(self, final: Text | str | None = None) -> None:
        """Settle on a static success line (or ``final`` if given)."""
        self._done = True
        self._cancel_timer()
        if final is not None:
            self.update(final)
            return
        c = self._colors()
        elapsed = self._elapsed()
        if self._data.kind == "model_wait":
            label = f"✓ Thought for {elapsed}s"
        else:
            done = self._copy.phrase("success") or "Done"
            label = f"✓ {done} ({elapsed}s)"
        self.update(Text(label, style=c["success"]))

    def interrupt(self) -> None:
        """Settle on ``✗ Interrupted (Ns)``."""
        self._done = True
        self._cancel_timer()
        c = self._colors()
        phrase = self._copy.phrase("cancelled") or "Interrupted"
        self.update(Text(f"✗ {phrase} ({self._elapsed()}s)", style=c["error"]))

    def fail(self, detail: str | None = None) -> None:
        """Settle on ``✗ Failed (Ns)``."""
        self._done = True
        self._cancel_timer()
        c = self._colors()
        phrase = self._copy.phrase("error") or "Failed"
        suffix = f": {detail}" if detail else ""
        self.update(Text(f"✗ {phrase}{suffix} ({self._elapsed()}s)", style=c["error"]))

    def _cancel_timer(self) -> None:
        if self._timer is not None:
            self._timer.stop()
            self._timer = None

    def on_unmount(self) -> None:
        self._cancel_timer()

    def _colors(self) -> dict[str, str]:
        """Resolve theme variables into concrete Rich styles (see StatusBar).

        Only the accent/status keys are pulled from the theme — they resolve to
        hex colors Rich can parse. ``text``/``text-muted`` are skipped because
        Textual expresses them as ``auto NN%``, which Rich cannot parse; the
        truth line and metrics use plain terminal defaults instead.
        """
        v = getattr(self.app, "theme_variables", {})
        return {
            "primary": "",
            "glyph": v.get("text-warning", "yellow"),
            "phrase": v.get("text-accent", "yellow"),
            "metrics": "dim",
            "success": v.get("text-success", "green"),
            "error": v.get("text-error", "red"),
        }


__all__ = ["AnimatedStatic", "WaitLine"]

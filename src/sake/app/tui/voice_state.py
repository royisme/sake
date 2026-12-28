"""Voice-input phases as the footer shows them; recording itself lives elsewhere."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Literal

from rich.text import Text

from sake.app.tui.theme import SakeTheme

VoicePhase = Literal[
    "idle", "recording", "transcribing", "revising", "writing", "error"
]

_BARS = "▁▂▃▄▅▆▇█"
_METER_CELLS = 12
_LABELS: dict[str, tuple[str, str]] = {
    "recording": ("● Recording", "red"),
    "transcribing": ("◌ Transcribing…", "yellow"),
    "revising": ("✎ Polishing…", "teal"),
    "writing": ("✎ Writing the article…", "teal"),
    "error": ("✗ Voice input failed", "red"),
}


@dataclass
class VoiceState:
    """Current voice phase plus a short history of input levels."""

    phase: VoicePhase = "idle"
    elapsed: float = 0.0
    message: str = ""
    levels: deque[float] = field(default_factory=lambda: deque(maxlen=_METER_CELLS))

    def update(
        self, phase: VoicePhase, *, level: float, elapsed: float, message: str
    ) -> None:
        """Move to ``phase`` and record the newest input level."""
        if phase != "recording" or self.phase != "recording":
            self.levels.clear()
        self.phase, self.elapsed, self.message = phase, elapsed, message
        if phase == "recording":
            self.levels.append(min(1.0, max(0.0, level)))

    @property
    def active(self) -> bool:
        """Whether the footer should show voice state instead of key hints."""
        return self.phase != "idle"

    def text(self, theme: SakeTheme) -> Text:
        """Render the phase, clock, level meter, and message on one line."""
        label, color = _LABELS.get(self.phase, ("", "muted"))
        out = Text()
        out.append(label, style=theme.style(color, bold=not theme.no_color))
        if self.phase == "recording":
            seconds = max(0, int(self.elapsed))
            out.append(f" {seconds // 60}:{seconds % 60:02d} ", style=theme.get("fg"))
            meter = "".join(
                _BARS[round(level * (len(_BARS) - 1))] for level in self.levels
            )
            out.append(meter.rjust(_METER_CELLS, _BARS[0]), style=theme.get(color))
        if self.message:
            out.append(f"  {self.message}", style=theme.get("muted"))
        return out


__all__ = ["VoicePhase", "VoiceState"]

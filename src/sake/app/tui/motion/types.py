"""Pure data model for the TUI motion system. No Textual imports.

``FrameSequence`` drives the generic frame player (welcome ritual); ``WaitLineData``
drives the two-line waiting block. They stay separate so welcome animation never
carries tool/token fields and the waiting line never carries frame lists.
"""

from dataclasses import dataclass
from typing import Literal

from rich.text import Text

MotionKind = Literal[
    "idle",
    "model_wait",
    "model_stream",
    "tool_wait",
    "bash",
    "read",
    "write",
    "edit",
    "approval",
    "success",
    "error",
    "cancelled",
]


@dataclass(frozen=True)
class FrameSequence:
    """A finite or looping list of pre-styled ``Text`` frames for AnimatedStatic."""

    frames: tuple[Text, ...]
    interval: float = 0.12
    loop: bool = True
    final_frame: Text | None = None


@dataclass(frozen=True)
class WaitLineData:
    """State for the two-line waiting block (truth line + motion line)."""

    primary: str
    kind: MotionKind
    elapsed_s: int = 0
    token_in: int | None = None
    token_out: int | None = None
    detail: str | None = None


__all__ = ["FrameSequence", "MotionKind", "WaitLineData"]

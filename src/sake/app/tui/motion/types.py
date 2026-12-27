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

ShinobiState = Literal[
    "think",
    "generate",
    "run",
    "read",
    "batch",
    "terminal",
    "wait",
    "save",
    "cmdDone",
    "success",
    "fail",
    "rollback",
]

_KIND_TO_SHINOBI: dict[MotionKind, ShinobiState] = {
    "idle": "think",
    "model_wait": "think",
    "model_stream": "generate",
    "tool_wait": "run",
    "bash": "run",
    "read": "read",
    "write": "run",
    "edit": "run",
    "approval": "wait",
    "success": "success",
    "error": "fail",
    "cancelled": "fail",
}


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
    shinobi_state: ShinobiState | None = None
    right_summary: str | None = None
    exit_code: int | None = None

    @property
    def resolved_shinobi_state(self) -> ShinobiState:
        """Shinobi state for this data, derived from ``kind`` when unset."""
        if self.shinobi_state is not None:
            return self.shinobi_state
        return _KIND_TO_SHINOBI[self.kind]


def resolve_shinobi_state(data: WaitLineData) -> ShinobiState:
    """Return the effective shinobi state for ``data``."""
    return data.resolved_shinobi_state


__all__ = [
    "FrameSequence",
    "MotionKind",
    "ShinobiState",
    "WaitLineData",
    "resolve_shinobi_state",
]

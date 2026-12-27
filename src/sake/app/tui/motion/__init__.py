"""Internal motion layer: centralized timers and sake-flavored waiting copy.

App code constructs data and mounts widgets; timers and wording live here.
See ``docs/design/tui-motion-system.md``.
"""

from sake.app.tui.motion.copy import WAVE_CYCLE, SakeMotionCopy
from sake.app.tui.motion.types import FrameSequence, MotionKind, WaitLineData
from sake.app.tui.motion.welcome import pour_frames, pour_sequence
from sake.app.tui.motion.widgets import AnimatedStatic, WaitLine

__all__ = [
    "WAVE_CYCLE",
    "AnimatedStatic",
    "FrameSequence",
    "MotionKind",
    "SakeMotionCopy",
    "WaitLine",
    "WaitLineData",
    "pour_frames",
    "pour_sequence",
]

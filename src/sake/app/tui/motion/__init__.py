"""Internal motion layer: centralized timers and sake-flavored waiting copy.

App code constructs data and mounts widgets; timers and wording live here.
See ``docs/design/tui-motion-system.md``.
"""

from sake.app.motion.env import motion_disabled
from sake.app.motion.reveal import RevealBuffer, RevealConfig
from sake.app.tui.motion.capabilities import (
    GlyphTier,
    is_motion_disabled,
    resolve_glyph_tier,
)
from sake.app.tui.motion.copy import GLYPH_CYCLE, SakeMotionCopy
from sake.app.tui.motion.shinobi_data import (
    SHINOBI_STATE_NAMES,
    ShinobiStateSpec,
    get_shinobi_state,
    load_shinobi_states,
    pad_glyph_slot,
    shinobi_states,
)
from sake.app.tui.motion.types import (
    FrameSequence,
    MotionKind,
    ShinobiState,
    WaitLineData,
    resolve_shinobi_state,
)
from sake.app.tui.motion.welcome import pour_frames, pour_sequence
from sake.app.tui.motion.widgets import AnimatedStatic, WaitLine

__all__ = [
    "GLYPH_CYCLE",
    "SHINOBI_STATE_NAMES",
    "AnimatedStatic",
    "FrameSequence",
    "GlyphTier",
    "MotionKind",
    "RevealBuffer",
    "RevealConfig",
    "SakeMotionCopy",
    "ShinobiState",
    "ShinobiStateSpec",
    "WaitLine",
    "WaitLineData",
    "get_shinobi_state",
    "is_motion_disabled",
    "load_shinobi_states",
    "motion_disabled",
    "pad_glyph_slot",
    "pour_frames",
    "pour_sequence",
    "resolve_glyph_tier",
    "resolve_shinobi_state",
    "shinobi_states",
]

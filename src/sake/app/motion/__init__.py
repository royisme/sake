"""Shared pure motion primitives for the TUI and inline frontends.

Textual-free by design: ``sake.app.inline`` may import this package, while
``sake.app.tui`` must never be imported from inline (see
``tests/test_architecture_boundaries.py``). Timer-owning widgets stay in
``sake.app.tui.motion``; see ``docs/design/tui-motion-system.md``.
"""

from sake.app.motion.env import motion_disabled
from sake.app.motion.reveal import RevealBuffer, RevealConfig

__all__ = [
    "RevealBuffer",
    "RevealConfig",
    "motion_disabled",
]

"""Key sequences that Textual misreads, taught to its input parser."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, cast

from textual import _ansi_sequences

# Ask xterm-style terminals to report modified keys such as Shift+Enter. tmux
# needs this request, because it ignores the Kitty protocol Textual asks for.
ENABLE_MODIFIED_KEYS = "\x1b[>4;1m"
RESET_MODIFIED_KEYS = "\x1b[>4m"


class _Key(StrEnum):
    ALT_ENTER = "alt+enter"
    ALT_BACKSPACE = "alt+backspace"


_SEQUENCES = {
    # Option+Enter, and Shift+Enter in editors set up by Claude Code. Textual
    # drops the Alt and reports a plain Enter, which would send the prompt.
    "\x1b\r": _Key.ALT_ENTER,
    "\x1b\n": _Key.ALT_ENTER,
    # Textual reports Option+Delete as Ctrl+W, which deletes more.
    "\x1b\x7f": _Key.ALT_BACKSPACE,
}


def install_key_sequences() -> None:
    """Register the sequences above; safe to call more than once."""
    table = cast("dict[str, Any]", _ansi_sequences.ANSI_SEQUENCES_KEYS)
    for sequence, key in _SEQUENCES.items():
        table[sequence] = (key,)


__all__ = ["ENABLE_MODIFIED_KEYS", "RESET_MODIFIED_KEYS", "install_key_sequences"]

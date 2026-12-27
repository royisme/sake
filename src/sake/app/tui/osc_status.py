"""OSC 7501 status and OSC 0 terminal title reporters."""

from __future__ import annotations

import os
import re
import sys
from typing import Any, TextIO

_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]+")
_WHITESPACE_RE = re.compile(r"\s+")
_MAX_TITLE_LEN = 32


def format_osc_7501(turn_state: str, *, blocked_kind: str = "permission") -> str:
    """Format an OSC 7501 state sequence for herdr-core integration."""
    if turn_state in ("thinking", "running"):
        return "\x1b]7501;state=working\x07"
    if turn_state == "awaiting":
        return f"\x1b]7501;state=blocked:kind={blocked_kind}\x07"
    if turn_state in ("done", "interrupted"):
        return "\x1b]7501;state=done\x07"
    if turn_state == "failed":
        return "\x1b]7501;state=error\x07"
    return "\x1b]7501;state=idle\x07"


def sanitize_terminal_title(text: str) -> str:
    """Strip control characters and collapse whitespace in terminal title text."""
    cleaned = _CONTROL_CHAR_RE.sub(" ", text)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def format_osc_0(title: str | None) -> str:
    """Format an OSC 0 title sequence (empty title clears it)."""
    if not title:
        return "\x1b]0;\x07"
    cleaned = sanitize_terminal_title(title)
    return f"\x1b]0;{cleaned}\x07" if cleaned else "\x1b]0;\x07"


def build_terminal_title(
    project: str,
    *,
    session_title: str | None = None,
    turn_state: str = "idle",
) -> str:
    """Build the terminal title ``{glyph} sake · {project}{title_part}``."""
    prefix = ""
    if turn_state in ("thinking", "running"):
        prefix = "● "
    elif turn_state == "awaiting":
        prefix = "◆ "
    clean_project = sanitize_terminal_title(project) or "sake"
    clean_session = sanitize_terminal_title(session_title or "")
    if len(clean_session) > _MAX_TITLE_LEN:
        clean_session = clean_session[: _MAX_TITLE_LEN - 1].rstrip() + "…"
    title_part = f" · {clean_session}" if clean_session else ""
    return f"{prefix}sake · {clean_project}{title_part}"


def _write_osc_sequence(
    seq: str,
    *,
    stream: TextIO | None = None,
    driver: Any = None,
) -> bool:
    if stream is not None:
        target: Any = stream
    elif driver is not None and type(driver).__name__ == "HeadlessDriver":
        return False
    elif (
        driver is not None
        and callable(getattr(driver, "write", None))
        and callable(getattr(driver, "flush", None))
    ):
        target = driver
    else:
        stdout = sys.__stdout__
        if stdout is None or not stdout.isatty():
            return False
        target = stdout
    try:
        target.write(seq)
        target.flush()
    except OSError:
        return False
    return True


class OscStatusReporter:
    """Emit deduplicated OSC 7501 status sequences when running under hc."""

    def __init__(self) -> None:
        self._last_seq: str | None = None

    def emit(
        self,
        turn_state: str,
        *,
        blocked_kind: str = "permission",
        stream: TextIO | None = None,
        driver: Any = None,
    ) -> bool:
        seq = format_osc_7501(turn_state, blocked_kind=blocked_kind)
        if seq == self._last_seq:
            return False
        if stream is None and not os.environ.get("HC_TERMINAL_ID"):
            return False
        if not _write_osc_sequence(seq, stream=stream, driver=driver):
            return False
        self._last_seq = seq
        return True

    def reset(self) -> None:
        self._last_seq = None


class OscTitleReporter:
    """Emit deduplicated OSC 0 terminal title sequences independent of hc."""

    def __init__(self) -> None:
        self._last_seq: str | None = None

    def emit(
        self,
        title: str | None,
        *,
        stream: TextIO | None = None,
        driver: Any = None,
    ) -> bool:
        seq = format_osc_0(title)
        if seq == self._last_seq:
            return False
        if not _write_osc_sequence(seq, stream=stream, driver=driver):
            return False
        self._last_seq = seq
        return True

    def clear(self, *, stream: TextIO | None = None, driver: Any = None) -> bool:
        return self.emit(None, stream=stream, driver=driver)

    def reset(self) -> None:
        self._last_seq = None


def _title_reporter(root: Any) -> OscTitleReporter:
    reporter = getattr(root, "_osc_title", None)
    if not isinstance(reporter, OscTitleReporter):
        reporter = OscTitleReporter()
        root._osc_title = reporter
    return reporter


def emit_terminal_title(
    app: Any,
    title: str | None,
    *,
    stream: TextIO | None = None,
) -> bool:
    """Emit an OSC 0 terminal title for ``app`` with deduplication."""
    root = getattr(app, "app", app)
    driver = getattr(root, "_driver", None)
    return _title_reporter(root).emit(title, stream=stream, driver=driver)


def clear_terminal_title(app: Any, *, stream: TextIO | None = None) -> bool:
    """Clear the OSC 0 terminal title for ``app``."""
    root = getattr(app, "app", app)
    driver = getattr(root, "_driver", None)
    return _title_reporter(root).clear(stream=stream, driver=driver)


__all__ = [
    "OscStatusReporter",
    "OscTitleReporter",
    "build_terminal_title",
    "clear_terminal_title",
    "emit_terminal_title",
    "format_osc_0",
    "format_osc_7501",
    "sanitize_terminal_title",
]

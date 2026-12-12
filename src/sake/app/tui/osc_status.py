"""OSC 7501 terminal status reporter for herdr-core (hc) integration."""

import os
import sys
from typing import Any, TextIO


def format_osc_7501(turn_state: str, *, blocked_kind: str = "permission") -> str:
    if turn_state == "thinking" or turn_state == "running":
        return "\x1b]7501;state=working\x07"
    if turn_state == "awaiting":
        return f"\x1b]7501;state=blocked:kind={blocked_kind}\x07"
    if turn_state == "done" or turn_state == "interrupted":
        return "\x1b]7501;state=done\x07"
    if turn_state == "failed":
        return "\x1b]7501;state=error\x07"
    return "\x1b]7501;state=idle\x07"


class OscStatusReporter:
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
        if stream is not None:
            target = stream
        else:
            if not os.environ.get("HC_TERMINAL_ID"):
                return False
            if (
                driver is not None
                and type(driver).__name__ != "HeadlessDriver"
                and callable(getattr(driver, "write", None))
                and callable(getattr(driver, "flush", None))
            ):
                try:
                    driver.write(seq)
                    driver.flush()
                except OSError:
                    return False
                self._last_seq = seq
                return True
            stdout = sys.__stdout__
            if stdout is None or not stdout.isatty():
                return False
            target = stdout
        try:
            target.write(seq)
            target.flush()
        except OSError:
            return False
        self._last_seq = seq
        return True

    def reset(self) -> None:
        self._last_seq = None


__all__ = ["OscStatusReporter", "format_osc_7501"]

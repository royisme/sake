"""Tests for the OSC 7501 terminal status reporter."""

import io
import sys

from sake.app.tui.osc_status import OscStatusReporter, format_osc_7501


def test_format_idle() -> None:
    assert format_osc_7501("idle") == "\x1b]7501;state=idle\x07"


def test_format_working_states() -> None:
    assert format_osc_7501("thinking") == "\x1b]7501;state=working\x07"
    assert format_osc_7501("running") == "\x1b]7501;state=working\x07"


def test_format_awaiting_default_and_custom_kind() -> None:
    assert format_osc_7501("awaiting") == "\x1b]7501;state=blocked:kind=permission\x07"
    assert (
        format_osc_7501("awaiting", blocked_kind="question")
        == "\x1b]7501;state=blocked:kind=question\x07"
    )


def test_format_done_states() -> None:
    assert format_osc_7501("done") == "\x1b]7501;state=done\x07"
    assert format_osc_7501("interrupted") == "\x1b]7501;state=done\x07"


def test_format_failed() -> None:
    assert format_osc_7501("failed") == "\x1b]7501;state=error\x07"


def test_format_fallback_is_idle() -> None:
    assert format_osc_7501("unknown") == "\x1b]7501;state=idle\x07"
    assert format_osc_7501("") == "\x1b]7501;state=idle\x07"


def test_emit_custom_stream_writes_and_flushes() -> None:
    stream = io.StringIO()
    reporter = OscStatusReporter()
    assert reporter.emit("running", stream=stream) is True
    assert stream.getvalue() == "\x1b]7501;state=working\x07"


def test_emit_custom_stream_blocked_kind() -> None:
    stream = io.StringIO()
    reporter = OscStatusReporter()
    assert reporter.emit("awaiting", blocked_kind="question", stream=stream) is True
    assert stream.getvalue() == "\x1b]7501;state=blocked:kind=question\x07"


def test_emit_deduplicates_same_sequence() -> None:
    stream = io.StringIO()
    reporter = OscStatusReporter()
    assert reporter.emit("running", stream=stream) is True
    assert reporter.emit("thinking", stream=stream) is False
    assert stream.getvalue() == "\x1b]7501;state=working\x07"
    assert reporter.emit("done", stream=stream) is True
    assert stream.getvalue().endswith("\x1b]7501;state=done\x07")


def test_reset_allows_reemit() -> None:
    stream = io.StringIO()
    reporter = OscStatusReporter()
    assert reporter.emit("idle", stream=stream) is True
    reporter.reset()
    assert reporter.emit("idle", stream=stream) is True
    assert stream.getvalue() == "\x1b]7501;state=idle\x07" * 2


def test_emit_without_hc_terminal_id_is_gated(monkeypatch) -> None:
    monkeypatch.delenv("HC_TERMINAL_ID", raising=False)
    reporter = OscStatusReporter()
    assert reporter.emit("running") is False


def test_emit_with_empty_hc_terminal_id_is_gated(monkeypatch) -> None:
    monkeypatch.setenv("HC_TERMINAL_ID", "")
    reporter = OscStatusReporter()
    assert reporter.emit("running") is False


def test_emit_with_hc_terminal_id_but_non_tty_stdout_is_gated(monkeypatch) -> None:
    monkeypatch.setenv("HC_TERMINAL_ID", "term-1")
    original = sys.__stdout__
    fake = io.StringIO()
    try:
        sys.__stdout__ = fake  # type: ignore[assignment]
        assert sys.__stdout__ is not None
        assert not sys.__stdout__.isatty()
        reporter = OscStatusReporter()
        assert reporter.emit("running") is False
        assert fake.getvalue() == ""
    finally:
        sys.__stdout__ = original


def test_emit_with_hc_terminal_id_and_tty_stdout_writes(monkeypatch) -> None:
    monkeypatch.setenv("HC_TERMINAL_ID", "term-1")

    class FakeTty(io.StringIO):
        def isatty(self) -> bool:
            return True

    fake = FakeTty()
    original = sys.__stdout__
    try:
        sys.__stdout__ = fake  # type: ignore[assignment]
        reporter = OscStatusReporter()
        assert reporter.emit("running") is True
        assert fake.getvalue() == "\x1b]7501;state=working\x07"
    finally:
        sys.__stdout__ = original


def test_emit_oserror_returns_false_and_does_not_latch() -> None:
    class FailingStream(io.StringIO):
        def write(self, s: str) -> int:
            raise OSError("closed")

    reporter = OscStatusReporter()
    assert reporter.emit("running", stream=FailingStream()) is False
    stream = io.StringIO()
    assert reporter.emit("running", stream=stream) is True
    assert stream.getvalue() == "\x1b]7501;state=working\x07"

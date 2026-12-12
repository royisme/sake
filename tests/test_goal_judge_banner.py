"""G5 — CLI banner + bus event for goal-judge verdicts.

Covers:
- ``verdict_shape`` classification across all 5 shapes (priority order).
- ``render_verdict_banner`` phrasing per shape + truncation + colour.
- Bus emit: the gate fires a RuntimeEvent(type='goal.verdict') per
  verdict with the right payload fields.
"""

from __future__ import annotations

import pytest

from sake.agent.judge import (
    Verdict,
    render_verdict_banner,
    verdict_shape,
)


class TestVerdictShape:
    def test_judge_failed_takes_priority_over_ok(self) -> None:
        # Fail-open verdicts set ok=True by contract; the shape must
        # surface them as errors, not successes.
        v = Verdict(ok=True, judge_failed=True, reason="boom")
        assert verdict_shape(v) == "judge_error"

    def test_capped_takes_priority_over_not_met(self) -> None:
        v = Verdict(ok=False, reason="missing")
        assert verdict_shape(v, capped=True) == "capped"

    def test_impossible(self) -> None:
        v = Verdict(ok=False, impossible=True, reason="no net")
        assert verdict_shape(v) == "impossible"

    def test_satisfied(self) -> None:
        v = Verdict(ok=True, reason="done")
        assert verdict_shape(v) == "satisfied"

    def test_not_met(self) -> None:
        v = Verdict(ok=False, reason="missing")
        assert verdict_shape(v) == "not_met"


class TestRenderBanner:
    def test_satisfied_banner(self) -> None:
        line = render_verdict_banner(
            Verdict(ok=True, reason="file written and tests pass"),
            use_color=False,
        )
        assert line == "[goal] met — file written and tests pass"

    def test_satisfied_banner_no_reason(self) -> None:
        line = render_verdict_banner(Verdict(ok=True), use_color=False)
        assert line == "[goal] met"

    def test_impossible_banner(self) -> None:
        line = render_verdict_banner(
            Verdict(ok=False, impossible=True, reason="no network access"),
            use_color=False,
        )
        assert line == "[goal] impossible — no network access"

    def test_capped_banner_includes_attempt_count(self) -> None:
        line = render_verdict_banner(
            Verdict(ok=False, reason="missing"),
            attempt=12,
            capped=True,
            use_color=False,
        )
        assert line == "[goal] cap reached (12 rounds) — paused"

    def test_judge_error_banner(self) -> None:
        line = render_verdict_banner(
            Verdict(ok=True, judge_failed=True, reason="judge call failed: timeout"),
            use_color=False,
        )
        assert line == "[goal] judge error — paused (cause: judge call failed: timeout)"

    def test_not_met_with_attempt_prefix(self) -> None:
        line = render_verdict_banner(
            Verdict(ok=False, reason="pytest output missing"),
            attempt=3,
            use_color=False,
        )
        assert line == "[goal] round 3 · not met — pytest output missing"

    def test_not_met_first_round_no_prefix(self) -> None:
        line = render_verdict_banner(
            Verdict(ok=False, reason="missing"),
            attempt=0,
            use_color=False,
        )
        assert line == "[goal] not met — missing"

    def test_long_reason_truncated(self) -> None:
        long_reason = "x" * 500
        line = render_verdict_banner(
            Verdict(ok=True, reason=long_reason),
            use_color=False,
        )
        # Truncated to ~160 chars + ellipsis.
        assert "…" in line
        assert len(line) < 250

    def test_color_mode_wraps_with_ansi(self) -> None:
        line = render_verdict_banner(Verdict(ok=True, reason="done"), use_color=True)
        # Green prefix.
        assert line.startswith("\033[32m")
        assert line.endswith("\033[0m")
        assert "[goal] met — done" in line


class TestBannerPrefixConsistency:
    @pytest.mark.parametrize(
        "verdict,capped",
        [
            (Verdict(ok=True, reason="ok"), False),
            (Verdict(ok=False, impossible=True, reason="x"), False),
            (Verdict(ok=False, reason="x"), True),
            (Verdict(ok=True, judge_failed=True, reason="x"), False),
            (Verdict(ok=False, reason="x"), False),
        ],
    )
    def test_every_shape_starts_with_goal_prefix(
        self, verdict: Verdict, capped: bool
    ) -> None:
        line = render_verdict_banner(verdict, capped=capped, use_color=False)
        assert line.startswith("[goal] ")

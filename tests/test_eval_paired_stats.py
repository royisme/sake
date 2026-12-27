"""Paired arm statistics, bootstrap CIs, and pass@k/pass^k estimator guards."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from sake.eval.metrics import (
    diff_reports,
    estimate_pass_at_k,
    estimate_pass_pow_k,
    summarize_case,
)
from sake.eval.models import CaseSummary, CaseTrialResult, EvalCase, EvalReport
from sake.eval.paired_stats import TrialRow, paired_bootstrap_ci, summarize_arm


def _summary(
    case_id: str,
    *,
    group: str = "golden",
    trials: int,
    passed: int,
    cost: float,
    steps: float = 0.0,
    tool_calls: int = 0,
    tool_errors: int = 0,
) -> CaseSummary:
    return CaseSummary(
        case_id=case_id,
        group=group,  # type: ignore[arg-type]
        trials=trials,
        passed_trials=passed,
        pass_rate=passed / trials,
        avg_steps=steps,
        avg_cost_usd=cost,
        tool_calls=tool_calls,
        tool_errors=tool_errors,
        tool_error_rate=tool_errors / tool_calls if tool_calls else 0.0,
    )


def _report(run_id: str, summaries: list[CaseSummary]) -> EvalReport:
    rates = [s.pass_rate for s in summaries]
    return EvalReport(
        run_id=run_id,
        suite_name="s",
        case_summaries=summaries,
        overall_pass_rate=sum(rates) / len(rates) if rates else 0.0,
        total_cost_usd=sum(s.avg_cost_usd * s.trials for s in summaries),
    )


def _row(
    task_id: str,
    arm: str,
    passed: bool,
    *,
    cost: float | None = 0.0,
    cost_complete: bool = True,
    steps: int = 1,
    duration: float = 1.0,
    exit_reason: str = "completed",
) -> TrialRow:
    return TrialRow(
        task_id=task_id,
        arm=arm,
        passed=passed,
        cost_usd=cost,
        cost_complete=cost_complete,
        steps=steps,
        duration_s=duration,
        exit_reason=exit_reason,
    )


def test_estimate_pass_at_k_rejects_k_above_total_trials() -> None:
    with pytest.raises(ValueError):
        estimate_pass_at_k(1, 1, 5)
    with pytest.raises(ValueError):
        estimate_pass_at_k(5, 0, 7)
    assert estimate_pass_at_k(0, 0, 1) == 0.0
    assert estimate_pass_at_k(5, 0, 2) == 0.0
    assert estimate_pass_at_k(4, 2, 2) == pytest.approx(1.0 - 1 / 6)


def test_estimate_pass_pow_k_matches_analytical_values() -> None:
    assert estimate_pass_pow_k(5, 3, 2) == pytest.approx(0.3)
    assert estimate_pass_pow_k(6, 4, 3) == pytest.approx(4 / 20)
    assert estimate_pass_pow_k(5, 1, 2) == 0.0
    assert estimate_pass_pow_k(4, 4, 2) == 1.0
    assert estimate_pass_pow_k(3, 3, 3) == 1.0
    assert estimate_pass_pow_k(0, 0, 1) == 0.0


def test_estimate_pass_pow_k_rejects_k_above_total_trials() -> None:
    with pytest.raises(ValueError):
        estimate_pass_pow_k(2, 2, 3)


@pytest.mark.parametrize("estimator", [estimate_pass_at_k, estimate_pass_pow_k])
def test_estimators_reject_passed_outside_total(estimator) -> None:
    for total, passed in ((2, 3), (2, -1), (0, 1)):
        with pytest.raises(ValueError):
            estimator(total, passed, 1)
    assert estimator(0, 0, 1) == 0.0


def test_summarize_case_omits_k_above_trial_count() -> None:
    case = EvalCase(id="c1", group="golden", prompt="p", k=3)
    trials = [
        CaseTrialResult(case_id="c1", trial_index=i, passed=True, steps=1, cost_usd=0.1)
        for i in range(2)
    ]
    assert set(summarize_case(case, trials, k_values=(1, 3)).pass_at_k) == {"1"}
    assert summarize_case(case, [], k_values=(1,)).pass_at_k == {}


def test_diff_reports_uses_matched_cohort_when_case_sets_differ() -> None:
    base = _report(
        "base",
        [
            _summary("a", trials=2, passed=2, cost=0.10),
            _summary("b", group="holdout", trials=2, passed=2, cost=0.10),
            _summary("only-base", trials=10, passed=0, cost=9.0),
        ],
    )
    cand = _report(
        "cand",
        [
            _summary("a", trials=4, passed=2, cost=0.20),
            _summary("b", group="holdout", trials=4, passed=2, cost=0.20),
            _summary("only-cand", trials=10, passed=10, cost=9.0),
        ],
    )
    diff = diff_reports(base, cand)
    assert set(diff.per_case_delta) == {"a", "b"}
    assert diff.pass_rate_delta == pytest.approx(-0.5)
    assert diff.cost_ratio == pytest.approx(2.0)
    assert diff.golden_regressions == ["a"]
    assert diff.holdout_regressions == ["b"]


def test_diff_reports_uses_per_case_cost_when_trial_counts_differ() -> None:
    base = _report("base", [_summary("a", trials=2, passed=2, cost=0.10)])
    cand = _report("cand", [_summary("a", trials=8, passed=8, cost=0.05)])
    diff = diff_reports(base, cand)
    assert diff.cost_ratio == pytest.approx(0.5)
    assert diff.pass_rate_delta == pytest.approx(0.0)


def test_diff_reports_identical_cohort_keeps_report_totals() -> None:
    summaries = [
        _summary("a", trials=2, passed=2, cost=0.0),
        _summary("b", group="holdout", trials=2, passed=2, cost=0.0),
    ]
    base = _report("base", summaries).model_copy(update={"total_cost_usd": 0.01})
    cand = _report("cand", summaries).model_copy(update={"total_cost_usd": 0.02})
    diff = diff_reports(base, cand)
    assert diff.cost_ratio == pytest.approx(2.0)
    assert diff.pass_rate_delta == pytest.approx(0.0)


def test_diff_reports_weights_matched_metrics_and_ignores_unmatched_case() -> None:
    base = _report(
        "base",
        [
            _summary("a", trials=9, passed=9, cost=1.0, steps=2, tool_calls=9),
            _summary("b", trials=1, passed=1, cost=1.0, steps=20, tool_calls=1),
        ],
    )
    matched_cand = _report(
        "cand",
        [
            _summary(
                "a",
                trials=9,
                passed=9,
                cost=1.2,
                steps=4,
                tool_calls=9,
                tool_errors=9,
            ),
            _summary("b", trials=1, passed=1, cost=1.0, steps=20, tool_calls=1),
        ],
    )
    cand = _report(
        "cand",
        [
            *matched_cand.case_summaries,
            _summary(
                "only-cand",
                trials=1,
                passed=0,
                cost=1.0,
                steps=100,
                tool_calls=1,
                tool_errors=1,
            ),
        ],
    )
    diff = diff_reports(base, cand)
    assert diff.n_matched_cases == 2
    assert diff.cost_ratio == pytest.approx(11.8 / 10.0)
    assert diff.cost_ratio == pytest.approx(diff_reports(base, matched_cand).cost_ratio)
    assert diff.avg_steps_ratio == pytest.approx(5.6 / 3.8)
    assert diff.tool_error_rate_delta == pytest.approx(0.9)
    assert diff.pass_rate_delta == pytest.approx(0.0)


def test_diff_reports_pass_rate_delta_is_case_equal_and_unmatched_invariant() -> None:
    base = _report(
        "base",
        [
            _summary("a", trials=9, passed=9, cost=1.0),
            _summary("b", group="holdout", trials=4, passed=0, cost=1.0),
        ],
    )
    matched_cand = _report(
        "cand",
        [
            _summary("a", trials=9, passed=0, cost=1.2),
            _summary("b", group="holdout", trials=4, passed=2, cost=1.0),
        ],
    )
    cand = _report(
        "cand",
        [
            *matched_cand.case_summaries,
            _summary("only-cand", trials=100, passed=100, cost=1.0),
        ],
    )
    diff = diff_reports(base, cand)
    assert diff.pass_rate_delta == pytest.approx(-0.25)
    assert diff.pass_rate_delta == pytest.approx(
        diff_reports(base, matched_cand).pass_rate_delta
    )


def test_diff_reports_empty_intersection_surfaces_unavailable_metrics() -> None:
    base = _report("base", [_summary("a", trials=2, passed=2, cost=1.0)])
    cand = _report("cand", [_summary("b", trials=2, passed=0, cost=2.0)])
    diff = diff_reports(base, cand)
    assert diff.n_matched_cases == 0
    assert diff.pass_rate_delta is None
    assert diff.avg_steps_ratio is None
    assert diff.cost_ratio is None
    assert diff.tool_error_rate_delta is None
    assert diff.per_case_delta == {}


def test_compare_script_prints_matched_operands_consistent_with_diff(
    tmp_path: Path,
) -> None:
    base = _report(
        "base",
        [
            _summary("a", trials=9, passed=9, cost=1.0, steps=2, tool_calls=9),
            _summary("b", trials=1, passed=0, cost=1.0, steps=20),
        ],
    )
    cand = _report(
        "cand",
        [
            _summary(
                "a",
                trials=9,
                passed=0,
                cost=1.2,
                steps=4,
                tool_calls=9,
                tool_errors=9,
            ),
            _summary("b", trials=1, passed=1, cost=1.0, steps=20),
            _summary(
                "only-cand",
                trials=1,
                passed=0,
                cost=1.0,
                steps=100,
                tool_calls=1,
                tool_errors=1,
            ),
        ],
    )
    base_path = tmp_path / "base.json"
    cand_path = tmp_path / "cand.json"
    base_path.write_text(base.model_dump_json(), encoding="utf-8")
    cand_path.write_text(cand.model_dump_json(), encoding="utf-8")
    script = Path(__file__).resolve().parents[1] / "scripts" / "prompt-opt-ab"
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(
            [str(script.parents[1] / "src"), os.environ.get("PYTHONPATH", "")]
        ),
    }
    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "compare",
            str(base_path),
            str(cand_path),
            "--suite",
            str(tmp_path / "missing-suite.json"),
        ],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    matched = result.stdout.split("## Matched Comparison (n=2)", 1)[1].split("\n- ", 1)[
        0
    ]
    assert "| Pass rate | 50.0% | 50.0% | +0.0% |" in matched
    assert "| Avg steps | 3.80 | 5.60 | 1.47x |" in matched
    assert "| Avg cost (USD) | $1.0000 | $1.1800 | 1.18x |" in matched
    assert "| Tool error rate | 0.0% | 100.0% | +100.0% |" in matched


def test_summarize_arm_aggregates_trials() -> None:
    rows = [
        _row("t1", "base", True, cost=0.10, steps=2, duration=1.0),
        _row("t1", "base", False, cost=0.20, steps=4, duration=3.0),
        _row(
            "t2", "base", True, cost=0.30, steps=6, duration=5.0, exit_reason="timeout"
        ),
    ]
    summary = summarize_arm(rows, arm="base", k_values=(1, 2, 3))
    assert summary.arm == "base"
    assert summary.n_tasks == 2
    assert summary.n_trials == 3
    assert summary.pass_rate == pytest.approx(2 / 3)
    assert set(summary.pass_at_k) == {"1", "2"}
    assert summary.pass_at_k["1"] == pytest.approx(0.75)
    assert summary.pass_at_k["2"] == pytest.approx(1.0)
    assert summary.pass_pow_k["1"] == pytest.approx(0.75)
    assert summary.pass_pow_k["2"] == 0.0
    assert summary.mean_cost_usd == pytest.approx(0.2)
    assert summary.median_cost_usd == pytest.approx(0.2)
    assert summary.p90_cost_usd == pytest.approx(0.3)
    assert summary.cost_per_solved_task == pytest.approx(0.3)
    assert summary.cost_complete_ratio == 1.0
    assert summary.mean_steps == pytest.approx(4.0)
    assert summary.mean_duration_s == pytest.approx(3.0)
    assert summary.exit_reasons == {"completed": 2, "timeout": 1}


def test_summarize_arm_hides_cost_stats_when_any_trial_cost_is_incomplete() -> None:
    missing = summarize_arm(
        [_row("t1", "base", True, cost=0.1), _row("t2", "base", False, cost=None)],
        arm="base",
    )
    assert missing.cost_complete_ratio == pytest.approx(0.5)
    assert missing.mean_cost_usd is None
    assert missing.median_cost_usd is None
    assert missing.p90_cost_usd is None
    assert missing.cost_per_solved_task is None

    flagged = summarize_arm(
        [_row("t1", "base", True, cost=0.1, cost_complete=False)], arm="base"
    )
    assert flagged.cost_complete_ratio == 0.0
    assert flagged.mean_cost_usd is None


def test_summarize_arm_ignores_other_arms_and_handles_empty_rows() -> None:
    rows = [_row("t1", "base", True), _row("t1", "cand", False)]
    assert summarize_arm(rows, arm="base").n_trials == 1

    empty = summarize_arm([], arm="base")
    assert empty.n_tasks == 0
    assert empty.n_trials == 0
    assert empty.pass_rate == 0.0
    assert empty.cost_complete_ratio == 1.0
    assert empty.mean_cost_usd is None
    assert empty.exit_reasons == {}


def test_paired_bootstrap_ci_detects_consistent_pass_rate_drop() -> None:
    base = [_row(f"t{i}", "base", True) for i in range(10)]
    cand = [_row(f"t{i}", "cand", False) for i in range(10)]
    result = paired_bootstrap_ci(base, cand, metric="pass_rate", n_resamples=500)
    assert result.metric == "pass_rate"
    assert result.n_paired_tasks == 10
    assert result.n_unmatched_baseline == 0
    assert result.n_unmatched_candidate == 0
    assert result.baseline_mean == 1.0
    assert result.candidate_mean == 0.0
    assert result.mean_delta == -1.0
    assert result.ci_low == -1.0
    assert result.ci_high == -1.0
    assert result.discordant_losses == 10
    assert result.discordant_wins == 0
    assert result.alpha == 0.05
    assert result.n_resamples == 500


def test_paired_bootstrap_ci_is_deterministic_for_a_seed() -> None:
    base = [_row(f"t{i}", "base", i % 2 == 0, cost=0.1 * i) for i in range(8)]
    cand = [_row(f"t{i}", "cand", i % 3 == 0, cost=0.2 * i) for i in range(8)]
    first = paired_bootstrap_ci(base, cand, n_resamples=400, seed=42)
    second = paired_bootstrap_ci(base, cand, n_resamples=400, seed=42)
    assert first == second
    assert first.ci_low <= first.ci_high


def test_paired_bootstrap_ci_counts_unmatched_tasks() -> None:
    base = [
        _row("t1", "base", True),
        _row("t2", "base", True),
        _row("t3", "base", False),
    ]
    cand = [_row("t1", "cand", False), _row("t4", "cand", True)]
    result = paired_bootstrap_ci(base, cand, n_resamples=100)
    assert result.n_paired_tasks == 1
    assert result.n_unmatched_baseline == 2
    assert result.n_unmatched_candidate == 1
    assert result.mean_delta == -1.0


def test_paired_bootstrap_ci_averages_trials_within_task() -> None:
    base = [_row("t1", "base", True), _row("t1", "base", False)]
    cand = [_row("t1", "cand", True), _row("t1", "cand", True)]
    result = paired_bootstrap_ci(base, cand, n_resamples=50)
    assert result.baseline_mean == pytest.approx(0.5)
    assert result.candidate_mean == pytest.approx(1.0)
    assert result.discordant_wins == 1
    assert result.discordant_losses == 0


def test_paired_bootstrap_ci_cost_metric_excludes_incomplete_cost_tasks() -> None:
    base = [
        _row("t1", "base", True, cost=0.10),
        _row("t2", "base", True, cost=0.10),
        _row("t3", "base", True, cost=None),
        _row("t4", "base", True, cost=0.10, cost_complete=False),
    ]
    cand = [_row(f"t{i}", "cand", True, cost=0.20) for i in range(1, 5)]
    result = paired_bootstrap_ci(base, cand, metric="cost_usd", n_resamples=100)
    assert result.n_paired_tasks == 2
    assert result.n_unmatched_baseline == 2
    assert result.n_unmatched_candidate == 2
    assert result.mean_delta == pytest.approx(0.10)


def test_paired_bootstrap_ci_supports_steps_and_duration_metrics() -> None:
    base = [
        _row("t1", "base", True, steps=2, duration=1.0),
        _row("t2", "base", True, steps=4, duration=3.0),
    ]
    cand = [
        _row("t1", "cand", True, steps=6, duration=5.0),
        _row("t2", "cand", True, steps=8, duration=7.0),
    ]
    assert paired_bootstrap_ci(
        base, cand, metric="steps", n_resamples=50
    ).mean_delta == (pytest.approx(4.0))
    duration = paired_bootstrap_ci(base, cand, metric="duration_s", n_resamples=50)
    assert duration.mean_delta == pytest.approx(4.0)


def test_paired_bootstrap_ci_without_overlap_returns_unavailable() -> None:
    result = paired_bootstrap_ci(
        [_row("t1", "base", True)], [_row("t2", "cand", True)], n_resamples=50
    )
    assert result.n_paired_tasks == 0
    assert result.baseline_mean is None
    assert result.candidate_mean is None
    assert result.mean_delta is None
    assert result.ci_low is None
    assert result.ci_high is None
    assert result.discordant_wins == 0
    assert result.discordant_losses == 0


def test_paired_bootstrap_ci_cost_with_all_unmatched_returns_unavailable() -> None:
    base = [_row("t1", "base", True, cost=None)]
    cand = [_row("t1", "cand", True, cost=7.0)]
    result = paired_bootstrap_ci(base, cand, metric="cost_usd", n_resamples=50)
    assert result.n_paired_tasks == 0
    assert result.mean_delta is None
    assert result.ci_low is None
    assert result.ci_high is None


def test_paired_bootstrap_ci_rejects_unknown_metric_and_empty_resamples() -> None:
    with pytest.raises(ValueError):
        paired_bootstrap_ci([], [], metric="bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        paired_bootstrap_ci([], [], n_resamples=0)


@pytest.mark.parametrize("alpha", [0.0, 1.0, 1.5, -0.1, float("nan")])
def test_paired_bootstrap_ci_rejects_invalid_alpha(alpha: float) -> None:
    base = [_row("t1", "base", True), _row("t2", "base", False)]
    cand = [_row("t1", "cand", False), _row("t2", "cand", True)]
    with pytest.raises(ValueError, match="alpha"):
        paired_bootstrap_ci(base, cand, n_resamples=20, alpha=alpha)

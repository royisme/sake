"""Unbiased pass@k calculation, report aggregation, and baseline diffing."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence

from sake.eval.models import (
    BaselineDiff,
    CaseSummary,
    CaseTrialResult,
    EvalCase,
    EvalReport,
    EvalSuite,
    UsageTotals,
)
from sake.eval.stats import sum_usage


def _validate_pass_counts(total: int, passed: int) -> None:
    if passed < 0 or passed > total:
        raise ValueError(
            f"passed must be between 0 and total (passed={passed}, total={total})"
        )


def estimate_pass_at_k(total: int, passed: int, k: int) -> float:
    """Compute the unbiased Codex pass@k estimator ``1 - C(n - c, k) / C(n, k)``."""
    _validate_pass_counts(total, passed)
    if total <= 0 or k <= 0:
        return 0.0
    if k > total:
        raise ValueError(f"pass@k needs k <= trials (k={k}, trials={total})")
    if passed == 0:
        return 0.0
    if total - passed < k:
        return 1.0
    return 1.0 - (math.comb(total - passed, k) / math.comb(total, k))


def estimate_pass_pow_k(total: int, passed: int, k: int) -> float:
    """Probability that ``k`` sampled trials all pass: ``C(c, k) / C(n, k)``."""
    _validate_pass_counts(total, passed)
    if total <= 0 or k <= 0:
        return 0.0
    if k > total:
        raise ValueError(f"pass^k needs k <= trials (k={k}, trials={total})")
    if passed < k:
        return 0.0
    return math.comb(passed, k) / math.comb(total, k)


def _error_rate(usage: UsageTotals) -> float:
    return usage.tool_errors / usage.tool_calls if usage.tool_calls else 0.0


def summarize_case(
    case: EvalCase,
    trials: Sequence[CaseTrialResult],
    *,
    k_values: Sequence[int] = (1,),
) -> CaseSummary:
    """Aggregate trial metrics and pass@k estimates for one ``EvalCase``."""
    n = len(trials)
    passed = sum(1 for t in trials if t.passed)
    ks = sorted({k for k in (*k_values, case.k) if k >= 1})
    pass_at_k = {str(k): estimate_pass_at_k(n, passed, k) for k in ks if k <= n}
    usage = sum_usage(trials)
    failure_counts: Counter[str] = Counter()
    for t in trials:
        for tag in t.failure_tags:
            failure_counts[tag.kind.value] += 1
    return CaseSummary(
        case_id=case.id,
        group=case.group,
        trials=n,
        passed_trials=passed,
        pass_rate=(passed / n) if n else 0.0,
        pass_at_k=pass_at_k,
        avg_steps=(sum(t.steps for t in trials) / n) if n else 0.0,
        avg_cost_usd=(sum(t.cost_usd for t in trials) / n) if n else 0.0,
        tool_error_rate=_error_rate(usage),
        failure_counts=dict(sorted(failure_counts.items())),
        **usage.model_dump(),
    )


def build_eval_report(
    *,
    run_id: str,
    suite: EvalSuite,
    trials: Sequence[CaseTrialResult],
    model: str | None = None,
    profile: str | None = None,
    k_values: Sequence[int] = (1,),
) -> EvalReport:
    """Aggregate case trials into a serializable ``EvalReport``."""
    grouped: dict[str, list[CaseTrialResult]] = defaultdict(list)
    for trial in trials:
        grouped[trial.case_id].append(trial)

    summaries: list[CaseSummary] = []
    for case in suite.cases:
        if case.id not in grouped:
            continue
        summaries.append(summarize_case(case, grouped[case.id], k_values=k_values))

    n_cases = len(summaries)
    n_trials = len(trials)
    all_ks = sorted({k for s in summaries for k in s.pass_at_k})
    overall_pass_at_k = {
        k: sum(s.pass_at_k[k] for s in summaries if k in s.pass_at_k)
        / max(1, sum(1 for s in summaries if k in s.pass_at_k))
        for k in all_ks
    }
    usage = sum_usage(trials)
    return EvalReport(
        run_id=run_id,
        suite_name=suite.name,
        model=model,
        profile=profile,
        case_summaries=summaries,
        trials=list(trials),
        overall_pass_rate=(
            sum(s.pass_rate for s in summaries) / n_cases if n_cases else 0.0
        ),
        overall_pass_at_k=overall_pass_at_k,
        avg_steps=(sum(t.steps for t in trials) / n_trials) if n_trials else 0.0,
        total_cost_usd=sum(t.cost_usd for t in trials),
        tool_error_rate=_error_rate(usage),
        **usage.model_dump(),
    )


def _ratio(candidate: float, baseline: float) -> float:
    if baseline == 0.0:
        return 1.0 if candidate == 0.0 else float("inf")
    return candidate / baseline


def _summary_error_rate(summaries: Sequence[CaseSummary]) -> float:
    calls = sum(s.tool_calls for s in summaries)
    errors = sum(s.tool_errors for s in summaries)
    return errors / calls if calls else 0.0


def _matched_total(
    summaries: Sequence[CaseSummary],
    value: Callable[[CaseSummary], float],
    *,
    trial_weighted: bool,
) -> float:
    if trial_weighted:
        return sum(value(s) * s.trials for s in summaries)
    return sum(value(s) for s in summaries)


def diff_reports(
    baseline: EvalReport,
    candidate: EvalReport,
    *,
    epsilon: float = 1e-9,
) -> BaselineDiff:
    """Compare a candidate ``EvalReport`` against a baseline report.

    Cost, steps, tool-error, and pass-rate deltas come from the matched
    ``case_id`` intersection, so a report with different cases or trial counts
    cannot skew them; identical cohorts keep the report-level totals. Pass-rate
    deltas are case-equal, matching ``overall_pass_rate``'s definition. Empty
    intersections leave the matched metrics unavailable (``None``).
    """
    base_by_id = {s.case_id: s for s in baseline.case_summaries}
    cand_by_id = {s.case_id: s for s in candidate.case_summaries}
    matched = sorted(set(base_by_id) & set(cand_by_id))
    golden_regressions: list[str] = []
    holdout_regressions: list[str] = []
    improved_cases: list[str] = []
    per_case_delta: dict[str, float] = {}

    for case_id in matched:
        base_s = base_by_id[case_id]
        cand_s = cand_by_id[case_id]
        delta = cand_s.pass_rate - base_s.pass_rate
        per_case_delta[case_id] = delta
        if delta < -epsilon:
            if base_s.group == "golden":
                golden_regressions.append(case_id)
            elif base_s.group == "holdout":
                holdout_regressions.append(case_id)
        elif delta > epsilon:
            improved_cases.append(case_id)

    if not matched:
        return BaselineDiff(
            baseline_run_id=baseline.run_id,
            candidate_run_id=candidate.run_id,
            golden_regressions=golden_regressions,
            holdout_regressions=holdout_regressions,
            improved_cases=improved_cases,
            n_matched_cases=0,
            per_case_delta=per_case_delta,
        )

    matched_base = [base_by_id[c] for c in matched]
    matched_cand = [cand_by_id[c] for c in matched]
    same_cohort = len(matched) == len(base_by_id) == len(cand_by_id) and all(
        base_by_id[c].trials == cand_by_id[c].trials for c in matched
    )
    if same_cohort:
        pass_rate_delta = candidate.overall_pass_rate - baseline.overall_pass_rate
        avg_steps_ratio = _ratio(candidate.avg_steps, baseline.avg_steps)
        cost_ratio = _ratio(candidate.total_cost_usd, baseline.total_cost_usd)
        tool_error_rate_delta = candidate.tool_error_rate - baseline.tool_error_rate
    else:
        n = len(matched)
        trial_weighted = all(
            base_s.trials == cand_s.trials
            for base_s, cand_s in zip(matched_base, matched_cand, strict=True)
        )
        pass_rate_delta = (
            sum(cand_by_id[c].pass_rate - base_by_id[c].pass_rate for c in matched) / n
        )
        avg_steps_ratio = _ratio(
            _matched_total(
                matched_cand,
                lambda s: s.avg_steps,
                trial_weighted=trial_weighted,
            ),
            _matched_total(
                matched_base,
                lambda s: s.avg_steps,
                trial_weighted=trial_weighted,
            ),
        )
        cost_ratio = _ratio(
            _matched_total(
                matched_cand,
                lambda s: s.avg_cost_usd,
                trial_weighted=trial_weighted,
            ),
            _matched_total(
                matched_base,
                lambda s: s.avg_cost_usd,
                trial_weighted=trial_weighted,
            ),
        )
        tool_error_rate_delta = _summary_error_rate(matched_cand) - _summary_error_rate(
            matched_base
        )

    return BaselineDiff(
        baseline_run_id=baseline.run_id,
        candidate_run_id=candidate.run_id,
        golden_regressions=golden_regressions,
        holdout_regressions=holdout_regressions,
        improved_cases=improved_cases,
        n_matched_cases=len(matched),
        pass_rate_delta=pass_rate_delta,
        avg_steps_ratio=avg_steps_ratio,
        cost_ratio=cost_ratio,
        tool_error_rate_delta=tool_error_rate_delta,
        per_case_delta=per_case_delta,
    )

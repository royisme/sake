"""Unbiased pass@k calculation, report aggregation, and baseline diffing."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Sequence

from sake.eval.models import (
    BaselineDiff,
    CaseSummary,
    CaseTrialResult,
    EvalCase,
    EvalReport,
    EvalSuite,
)


def estimate_pass_at_k(total: int, passed: int, k: int) -> float:
    """Compute the unbiased Codex pass@k estimator ``1 - C(n - c, k) / C(n, k)``."""
    if total <= 0 or passed <= 0 or k <= 0:
        return 0.0
    if k > total:
        return 1.0 if passed > 0 else 0.0
    if total - passed < k:
        return 1.0
    return 1.0 - (math.comb(total - passed, k) / math.comb(total, k))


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
    pass_at_k = {str(k): estimate_pass_at_k(n, passed, k) for k in ks if k <= max(n, 1)}
    total_calls = sum(t.tool_calls for t in trials)
    total_errors = sum(t.tool_errors for t in trials)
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
        tool_error_rate=(total_errors / total_calls) if total_calls else 0.0,
        failure_counts=dict(sorted(failure_counts.items())),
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
    total_calls = sum(t.tool_calls for t in trials)
    total_errors = sum(t.tool_errors for t in trials)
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
        tool_error_rate=(total_errors / total_calls) if total_calls else 0.0,
    )


def _ratio(candidate: float, baseline: float) -> float:
    if baseline == 0.0:
        return 1.0 if candidate == 0.0 else float("inf")
    return candidate / baseline


def diff_reports(
    baseline: EvalReport,
    candidate: EvalReport,
    *,
    epsilon: float = 1e-9,
) -> BaselineDiff:
    """Compare a candidate ``EvalReport`` against a baseline report."""
    base_by_id = {s.case_id: s for s in baseline.case_summaries}
    cand_by_id = {s.case_id: s for s in candidate.case_summaries}
    golden_regressions: list[str] = []
    holdout_regressions: list[str] = []
    improved_cases: list[str] = []
    per_case_delta: dict[str, float] = {}

    for case_id in sorted(set(base_by_id) | set(cand_by_id)):
        base_s = base_by_id.get(case_id)
        cand_s = cand_by_id.get(case_id)
        if base_s is None or cand_s is None:
            continue
        delta = cand_s.pass_rate - base_s.pass_rate
        per_case_delta[case_id] = delta
        if delta < -epsilon:
            if base_s.group == "golden":
                golden_regressions.append(case_id)
            elif base_s.group == "holdout":
                holdout_regressions.append(case_id)
        elif delta > epsilon:
            improved_cases.append(case_id)

    return BaselineDiff(
        baseline_run_id=baseline.run_id,
        candidate_run_id=candidate.run_id,
        golden_regressions=golden_regressions,
        holdout_regressions=holdout_regressions,
        improved_cases=improved_cases,
        pass_rate_delta=candidate.overall_pass_rate - baseline.overall_pass_rate,
        avg_steps_ratio=_ratio(candidate.avg_steps, baseline.avg_steps),
        cost_ratio=_ratio(candidate.total_cost_usd, baseline.total_cost_usd),
        tool_error_rate_delta=candidate.tool_error_rate - baseline.tool_error_rate,
        per_case_delta=per_case_delta,
    )

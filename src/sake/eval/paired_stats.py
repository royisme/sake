"""Paired arm summaries and deterministic bootstrap CIs for harness comparison."""

from __future__ import annotations

import math
import random
import statistics
from collections import Counter, defaultdict
from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, Field

from sake.eval.metrics import estimate_pass_at_k, estimate_pass_pow_k

Metric = Literal["pass_rate", "cost_usd", "steps", "duration_s"]
_METRICS: tuple[str, ...] = ("pass_rate", "cost_usd", "steps", "duration_s")


class TrialRow(BaseModel):
    """One trial of one task under one arm."""

    task_id: str
    arm: str
    passed: bool
    cost_usd: float | None = None
    cost_complete: bool = True
    steps: int = 0
    duration_s: float = 0.0
    exit_reason: str = "completed"


class PairedBootstrapResult(BaseModel):
    """Paired bootstrap comparison of one metric between two arms."""

    metric: str
    n_paired_tasks: int
    n_unmatched_baseline: int
    n_unmatched_candidate: int
    baseline_mean: float | None = None
    candidate_mean: float | None = None
    mean_delta: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    alpha: float
    n_resamples: int
    discordant_wins: int
    discordant_losses: int


class ArmSummary(BaseModel):
    """Aggregate view of one arm's trials."""

    arm: str
    n_tasks: int
    n_trials: int
    pass_rate: float
    pass_at_k: dict[str, float] = Field(default_factory=dict)
    pass_pow_k: dict[str, float] = Field(default_factory=dict)
    mean_cost_usd: float | None = None
    median_cost_usd: float | None = None
    p90_cost_usd: float | None = None
    cost_per_solved_task: float | None = None
    cost_complete_ratio: float = 1.0
    mean_steps: float = 0.0
    mean_duration_s: float = 0.0
    exit_reasons: dict[str, int] = Field(default_factory=dict)


def _metric_value(row: TrialRow, metric: str) -> float:
    if metric == "pass_rate":
        return 1.0 if row.passed else 0.0
    if metric == "cost_usd":
        return float(row.cost_usd or 0.0)
    if metric == "steps":
        return float(row.steps)
    return row.duration_s


def _per_task(rows: Sequence[TrialRow], metric: str) -> dict[str, float]:
    grouped: dict[str, list[float]] = defaultdict(list)
    incomplete: set[str] = set()
    for row in rows:
        if metric == "cost_usd" and (row.cost_usd is None or not row.cost_complete):
            incomplete.add(row.task_id)
            continue
        grouped[row.task_id].append(_metric_value(row, metric))
    return {
        task: sum(values) / len(values)
        for task, values in grouped.items()
        if task not in incomplete
    }


def _quantile(ordered: Sequence[float], q: float) -> float:
    if not ordered:
        return 0.0
    index = min(len(ordered) - 1, max(0, math.ceil(q * len(ordered)) - 1))
    return ordered[index]


def summarize_arm(
    rows: Sequence[TrialRow],
    *,
    arm: str,
    k_values: Sequence[int] = (1, 3),
) -> ArmSummary:
    """Aggregate one arm; cost stays ``None`` unless every trial cost is complete."""
    trials = [row for row in rows if row.arm == arm]
    by_task: dict[str, list[TrialRow]] = defaultdict(list)
    for row in trials:
        by_task[row.task_id].append(row)
    n_trials = len(trials)

    pass_at_k: dict[str, float] = {}
    pass_pow_k: dict[str, float] = {}
    for k in sorted({k for k in k_values if k >= 1}):
        eligible = [
            (len(task_rows), sum(1 for r in task_rows if r.passed))
            for task_rows in by_task.values()
            if len(task_rows) >= k
        ]
        if not eligible:
            continue
        pass_at_k[str(k)] = sum(
            estimate_pass_at_k(n, passed, k) for n, passed in eligible
        ) / len(eligible)
        pass_pow_k[str(k)] = sum(
            estimate_pass_pow_k(n, passed, k) for n, passed in eligible
        ) / len(eligible)

    complete = [row for row in trials if row.cost_usd is not None and row.cost_complete]
    costs = sorted(row.cost_usd for row in complete if row.cost_usd is not None)
    cost_stats: tuple[float, float, float, float | None] | None = None
    if n_trials and len(costs) == n_trials:
        solved = sum(
            1 for task_rows in by_task.values() if any(r.passed for r in task_rows)
        )
        cost_stats = (
            sum(costs) / n_trials,
            statistics.median(costs),
            costs[min(n_trials - 1, math.ceil(0.9 * n_trials) - 1)],
            sum(costs) / solved if solved else None,
        )
    mean_cost, median_cost, p90_cost, cost_per_solved = cost_stats or (None,) * 4

    return ArmSummary(
        arm=arm,
        n_tasks=len(by_task),
        n_trials=n_trials,
        pass_rate=(sum(1 for row in trials if row.passed) / n_trials)
        if n_trials
        else 0.0,
        pass_at_k=pass_at_k,
        pass_pow_k=pass_pow_k,
        mean_cost_usd=mean_cost,
        median_cost_usd=median_cost,
        p90_cost_usd=p90_cost,
        cost_per_solved_task=cost_per_solved,
        cost_complete_ratio=(len(complete) / n_trials) if n_trials else 1.0,
        mean_steps=(sum(row.steps for row in trials) / n_trials) if n_trials else 0.0,
        mean_duration_s=(
            sum(row.duration_s for row in trials) / n_trials if n_trials else 0.0
        ),
        exit_reasons=dict(sorted(Counter(row.exit_reason for row in trials).items())),
    )


def paired_bootstrap_ci(
    baseline_rows: Sequence[TrialRow],
    candidate_rows: Sequence[TrialRow],
    *,
    metric: Metric = "pass_rate",
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> PairedBootstrapResult:
    """Bootstrap the per-task mean delta over matched ``task_id``s.

    Discordant counts always compare per-task pass rates, whatever ``metric`` is.
    """
    if metric not in _METRICS:
        raise ValueError(f"unknown metric {metric!r}")
    if n_resamples < 1:
        raise ValueError("n_resamples must be >= 1")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be between 0 and 1 (got {alpha})")

    base = _per_task(baseline_rows, metric)
    cand = _per_task(candidate_rows, metric)
    paired = sorted(set(base) & set(cand))
    n = len(paired)
    base_values = [base[task] for task in paired]
    cand_values = [cand[task] for task in paired]
    deltas = [c - b for b, c in zip(base_values, cand_values, strict=True)]

    baseline_mean: float | None = None
    candidate_mean: float | None = None
    mean_delta: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    if n:
        rng = random.Random(seed)
        resampled = sorted(
            sum(rng.choices(deltas, k=n)) / n for _ in range(n_resamples)
        )
        baseline_mean = sum(base_values) / n
        candidate_mean = sum(cand_values) / n
        mean_delta = candidate_mean - baseline_mean
        ci_low = _quantile(resampled, alpha / 2)
        ci_high = _quantile(resampled, 1 - alpha / 2)

    base_pass = _per_task(baseline_rows, "pass_rate")
    cand_pass = _per_task(candidate_rows, "pass_rate")
    return PairedBootstrapResult(
        metric=metric,
        n_paired_tasks=n,
        n_unmatched_baseline=len({row.task_id for row in baseline_rows}) - n,
        n_unmatched_candidate=len({row.task_id for row in candidate_rows}) - n,
        baseline_mean=baseline_mean,
        candidate_mean=candidate_mean,
        mean_delta=mean_delta,
        ci_low=ci_low,
        ci_high=ci_high,
        alpha=alpha,
        n_resamples=n_resamples,
        discordant_wins=sum(1 for t in paired if cand_pass[t] > base_pass[t]),
        discordant_losses=sum(1 for t in paired if cand_pass[t] < base_pass[t]),
    )

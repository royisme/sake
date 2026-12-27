"""Read-only ``ImmutableGate`` protecting the referee surface from proposals."""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import PurePosixPath

from pydantic import BaseModel

from sake.eval.models import BaselineDiff, EvalReport
from sake.evolve.anti_gaming import (
    measure_proposal_artifact_chars,
    scan_proposal_anti_gaming,
)
from sake.evolve.models import EvolutionProposal, GateCheckResult, GateVerdict

IMMUTABLE_PATHS: tuple[str, ...] = (
    "src/sake/eval/",
    "src/sake/evolve/gate.py",
    "src/sake/evolve/sandbox_lab.py",
    "src/sake/evolve/promoter.py",
    "src/sake/agent/judge/",
    "src/sake/capability/prompts.py",
    "src/sake/capability/policy.py",
    "src/sake/capability/sandbox/",
    "src/sake/app/policy.py",
    "evals/golden/",
    "tests/test_architecture_boundaries.py",
    "tests/test_module_size.py",
    "pyproject.toml",
)

_WINDOWS_ABSOLUTE = re.compile(r"^[A-Za-z]:/")


class GatePolicy(BaseModel):
    """Numeric thresholds every proposal must satisfy to pass the gate."""

    min_samples: int = 3
    max_baseline_pass_rate: float = 0.4
    min_candidate_pass_rate: float = 0.8
    min_pass_rate_delta: float = 0.4
    max_cost_ratio: float = 1.15
    max_steps_ratio: float = 1.15
    max_artifact_chars: int = 8_000


def _fmt_ratio(value: float | None) -> str:
    return "unavailable" if value is None else f"{value:.2f}"


def normalize_repo_path(path: str) -> str | None:
    """Return the canonical relative POSIX form of ``path``, or ``None`` if escaping."""
    text = path.strip().replace("\\", "/")
    if not text or text.startswith("/") or _WINDOWS_ABSOLUTE.match(text):
        return None
    parts = [part for part in PurePosixPath(text).parts if part not in ("", ".")]
    if not parts or ".." in parts:
        return None
    return "/".join(parts)


def _is_immutable(normalized: str, immutable_paths: Sequence[str]) -> bool:
    for protected in immutable_paths:
        prefix = protected if protected.endswith("/") else f"{protected}/"
        if normalized in (protected, prefix.rstrip("/")) or normalized.startswith(
            prefix
        ):
            return True
    return False


def find_blocked_immutable_paths(
    paths: Sequence[str], *, immutable_paths: Sequence[str] = IMMUTABLE_PATHS
) -> list[str]:
    """Return input paths that are absolute, escape the repo, or hit protected paths."""
    blocked: list[str] = []
    for path in paths:
        normalized = normalize_repo_path(path)
        if (normalized is None or _is_immutable(normalized, immutable_paths)) and (
            path not in blocked
        ):
            blocked.append(path)
    return blocked


def _case_samples(report: EvalReport, case_id: str) -> tuple[int, float] | None:
    for summary in report.case_summaries:
        if summary.case_id == case_id:
            return summary.trials, summary.pass_rate
    return None


def _statistical_detail(
    policy: GatePolicy,
    baseline: tuple[int, float] | None,
    candidate: tuple[int, float] | None,
    case_id: str,
) -> tuple[bool, str]:
    if baseline is None or candidate is None:
        return False, f"regression case {case_id!r} missing from reports"
    base_n, base_rate = baseline
    cand_n, cand_rate = candidate
    required = max(
        policy.min_candidate_pass_rate, base_rate + policy.min_pass_rate_delta
    )
    failures = [
        detail
        for ok, detail in (
            (
                base_n >= policy.min_samples and cand_n >= policy.min_samples,
                f"samples {base_n}/{cand_n} < {policy.min_samples}",
            ),
            (
                base_rate <= policy.max_baseline_pass_rate,
                f"baseline pass_rate {base_rate:.2f} > {policy.max_baseline_pass_rate}",
            ),
            (
                cand_rate >= required,
                f"candidate pass_rate {cand_rate:.2f} < {required:.2f}",
            ),
        )
        if not ok
    ]
    detail = (
        "; ".join(failures) or f"baseline {base_rate:.2f} -> candidate {cand_rate:.2f}"
    )
    return not failures, detail


def _vanished(baseline: EvalReport, candidate: EvalReport, group: str) -> list[str]:
    candidate_ids = {summary.case_id for summary in candidate.case_summaries}
    return [
        summary.case_id
        for summary in baseline.case_summaries
        if summary.group == group and summary.case_id not in candidate_ids
    ]


def _check(name: str, passed: bool, detail: str) -> GateCheckResult:
    return GateCheckResult(name=name, passed=passed, detail=detail)


class ImmutableGate:
    """Evaluate one proposal against the six hard anti-regression checks."""

    def __init__(self, policy: GatePolicy | None = None) -> None:
        self.policy = policy if policy is not None else GatePolicy()

    def evaluate(
        self,
        proposal: EvolutionProposal,
        *,
        baseline_report: EvalReport,
        candidate_report: EvalReport,
        diff: BaselineDiff,
        repo_gates_passed: bool,
        touched_paths: Sequence[str],
    ) -> GateVerdict:
        """Return the full ``GateVerdict``; every failed check is itemized."""
        policy = self.policy
        all_paths = [*(p.rel_path for p in proposal.patches), *touched_paths]
        blocked = find_blocked_immutable_paths(all_paths)
        anti_gaming_hits = scan_proposal_anti_gaming(proposal)
        case_id = proposal.regression_case.id
        baseline = _case_samples(baseline_report, case_id)
        candidate = _case_samples(candidate_report, case_id)
        statistical_ok, statistical_detail = _statistical_detail(
            policy, baseline, candidate, case_id
        )
        budget_limits = (
            ("cost_ratio", diff.cost_ratio, policy.max_cost_ratio),
            ("avg_steps_ratio", diff.avg_steps_ratio, policy.max_steps_ratio),
        )
        efficiency_failures = [
            f"{name} unavailable" for name, value, _ in budget_limits if value is None
        ] + [
            f"{name} {value:.2f} > {limit}"
            for name, value, limit in budget_limits
            if value is not None and value > limit
        ]
        golden = [
            *diff.golden_regressions,
            *_vanished(baseline_report, candidate_report, "golden"),
        ]
        holdout = [
            *diff.holdout_regressions,
            *_vanished(baseline_report, candidate_report, "holdout"),
        ]
        regressions = [*golden, *holdout]
        artifact_chars = measure_proposal_artifact_chars(proposal)
        size_ok = artifact_chars <= policy.max_artifact_chars
        size_detail = (
            f"artifact {artifact_chars} chars "
            f"{'<=' if size_ok else '>'} {policy.max_artifact_chars}"
        )
        checks = [
            _check(
                "immutable_paths",
                not blocked,
                "no protected path touched"
                if not blocked
                else f"blocked paths: {', '.join(blocked)}",
            ),
            _check(
                "anti_gaming",
                not anti_gaming_hits,
                "no anti-gaming hits"
                if not anti_gaming_hits
                else f"anti-gaming hits: {'; '.join(anti_gaming_hits)}",
            ),
            _check(
                "zero_regressions",
                not regressions,
                "zero golden and holdout regressions"
                if not regressions
                else f"regressed cases: {', '.join(regressions)}",
            ),
            _check("statistical_improvement", statistical_ok, statistical_detail),
            _check(
                "efficiency_budget",
                not efficiency_failures,
                "; ".join(efficiency_failures)
                or f"cost_ratio {_fmt_ratio(diff.cost_ratio)}, "
                f"avg_steps_ratio {_fmt_ratio(diff.avg_steps_ratio)}",
            ),
            _check(
                "repo_gates_and_size",
                repo_gates_passed is True and size_ok,
                f"repo gates {'passed' if repo_gates_passed else 'failed'}; "
                f"{size_detail}",
            ),
        ]
        failed = [check.name for check in checks if not check.passed]
        return GateVerdict(
            proposal_id=proposal.id,
            passed=not failed,
            checked_at=datetime.now(UTC),
            checks=checks,
            baseline_pass_rate=baseline[1] if baseline else 0.0,
            candidate_pass_rate=candidate[1] if candidate else 0.0,
            golden_regressions=golden,
            holdout_regressions=holdout,
            cost_ratio=diff.cost_ratio,
            avg_steps_ratio=diff.avg_steps_ratio,
            blocked_paths=blocked,
            anti_gaming_hits=anti_gaming_hits,
            summary=(
                "PASS: all hard checks passed"
                if not failed
                else f"REJECT: failed checks {', '.join(failed)}"
            ),
        )

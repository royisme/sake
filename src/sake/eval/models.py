"""UI-agnostic Pydantic JSON DTOs for the dual-layer evaluation harness."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field


class FailureKind(StrEnum):
    """Canonical failure taxonomy classes shared across eval and evolution."""

    TOOL_SCHEMA_FIGHT = "tool_schema_fight"
    REPEAT_TOOL_STALL = "repeat_tool_stall"
    SANDBOX_DENIED = "sandbox_denied"
    APPROVAL_BLOCKED = "approval_blocked"
    CONTEXT_OVERFLOW_THRASH = "context_overflow_thrash"
    VERIFICATION_FAILED = "verification_failed"
    GOAL_ROUND_LIMIT = "goal_round_limit"
    JUDGE_REJECTED = "judge_rejected"
    PROVIDER_TRANSIENT_EXHAUSTED = "provider_transient_exhausted"
    USER_NEGATIVE_FEEDBACK = "user_negative_feedback"


class FailureTag(BaseModel):
    """Structured failure attribution produced by deterministic or LLM rules."""

    kind: FailureKind
    confidence: float = Field(ge=0.0, le=1.0)
    rule: str
    session_id: str | None = None
    entry_ids: list[int] = Field(default_factory=list)
    tool_name: str | None = None
    detail: str = ""


class DeterministicCheck(BaseModel):
    """Objective post-trial check evaluated in the isolated trial worktree."""

    name: str
    kind: Literal[
        "command",
        "file_exists",
        "file_contains",
        "file_not_contains",
        "regex_match",
    ]
    target: str
    expected: str | None = None
    timeout_seconds: float = Field(default=30.0, gt=0.0)


class EvalBudget(BaseModel):
    """Per-trial resource and timeout limits."""

    max_steps: int = Field(default=20, ge=1)
    max_tokens: int | None = Field(default=None, ge=1)
    timeout_seconds: float = Field(default=120.0, gt=0.0)


EvalGroup = Literal["golden", "regression", "holdout"]


class EvalCase(BaseModel):
    """Declarative benchmark case for isolated worktree evaluation.

    The modes are exact: a trial runs in them whatever the environment or prefs say.
    """

    id: str
    group: EvalGroup = "golden"
    prompt: str
    base_ref: str | None = None
    fixture_files: dict[str, str] = Field(default_factory=dict)
    checks: list[DeterministicCheck] = Field(default_factory=list)
    judge_rubric: str | None = None
    budget: EvalBudget = Field(default_factory=EvalBudget)
    expected_canonical_model: str | None = None
    k: int = Field(default=1, ge=1)
    tags: list[str] = Field(default_factory=list)
    codemode: Literal["off", "on", "only"] = "off"
    context_mode: Literal["off", "on"] = "off"


class EvalSuite(BaseModel):
    """Validated collection of declarative evaluation cases."""

    schema_version: int = 1
    name: str
    description: str = ""
    cases: list[EvalCase] = Field(default_factory=list)


class UsageTotals(BaseModel):
    """Summable call, token, and byte accounting.

    ``tool_*`` count what the model called; ``nested_*`` count calls made inside
    ``run_code`` and are never folded into them. ``None`` means nobody reported the
    value. A sum covers only the calls or runs that did report it, and ``coverage``
    says how many, against the ``llm_calls`` and ``worker_runs`` denominators.
    ``input_tokens`` already includes the cached and cache-write tokens. Tokens cover
    the main loop only; ``aux_cost_usd`` is the share of cost spent off it, and
    ``cost_complete`` is false when any call's cost is unknown.
    """

    tool_calls: int = Field(default=0, ge=0)
    tool_errors: int = Field(default=0, ge=0)
    tool_result_bytes: int | None = Field(default=None, ge=0)
    nested_tool_calls: int | None = Field(default=None, ge=0)
    nested_tool_errors: int | None = Field(default=None, ge=0)
    nested_write_effects: int | None = Field(default=None, ge=0)
    nested_unknown_effects: int | None = Field(default=None, ge=0)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    cached_read_tokens: int | None = Field(default=None, ge=0)
    cache_write_tokens: int | None = Field(default=None, ge=0)
    worker_output_bytes: int | None = Field(default=None, ge=0)
    worker_stdout_bytes: int | None = Field(default=None, ge=0)
    aux_cost_usd: float | None = Field(default=None, ge=0)
    cost_complete: bool = True
    coverage: dict[str, int] = Field(default_factory=dict)


class CaseTrialResult(UsageTotals):
    """Outcome and telemetry summary of one benchmark trial.

    ``sandbox_backend`` is set only once the requested modes were verified live.
    """

    case_id: str
    trial_index: int = Field(ge=0)
    passed: bool
    codemode: Literal["off", "on", "only"] | None = None
    context_mode: Literal["off", "on"] | None = None
    sandbox_backend: str | None = None
    steps: int = Field(default=0, ge=0)
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0.0)
    latency_ms: float = Field(default=0.0, ge=0.0)
    check_results: dict[str, bool] = Field(default_factory=dict)
    failure_tags: list[FailureTag] = Field(default_factory=list)
    error: str | None = None


class CaseSummary(UsageTotals):
    """Aggregated statistics and pass@k estimates for one benchmark case."""

    case_id: str
    group: EvalGroup
    trials: int = Field(ge=0)
    passed_trials: int = Field(ge=0)
    pass_rate: float = Field(ge=0.0, le=1.0)
    pass_at_k: dict[str, float] = Field(default_factory=dict)
    avg_steps: float = Field(default=0.0, ge=0.0)
    avg_cost_usd: float = Field(default=0.0, ge=0.0)
    tool_error_rate: float = Field(default=0.0, ge=0.0)
    failure_counts: dict[str, int] = Field(default_factory=dict)


class EvalReport(UsageTotals):
    """Full JSON-serializable report for an evaluation suite run."""

    run_id: str
    suite_name: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    model: str | None = None
    profile: str | None = None
    case_summaries: list[CaseSummary] = Field(default_factory=list)
    trials: list[CaseTrialResult] = Field(default_factory=list)
    overall_pass_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    overall_pass_at_k: dict[str, float] = Field(default_factory=dict)
    avg_steps: float = Field(default=0.0, ge=0.0)
    total_cost_usd: float = Field(default=0.0, ge=0.0)
    tool_error_rate: float = Field(default=0.0, ge=0.0)


class BaselineDiff(BaseModel):
    """Comparison of a candidate evaluation report against a baseline report."""

    baseline_run_id: str
    candidate_run_id: str
    golden_regressions: list[str] = Field(default_factory=list)
    holdout_regressions: list[str] = Field(default_factory=list)
    improved_cases: list[str] = Field(default_factory=list)
    n_matched_cases: int = Field(default=0, ge=0)
    pass_rate_delta: float | None = None
    avg_steps_ratio: float | None = None
    cost_ratio: float | None = None
    tool_error_rate_delta: float | None = None
    per_case_delta: dict[str, float] = Field(default_factory=dict)


class ReplayExpectation(BaseModel):
    """Deterministic assertions checked during offline tape replay."""

    expected_message_roles: list[str] | None = None
    expected_entry_ids: list[int] | None = None
    expected_pruned_before_id: int | None = None
    expected_protected_tools: list[str] | None = None
    expected_pruned_entry_ids: list[int] = Field(default_factory=list)
    expected_preserved_entry_ids: list[int] = Field(default_factory=list)
    expected_compaction_source_ids: dict[int, list[int]] = Field(default_factory=dict)
    expect_pairing_balanced: bool | None = None
    candidate_cut_index: int | None = None
    expected_balanced_cut_index: int | None = None
    expected_failure_kinds: list[FailureKind] = Field(default_factory=list)
    expected_canonical_model: str | None = None


def recorded_served_models(entries: Sequence[Any]) -> list[str]:
    """Return explicit served_model values recorded on USAGE and trace.llm_call."""
    out: list[str] = []
    for entry in entries:
        payload = getattr(entry, "payload", None)
        if not isinstance(payload, dict):
            continue
        kind = getattr(entry, "kind_value", getattr(entry, "kind", None))
        kind = getattr(kind, "value", kind)
        served: Any = None
        if kind == "usage":
            served = payload.get("served_model")
        elif kind == "event" and payload.get("type") == "trace.llm_call":
            data = payload.get("data")
            if (
                isinstance(data, dict)
                and data.get("is_error") is not True
                and not data.get("error_code")
            ):
                served = data.get("served_model")
        if isinstance(served, str) and served:
            out.append(served)
    return out


class ReplayScenario(BaseModel):
    """One offline deterministic tape replay scenario."""

    id: str
    description: str = ""
    entries: list[dict[str, Any]]
    active_leaf_id: int | None = None
    pruned_before_id: int = 0
    protected_tools: list[str] = Field(default_factory=list)
    feedback: list[dict[str, Any]] = Field(default_factory=list)
    expectation: ReplayExpectation = Field(default_factory=ReplayExpectation)


class ReplayScenarioResult(BaseModel):
    """Outcome of executing one offline replay scenario."""

    scenario_id: str
    passed: bool
    failures: list[str] = Field(default_factory=list)
    projected_entry_ids: list[int] = Field(default_factory=list)
    detected_failures: list[FailureKind] = Field(default_factory=list)


class ReplayReport(BaseModel):
    """Aggregated outcome of an offline deterministic tape replay suite."""

    suite_name: str
    total: int
    passed: int
    failed: int
    duration_ms: float
    results: list[ReplayScenarioResult] = Field(default_factory=list)

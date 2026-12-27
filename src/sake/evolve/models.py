"""UI-agnostic Pydantic JSON DTOs for the offline evolution loop."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field

from sake.eval.models import EvalCase, FailureKind


class EvolutionTier(StrEnum):
    """Tiers open to evolution; Tier 2 extension code generation stays deferred."""

    TIER1_LESSON = "tier1_lesson"
    TIER1_SKILL = "tier1_skill"
    TIER1_PROMPT_PACK = "tier1_prompt_pack"
    TIER3_CODE_PR = "tier3_code_pr"


class ProposalStatus(StrEnum):
    """Lifecycle states of an ``EvolutionProposal``."""

    DRAFT = "draft"
    GATE_FAILED = "gate_failed"
    PENDING_APPROVAL = "pending_approval"
    PROMOTED = "promoted"
    TRIAL_ACTIVE = "trial_active"
    REJECTED = "rejected"
    ROLLED_BACK = "rolled_back"


class FilePatch(BaseModel):
    """One workspace-relative file change carried by a proposal."""

    rel_path: str
    operation: Literal["create", "update", "delete"]
    content: str | None = None
    expected_sha256: str | None = None


class FailureCluster(BaseModel):
    """Cross-session aggregation of one ``(failure_kind, tool_name, signature)`` key."""

    cluster_id: str
    failure_kind: FailureKind
    tool_name: str | None = None
    signature: str
    hit_count: int
    session_ids: list[str]
    sample_entry_ids: list[tuple[str, int]] = Field(default_factory=list)
    feedback_ids: list[str] = Field(default_factory=list)


class EvolutionProposal(BaseModel):
    """A drafted evolution candidate with its reproducible regression case."""

    id: str
    created_at: datetime
    tier: EvolutionTier
    status: ProposalStatus = ProposalStatus.DRAFT
    cluster: FailureCluster
    title: str
    rationale: str
    regression_case: EvalCase
    patches: list[FilePatch] = Field(default_factory=list)
    lesson_slug: str | None = None
    lesson_objective: str | None = None
    lesson_fact: str | None = None
    lesson_tags: list[str] = Field(default_factory=list)
    source_session_ids: list[str] = Field(default_factory=list)


class GateCheckResult(BaseModel):
    """Outcome of one named ``ImmutableGate`` check."""

    name: str
    passed: bool
    detail: str = ""


class GateVerdict(BaseModel):
    """Full ``ImmutableGate`` verdict for one proposal."""

    proposal_id: str
    passed: bool
    checked_at: datetime
    checks: list[GateCheckResult]
    baseline_pass_rate: float
    candidate_pass_rate: float
    golden_regressions: list[str] = Field(default_factory=list)
    holdout_regressions: list[str] = Field(default_factory=list)
    cost_ratio: float | None = 1.0
    avg_steps_ratio: float | None = 1.0
    blocked_paths: list[str] = Field(default_factory=list)
    anti_gaming_hits: list[str] = Field(default_factory=list)
    summary: str = ""


class PromotionResult(BaseModel):
    """Result of promoting (or trialing) a gate-passed proposal."""

    revision_id: str
    proposal_id: str
    tier: EvolutionTier
    status: ProposalStatus
    snapshot_dir: str | None = None
    applied_paths: list[str] = Field(default_factory=list)
    branch_name: str | None = None
    pr_url: str | None = None
    requires_reload: bool = False
    message: str = ""


class DriftAlert(BaseModel):
    """Same-profile, same-model failure-rate drift detected by the monitor."""

    revision_id: str
    proposal_id: str
    profile: str | None
    model: str | None
    failure_kind: FailureKind
    sample_sessions: int
    baseline_rate: float
    current_rate: float
    recommended_action: Literal["ok", "warn_rollback", "auto_rollback"]
    detail: str = ""

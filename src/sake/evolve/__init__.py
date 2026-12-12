"""Public exports for the ``sake.evolve`` offline self-iteration loop."""

from sake.evolve.anti_gaming import (
    measure_proposal_artifact_chars,
    scan_proposal_anti_gaming,
    scan_text_anti_gaming,
)
from sake.evolve.candidates import (
    DEFAULT_MAX_ARTIFACT_CHARS,
    CandidateError,
    build_regression_case,
    draft_proposal,
    sanitize_patches,
    sanitize_text,
    validate_candidate,
)
from sake.evolve.distiller import (
    Distiller,
    DistillerConfig,
    cluster_id,
    cluster_signature,
)
from sake.evolve.gate import (
    IMMUTABLE_PATHS,
    GatePolicy,
    ImmutableGate,
    find_blocked_immutable_paths,
    normalize_repo_path,
)
from sake.evolve.models import (
    DriftAlert,
    EvolutionProposal,
    EvolutionTier,
    FailureCluster,
    FilePatch,
    GateCheckResult,
    GateVerdict,
    PromotionResult,
    ProposalStatus,
)
from sake.evolve.monitor import check_drift
from sake.evolve.promoter import OnPromotedHook, PrCreator, Promoter, PromotionError
from sake.evolve.sandbox_lab import (
    LabError,
    LabExperimentResult,
    RepoGateRunner,
    SandboxLab,
    default_repo_gate_runner,
)

__all__ = [
    "DEFAULT_MAX_ARTIFACT_CHARS",
    "IMMUTABLE_PATHS",
    "CandidateError",
    "Distiller",
    "DistillerConfig",
    "DriftAlert",
    "EvolutionProposal",
    "EvolutionTier",
    "FailureCluster",
    "FilePatch",
    "GateCheckResult",
    "GatePolicy",
    "GateVerdict",
    "ImmutableGate",
    "LabError",
    "LabExperimentResult",
    "OnPromotedHook",
    "PrCreator",
    "Promoter",
    "PromotionError",
    "PromotionResult",
    "ProposalStatus",
    "RepoGateRunner",
    "SandboxLab",
    "build_regression_case",
    "check_drift",
    "cluster_id",
    "cluster_signature",
    "default_repo_gate_runner",
    "draft_proposal",
    "find_blocked_immutable_paths",
    "measure_proposal_artifact_chars",
    "normalize_repo_path",
    "sanitize_patches",
    "sanitize_text",
    "scan_proposal_anti_gaming",
    "scan_text_anti_gaming",
    "validate_candidate",
]

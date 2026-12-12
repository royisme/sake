"""Public exports for the ``sake.eval`` dual-layer evaluation harness."""

from sake.eval.feedback import FeedbackRecord, FileFeedbackStore
from sake.eval.metrics import (
    build_eval_report,
    diff_reports,
    estimate_pass_at_k,
    summarize_case,
)
from sake.eval.models import (
    BaselineDiff,
    CaseSummary,
    CaseTrialResult,
    DeterministicCheck,
    EvalBudget,
    EvalCase,
    EvalGroup,
    EvalReport,
    EvalSuite,
    FailureKind,
    FailureTag,
    ReplayExpectation,
    ReplayReport,
    ReplayScenario,
    ReplayScenarioResult,
)
from sake.eval.replay import run_replay_file, run_replay_scenario, run_replay_suite
from sake.eval.report_store import EvalTrendPoint, FileEvalReportStore
from sake.eval.runner import EvalRunner, ProviderFactory, evaluate_checks
from sake.eval.suite import filter_eval_cases, load_eval_suite, parse_suite_text
from sake.eval.taxonomy import FailureTaxonomy

__all__ = [
    "BaselineDiff",
    "CaseSummary",
    "CaseTrialResult",
    "DeterministicCheck",
    "EvalBudget",
    "EvalCase",
    "EvalGroup",
    "EvalReport",
    "EvalRunner",
    "EvalSuite",
    "EvalTrendPoint",
    "FailureKind",
    "FailureTag",
    "FailureTaxonomy",
    "FeedbackRecord",
    "FileEvalReportStore",
    "FileFeedbackStore",
    "ProviderFactory",
    "ReplayExpectation",
    "ReplayReport",
    "ReplayScenario",
    "ReplayScenarioResult",
    "build_eval_report",
    "diff_reports",
    "estimate_pass_at_k",
    "evaluate_checks",
    "filter_eval_cases",
    "load_eval_suite",
    "parse_suite_text",
    "run_replay_file",
    "run_replay_scenario",
    "run_replay_suite",
    "summarize_case",
]

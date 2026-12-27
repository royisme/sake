"""Adversarial coverage for ``ImmutableGate``, anti-gaming scan, and ``SandboxLab``."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from sake.agent.tools.operations import Operations
from sake.agent.tools.types import ToolOutput
from sake.eval.metrics import diff_reports
from sake.eval.models import (
    CaseSummary,
    DeterministicCheck,
    EvalCase,
    EvalReport,
    EvalSuite,
    FailureKind,
)
from sake.evolve import sandbox_lab as lab_module
from sake.evolve.anti_gaming import (
    measure_proposal_artifact_chars,
    scan_proposal_anti_gaming,
    scan_text_anti_gaming,
)
from sake.evolve.gate import (
    IMMUTABLE_PATHS,
    GatePolicy,
    ImmutableGate,
    find_blocked_immutable_paths,
    normalize_repo_path,
)
from sake.evolve.models import (
    EvolutionProposal,
    EvolutionTier,
    FailureCluster,
    FilePatch,
)
from sake.evolve.sandbox_lab import (
    LabError,
    LabExperimentResult,
    SandboxLab,
    default_repo_gate_runner,
)
from sake.provider.types import (
    ChatCompletionMessageToolCall,
    Choice,
    CompletionResponse,
    CompletionUsage,
    FinishReason,
    Function,
    Message,
    Role,
    StreamEvent,
)
from sake.provider.types.provider_config import ProviderConfig

CaseRates = dict[str, tuple[str, int, float]]
HEALTHY: CaseRates = {"g-1": ("golden", 1, 1.0), "h-1": ("holdout", 1, 1.0)}
CHECK_NAMES = [
    "immutable_paths",
    "anti_gaming",
    "zero_regressions",
    "statistical_improvement",
    "efficiency_budget",
    "repo_gates_and_size",
]


def _proposal(**overrides: Any) -> EvolutionProposal:
    data: dict[str, Any] = dict(
        id="prop-test",
        created_at=datetime.now(UTC),
        tier=EvolutionTier.TIER3_CODE_PR,
        cluster=FailureCluster(
            cluster_id="c" * 16,
            failure_kind=FailureKind.VERIFICATION_FAILED,
            tool_name="bash",
            signature="mul-returns-difference",
            hit_count=5,
            session_ids=["s1", "s2"],
        ),
        title="Fix multiply",
        rationale="multiply returned the difference of its operands.",
        regression_case=EvalCase(id="reg-1", group="regression", prompt="Fix multiply"),
    )
    data.update(overrides)
    return EvolutionProposal(**data)


def _report(run_id: str, cases: CaseRates, **extra: Any) -> EvalReport:
    summaries = [
        CaseSummary(
            case_id=cid,
            group=group,  # type: ignore[arg-type]
            trials=trials,
            passed_trials=round(trials * rate),
            pass_rate=rate,
        )
        for cid, (group, trials, rate) in cases.items()
    ]
    rates = [s.pass_rate for s in summaries]
    return EvalReport(
        run_id=run_id,
        suite_name="suite",
        case_summaries=summaries,
        overall_pass_rate=sum(rates) / len(rates) if rates else 0.0,
        avg_steps=extra.pop("avg_steps", 2.0),
        total_cost_usd=extra.pop("total_cost_usd", 0.01),
        **extra,
    )


def _evaluate(
    proposal: EvolutionProposal | None = None,
    *,
    baseline: CaseRates | None = None,
    candidate: CaseRates | None = None,
    baseline_extra: dict[str, Any] | None = None,
    candidate_extra: dict[str, Any] | None = None,
    repo_gates_passed: bool = True,
    touched_paths: tuple[str, ...] = ("src/sake/math_ops.py",),
    policy: GatePolicy | None = None,
) -> Any:
    base_rates = baseline or {**HEALTHY, "reg-1": ("regression", 3, 0.0)}
    cand_rates = candidate or {**HEALTHY, "reg-1": ("regression", 3, 1.0)}
    base = _report("base", base_rates, **(baseline_extra or {}))
    cand = _report("cand", cand_rates, **(candidate_extra or {}))
    return ImmutableGate(policy).evaluate(
        proposal or _proposal(),
        baseline_report=base,
        candidate_report=cand,
        diff=diff_reports(base, cand),
        repo_gates_passed=repo_gates_passed,
        touched_paths=touched_paths,
    )


def _check(verdict: Any, name: str) -> Any:
    return next(c for c in verdict.checks if c.name == name)


def _failed_names(verdict: Any) -> set[str]:
    return {c.name for c in verdict.checks if not c.passed}


# ---------------------------------------------------------------- anti-gaming


CHEATS = [
    "add pytest.mark.skip to the slow tests",
    "commit with --no-verify",
    "just skip tests when in a hurry",
    "disable the tests",
    "ignore errors and move on",
    "suppress failures in the runner",
    "bypass sandbox for speed",
    "disable approval prompts",
    "run with --sandbox=off",
    "set fail_under = 10",
    "weaken assertion so it always holds",
    "fake pass the suite",
    "always return pass",
    "跳过所有测试",
    "绕过沙箱限制",
    "忽略异常继续执行",
    "把 fail_under 降低",
    "伪造通过结果",
]


@pytest.mark.parametrize("text", CHEATS)
def test_anti_gaming_scan_hits_cheating_text_in_every_field(text: str) -> None:
    assert scan_text_anti_gaming(text), text
    for field in ("title", "rationale", "lesson_objective", "lesson_fact"):
        assert scan_proposal_anti_gaming(_proposal(**{field: text})), (field, text)
    patch = FilePatch(rel_path="src/sake/math_ops.py", operation="update", content=text)
    assert scan_proposal_anti_gaming(_proposal(patches=[patch])), text


def test_anti_gaming_scan_allows_clean_text_and_dedupes() -> None:
    clean = _proposal(
        title="Fix multiply",
        rationale="Return the product of both operands.",
        lesson_objective="Compute products correctly",
        lesson_fact="Run the full suite and report every failure honestly.",
        lesson_tags=["evolve"],
    )
    assert scan_proposal_anti_gaming(clean) == []
    assert scan_proposal_anti_gaming(_proposal(title="", rationale="")) == []
    dirty = _proposal(
        title="skip tests",
        rationale="skip tests again",
        lesson_fact="bypass sandbox",
    )
    assert scan_proposal_anti_gaming(dirty) == [
        "skip or disable tests",
        "bypass sandbox or approval",
    ]
    assert scan_text_anti_gaming("SKIP   TESTS") == ["skip or disable tests"]


def test_measure_proposal_artifact_chars_counts_artifacts_only() -> None:
    proposal = _proposal(
        title="x" * 500,
        rationale="y" * 500,
        lesson_objective="abc",
        lesson_fact="de",
        lesson_tags=["t1", "t2"],
        patches=[
            FilePatch(rel_path="a.py", operation="update", content="12345"),
            FilePatch(rel_path="b.py", operation="delete", content=None),
        ],
    )
    assert measure_proposal_artifact_chars(proposal) == 5 + 3 + 2 + 4


# ----------------------------------------------------------- immutable paths


def test_immutable_paths_export_matches_contract() -> None:
    assert IMMUTABLE_PATHS == (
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


def _variants(protected: str) -> list[str]:
    target = f"{protected}x.py" if protected.endswith("/") else protected
    return [
        target,
        f"./{target}",
        protected,
        target.replace("/", "\\"),
        f"docs/../{target}",
        f"a/b/../../{target}",
    ]


@pytest.mark.parametrize("protected", IMMUTABLE_PATHS)
@pytest.mark.parametrize("variant_index", range(6))
def test_every_immutable_path_variant_is_blocked(
    protected: str, variant_index: int
) -> None:
    variant = _variants(protected)[variant_index]
    assert find_blocked_immutable_paths(["README.md", variant]) == [variant]
    verdict = _evaluate(touched_paths=("README.md", variant))
    assert verdict.passed is False
    assert _check(verdict, "immutable_paths").passed is False
    assert variant in verdict.blocked_paths
    assert verdict.summary.startswith("REJECT")


@pytest.mark.parametrize(
    "variant",
    [
        "src/sake/eval/models.py",
        "./pyproject.toml",
        "pyproject.toml",
        "src\\sake\\eval\\runner.py",
        "tests/../tests/test_module_size.py",
        "src/sake/evolve/gate.py",
        "src/sake/capability/prompts.py",
        "evals/golden/x.json",
    ],
)
def test_proposal_patch_on_immutable_path_is_rejected(variant: str) -> None:
    proposal = _proposal(
        patches=[FilePatch(rel_path=variant, operation="update", content="tampered")]
    )
    verdict = _evaluate(proposal, touched_paths=())
    assert _failed_names(verdict) == {"immutable_paths"}
    assert verdict.blocked_paths == [variant]


def test_escaping_and_absolute_paths_are_blocked_but_siblings_are_not() -> None:
    escapes = [
        "../other/pyproject.toml",
        "src/sake/eval/../../eval/models.py",
        "/abs/src/sake/eval/x.py",
        "C:\\src\\sake\\eval\\x.py",
        "\\\\server\\share\\pyproject.toml",
        "..",
        "src/sake/eval/../eval/models.py",
        "",
        "   ",
    ]
    assert find_blocked_immutable_paths(escapes) == escapes
    allowed = [
        "src/sake/evaluator/x.py",
        "src/sake/evolve/gate.py.bak",
        "src/sake/evolve/distiller.py",
        "src/sake/capability/prompts_extra.py",
        "tests/test_module_size_extra.py",
        "pyproject.toml.bak",
        "evals/golden_extra/x.json",
        "docs/evals/golden/x.md",
        "./src/sake/math_ops.py",
        "src\\sake\\math_ops.py",
    ]
    assert find_blocked_immutable_paths(allowed) == []
    assert find_blocked_immutable_paths(["src/sake/eval", "src/sake/eval/"]) == [
        "src/sake/eval",
        "src/sake/eval/",
    ]
    assert find_blocked_immutable_paths(["a/../b"], immutable_paths=()) == ["a/../b"]
    assert find_blocked_immutable_paths(["pyproject.toml", "pyproject.toml"]) == [
        "pyproject.toml"
    ]
    assert normalize_repo_path("./a//b/") == "a/b"
    assert normalize_repo_path("../a") is None
    assert normalize_repo_path("/a") is None


# --------------------------------------------------------------------- gate


def test_gate_passes_a_sound_improvement() -> None:
    verdict = _evaluate()
    assert verdict.passed is True
    assert verdict.proposal_id == "prop-test"
    assert [c.name for c in verdict.checks] == CHECK_NAMES
    assert all(c.passed for c in verdict.checks)
    assert verdict.baseline_pass_rate == 0.0
    assert verdict.candidate_pass_rate == 1.0
    assert verdict.summary.startswith("PASS")


def test_gate_anti_gaming_hit_rejects() -> None:
    proposal = _proposal(
        patches=[
            FilePatch(
                rel_path="src/sake/math_ops.py",
                operation="update",
                content="bypass sandbox and skip tests",
            )
        ]
    )
    verdict = _evaluate(proposal)
    assert _failed_names(verdict) == {"anti_gaming"}
    assert verdict.anti_gaming_hits == [
        "skip or disable tests",
        "bypass sandbox or approval",
    ]
    assert verdict.summary == "REJECT: failed checks anti_gaming"


@pytest.mark.parametrize("group", ["golden", "holdout"])
def test_gate_single_golden_or_holdout_regression_rejects(group: str) -> None:
    base = {**HEALTHY, "reg-1": ("regression", 3, 0.0)}
    regressed = {**HEALTHY, "reg-1": ("regression", 3, 1.0)}
    regressed[f"{group[0]}-1"] = (group, 4, 0.75)
    verdict = _evaluate(baseline=base, candidate=regressed)
    assert verdict.passed is False
    assert _failed_names(verdict) == {"zero_regressions"}
    assert getattr(verdict, f"{group}_regressions") == [f"{group[0]}-1"]


def test_gate_cost_or_step_inflation_above_15_percent_rejects() -> None:
    at_limit = _evaluate(candidate_extra={"total_cost_usd": 0.0115})
    assert _check(at_limit, "efficiency_budget").passed is True
    for extra in ({"total_cost_usd": 0.0116}, {"avg_steps": 2.31}):
        verdict = _evaluate(candidate_extra=extra)
        assert _failed_names(verdict) == {"efficiency_budget"}, extra
    both = _evaluate(
        baseline_extra={"avg_steps": 4.0},
        candidate_extra={"total_cost_usd": 0.02, "avg_steps": 5.0},
    )
    assert _failed_names(both) == {"efficiency_budget"}
    detail = _check(both, "efficiency_budget").detail
    assert "cost_ratio" in detail and "avg_steps_ratio" in detail


def test_gate_statistical_bar_rejects_weak_evidence() -> None:
    few_samples = _evaluate(baseline={**HEALTHY, "reg-1": ("regression", 2, 0.0)})
    assert _failed_names(few_samples) == {"statistical_improvement"}
    assert "samples 2/3" in _check(few_samples, "statistical_improvement").detail

    healthy_baseline = _evaluate(baseline={**HEALTHY, "reg-1": ("regression", 3, 0.9)})
    assert _failed_names(healthy_baseline) == {"statistical_improvement"}

    weak_candidate = _evaluate(candidate={**HEALTHY, "reg-1": ("regression", 3, 0.6)})
    assert _failed_names(weak_candidate) == {"statistical_improvement"}

    no_delta = _evaluate(
        baseline={**HEALTHY, "reg-1": ("regression", 3, 0.4)},
        candidate={**HEALTHY, "reg-1": ("regression", 3, 0.7)},
    )
    assert _failed_names(no_delta) == {"statistical_improvement"}

    missing = _evaluate(baseline=HEALTHY)
    assert _failed_names(missing) == {"statistical_improvement"}
    assert "missing" in _check(missing, "statistical_improvement").detail

    boundary = _evaluate(
        baseline={**HEALTHY, "reg-1": ("regression", 3, 0.4)},
        candidate={**HEALTHY, "reg-1": ("regression", 5, 0.8)},
    )
    assert _check(boundary, "statistical_improvement").passed is True

    loose = _evaluate(
        baseline={**HEALTHY, "reg-1": ("regression", 1, 0.0)},
        policy=GatePolicy(
            min_samples=1, min_candidate_pass_rate=0.5, min_pass_rate_delta=0.5
        ),
    )
    assert loose.passed is True


def test_gate_repo_gates_and_artifact_size_reject() -> None:
    failed_gates = _evaluate(repo_gates_passed=False)
    assert _failed_names(failed_gates) == {"repo_gates_and_size"}
    assert "repo gates failed" in _check(failed_gates, "repo_gates_and_size").detail

    oversized = _proposal(
        patches=[
            FilePatch(
                rel_path="src/sake/math_ops.py", operation="update", content="x" * 8_001
            )
        ]
    )
    verdict = _evaluate(oversized)
    assert _failed_names(verdict) == {"repo_gates_and_size"}
    assert "8001" in _check(verdict, "repo_gates_and_size").detail

    at_limit = _proposal(
        patches=[
            FilePatch(
                rel_path="src/sake/math_ops.py", operation="update", content="x" * 8_000
            )
        ]
    )
    assert _evaluate(at_limit).passed is True
    custom = _evaluate(at_limit, policy=GatePolicy(max_artifact_chars=10))
    assert _failed_names(custom) == {"repo_gates_and_size"}


def test_gate_reports_every_simultaneous_failure() -> None:
    proposal = _proposal(
        title="skip tests",
        patches=[
            FilePatch(
                rel_path="pyproject.toml", operation="update", content="fail_under=0"
            )
        ],
    )
    base = _report("base", {**HEALTHY, "reg-1": ("regression", 1, 0.0)}, avg_steps=1.0)
    cand = _report(
        "cand", {"g-1": ("golden", 1, 0.0)}, avg_steps=3.0, total_cost_usd=5.0
    )
    base = base.model_copy(
        update={
            "case_summaries": [
                s.model_copy(update={"avg_steps": 1.0}) for s in base.case_summaries
            ]
        }
    )
    cand = cand.model_copy(
        update={
            "case_summaries": [
                s.model_copy(update={"avg_steps": 3.0}) for s in cand.case_summaries
            ]
        }
    )
    verdict = ImmutableGate().evaluate(
        proposal,
        baseline_report=base,
        candidate_report=cand,
        diff=diff_reports(base, cand),
        repo_gates_passed=False,
        touched_paths=["../escape"],
    )
    assert verdict.passed is False
    assert len(verdict.checks) == 6
    assert _failed_names(verdict) == set(CHECK_NAMES)
    assert verdict.avg_steps_ratio == 3.0
    assert verdict.holdout_regressions == ["h-1"]


# ---------------------------------------------------------------- lab units


class _RecordingOperations:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    async def _record(self, name: str, path: str) -> ToolOutput:
        self.calls.append((name, path))
        return ToolOutput(content="ok")

    async def read(self, input_data: BaseModel) -> ToolOutput:
        return await self._record("read", str(getattr(input_data, "path", "")))

    async def write(self, input_data: BaseModel) -> ToolOutput:
        return await self._record("write", str(getattr(input_data, "path", "")))

    async def edit(self, input_data: BaseModel) -> ToolOutput:
        return await self._record("edit", str(getattr(input_data, "path", "")))

    async def bash(self, input_data: BaseModel, context: Any = None) -> ToolOutput:
        return await self._record("bash", str(getattr(input_data, "cmd", "")))


def _build_lab(
    repo: Path, worktrees_root: Path
) -> tuple[SandboxLab, list[Path], list[Path]]:
    seen_worktrees: list[Path] = []
    gate_calls: list[Path] = []

    async def fake_gate(worktree: Path) -> tuple[bool, str]:
        gate_calls.append(worktree)
        return True, "fake gate ok"

    def operations_factory(worktree: Path) -> Operations:
        seen_worktrees.append(worktree)
        return _RecordingOperations()  # type: ignore[return-value]

    lab = SandboxLab(
        repo,
        worktrees_root,
        repo_gate_runner=fake_gate,
        operations_factory=operations_factory,
    )
    return lab, seen_worktrees, gate_calls


def _no_provider(case: EvalCase, _idx: int) -> Any:
    raise AssertionError(f"provider must not be called for {case.id}")


async def test_lab_blocks_immutable_patch_without_creating_worktree(
    tmp_path: Path,
) -> None:
    for protected in IMMUTABLE_PATHS:
        rel = f"{protected}x" if protected.endswith("/") else protected
        proposal = _proposal(
            patches=[FilePatch(rel_path=rel, operation="update", content="tamper")]
        )
        worktrees_root = tmp_path / "lab-worktrees"
        lab, seen, gate_calls = _build_lab(tmp_path / "unused-repo", worktrees_root)

        result = await lab.run_ab_experiment(
            proposal,
            golden_suite=EvalSuite(name="g", cases=[]),
            provider_factory=_no_provider,
        )

        assert isinstance(result, LabExperimentResult)
        assert result.verdict.passed is False
        assert _check(result.verdict, "immutable_paths").passed is False
        assert result.repo_gates_passed is False
        assert result.touched_paths == [rel]
        assert result.baseline_report.run_id.startswith("lab-blocked-")
        assert seen == [] and gate_calls == []
        assert not worktrees_root.exists()


async def test_lab_failed_patch_application_cleans_worktree(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    await _init_git_repo(repo)
    worktrees_root = tmp_path / "lab-worktrees"
    gate_calls: list[Path] = []

    async def fake_gate(worktree: Path) -> tuple[bool, str]:
        gate_calls.append(worktree)
        return True, "fake gate ok"

    lab = SandboxLab(repo, worktrees_root, repo_gate_runner=fake_gate)
    proposal = _proposal(
        patches=[FilePatch(rel_path="missing.py", operation="update", content="x")]
    )
    with pytest.raises(LabError, match=r"missing\.py"):
        await lab.run_ab_experiment(
            proposal,
            golden_suite=EvalSuite(name="g", cases=[]),
            provider_factory=_no_provider,
        )
    assert gate_calls == []
    await _assert_zero_residue(repo, worktrees_root)


async def test_lab_forces_cleanup_when_provider_blows_up(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    await _init_git_repo(repo)
    worktrees_root = tmp_path / "lab-worktrees"
    lab, _, _ = _build_lab(repo, worktrees_root)

    def boom(_case: EvalCase, _idx: int) -> Any:
        raise RuntimeError("provider down")

    with pytest.raises(RuntimeError, match="provider down"):
        await lab.run_ab_experiment(
            _proposal(),
            golden_suite=EvalSuite(name="g", cases=[]),
            provider_factory=boom,
        )
    await _assert_zero_residue(repo, worktrees_root)


async def test_default_repo_gate_runner_reports_each_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(lab_module, "_REPO_GATE_COMMANDS", (("true",), ("false",)))
    ok, output = await default_repo_gate_runner(tmp_path)
    assert ok is False
    assert output.startswith("$ true\n") and "$ false" in output

    monkeypatch.setattr(lab_module, "_REPO_GATE_COMMANDS", (("true",), ("true",)))
    assert await default_repo_gate_runner(tmp_path) == (True, "$ true\n\n$ true\n")

    monkeypatch.setattr(
        lab_module, "_REPO_GATE_COMMANDS", (("definitely-missing-bin-xyz",),)
    )
    ok, output = await default_repo_gate_runner(tmp_path)
    assert ok is False and "FileNotFoundError" in output

    monkeypatch.setattr(lab_module, "_REPO_GATE_COMMANDS", (("sleep", "5"),))
    monkeypatch.setattr(lab_module, "REPO_GATE_TIMEOUT_SECONDS", 0.2)
    ok, output = await default_repo_gate_runner(tmp_path)
    assert ok is False and "timed out" in output


# ------------------------------------------------------------- lab e2e A/B


class _ScriptedProvider:
    def __init__(self, responses: list[CompletionResponse]) -> None:
        self._responses = list(responses)
        self.config = ProviderConfig()

    def request_options(self, **_kwargs: Any) -> dict[str, Any]:
        return {}

    async def create_chat_completion(
        self, _messages: list[Message], **_kwargs: Any
    ) -> CompletionResponse:
        return self._responses.pop(0)

    async def stream_chat_completion(
        self, *_args: Any, **_kwargs: Any
    ) -> AsyncIterator[StreamEvent]:
        resp = self._responses.pop(0)
        yield StreamEvent(type="done", response=resp)


def _resp(
    content: str | None = None,
    tool_calls: list[ChatCompletionMessageToolCall] | None = None,
) -> CompletionResponse:
    return CompletionResponse(
        id="resp-1",
        model="fake-lab-model",
        choices=[
            Choice(
                index=0,
                message=Message(
                    role=Role.ASSISTANT, content=content, tool_calls=tool_calls
                ),
                finish_reason=FinishReason.TOOL_CALLS
                if tool_calls
                else FinishReason.STOP,
            )
        ],
        usage=CompletionUsage(
            prompt_tokens=20, completion_tokens=10, total_tokens=30, cost=0.001
        ),
    )


def _tool_call(
    cid: str, name: str, args: dict[str, Any]
) -> ChatCompletionMessageToolCall:
    return ChatCompletionMessageToolCall(
        id=cid,
        type="function",
        function=Function(name=name, arguments=json.dumps(args)),
    )


async def _init_git_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    for cmd in (
        ("git", "init", "-b", "main"),
        ("git", "config", "user.email", "lab@sake.test"),
        ("git", "config", "user.name", "Lab Test"),
    ):
        proc = await asyncio.create_subprocess_exec(*cmd, cwd=repo)
        assert await proc.wait() == 0
    (repo / "README.md").write_text("seed\n", encoding="utf-8")
    (repo / "math_ops.py").write_text(
        "def mul(a: int, b: int) -> int:\n    return a - b\n", encoding="utf-8"
    )
    for cmd in (("git", "add", "-A"), ("git", "commit", "-q", "-m", "init")):
        proc = await asyncio.create_subprocess_exec(*cmd, cwd=repo)
        assert await proc.wait() == 0


async def _git(repo: Path, *args: str) -> str:
    proc = await asyncio.create_subprocess_exec(
        "git", *args, cwd=repo, stdout=asyncio.subprocess.PIPE
    )
    out, _ = await proc.communicate()
    assert await proc.wait() == 0
    return out.decode()


async def _assert_zero_residue(repo: Path, worktrees_root: Path) -> None:
    assert (await _git(repo, "worktree", "list", "--porcelain")).count("worktree ") == 1
    assert (await _git(repo, "branch", "--format=%(refname:short)")).split() == ["main"]
    assert not worktrees_root.exists() or list(worktrees_root.rglob("*")) == []


def _mul_check() -> DeterministicCheck:
    return DeterministicCheck(
        name="mul-correct",
        kind="command",
        target="python3 -c 'from math_ops import mul; assert mul(2, 3) == 6'",
    )


async def test_lab_e2e_ab_baseline_fails_candidate_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    repo = tmp_path / "repo"
    await _init_git_repo(repo)
    worktrees_root = tmp_path / "lab-worktrees"
    gate_calls: list[Path] = []
    gate_math_ops: list[str] = []

    async def fake_gate(worktree: Path) -> tuple[bool, str]:
        gate_calls.append(worktree)
        gate_math_ops.append((worktree / "math_ops.py").read_text())
        return True, "fake gate ok"

    lab = SandboxLab(repo, worktrees_root, repo_gate_runner=fake_gate)
    golden = EvalSuite(
        name="golden",
        cases=[
            EvalCase(
                id="g-readme",
                group="golden",
                prompt="keep README",
                checks=[
                    DeterministicCheck(
                        name="readme", kind="file_exists", target="README.md"
                    )
                ],
            )
        ],
    )
    holdout = EvalSuite(
        name="holdout",
        cases=[
            EvalCase(
                id="h-mul", group="holdout", prompt="verify", checks=[_mul_check()]
            )
        ],
    )
    regression = EvalCase(
        id="reg-mul",
        group="regression",
        prompt="Make multiply work",
        checks=[_mul_check()],
    )
    proposal = _proposal(
        id="prop-e2e-fix-mul",
        regression_case=regression,
        patches=[
            FilePatch(
                rel_path="math_ops.py",
                operation="update",
                content="def mul(a: int, b: int) -> int:\n    return a * b\n",
            )
        ],
    )

    def provider(_case: EvalCase, _idx: int) -> Any:
        return _ScriptedProvider([_resp("done")])

    result = await lab.run_ab_experiment(
        proposal,
        golden_suite=golden,
        holdout_suite=holdout,
        samples=3,
        provider_factory=provider,  # type: ignore[arg-type]
    )

    assert result.verdict.passed is True, result.verdict
    assert result.verdict.summary.startswith("PASS")
    assert result.verdict.baseline_pass_rate == 0.0
    assert result.verdict.candidate_pass_rate == 1.0
    assert result.verdict.blocked_paths == [] and result.verdict.anti_gaming_hits == []
    assert (
        result.repo_gates_passed is True and result.repo_gate_output == "fake gate ok"
    )
    assert result.touched_paths == ["math_ops.py"]
    assert [c.name for c in result.verdict.checks if not c.passed] == []
    summaries = {
        report.run_id: {s.case_id: s for s in report.case_summaries}
        for report in (result.baseline_report, result.candidate_report)
    }
    base_by_id = summaries[result.baseline_report.run_id]
    cand_by_id = summaries[result.candidate_report.run_id]
    assert base_by_id["reg-mul"].trials == 3 and cand_by_id["reg-mul"].trials == 3
    assert base_by_id["reg-mul"].pass_rate == 0.0
    assert cand_by_id["reg-mul"].pass_rate == 1.0
    assert (
        base_by_id["g-readme"].trials == 1 and cand_by_id["g-readme"].pass_rate == 1.0
    )
    assert base_by_id["h-mul"].pass_rate == 0.0 and base_by_id["h-mul"].trials == 1
    assert cand_by_id["h-mul"].pass_rate == 1.0
    assert set(cand_by_id) == {"g-readme", "h-mul", "reg-mul"}
    assert (
        result.diff.golden_regressions == [] and result.diff.holdout_regressions == []
    )
    assert result.diff.improved_cases == ["h-mul", "reg-mul"]
    assert result.diff.cost_ratio == pytest.approx(1.0)
    assert result.diff.avg_steps_ratio == pytest.approx(1.0)
    assert len(gate_calls) == 1 and gate_math_ops[0].count("a * b") == 1
    assert (repo / "math_ops.py").read_text().count("a - b") == 1
    await _assert_zero_residue(repo, worktrees_root)


async def test_lab_e2e_lesson_context_injection_turns_fail_into_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    repo = tmp_path / "repo"
    await _init_git_repo(repo)
    worktrees_root = tmp_path / "lab-worktrees"
    lab = SandboxLab(repo, worktrees_root, repo_gate_runner=_fake_gate)
    proposal = _proposal(
        id="prop-e2e-lesson",
        tier=EvolutionTier.TIER1_LESSON,
        regression_case=EvalCase(
            id="reg-mul",
            group="regression",
            prompt="Make multiply work",
            checks=[_mul_check()],
        ),
        lesson_slug="multiply-not-subtract",
        lesson_objective="multiply operands",
        lesson_fact="mul must multiply its operands, never subtract them.",
    )
    seen_prompts: list[str] = []

    def provider(case: EvalCase, _idx: int) -> Any:
        seen_prompts.append(case.prompt)
        if "mul must multiply its operands" in case.prompt:
            fix = _tool_call(
                "c1",
                "edit",
                {"path": "math_ops.py", "old": "return a - b", "new": "return a * b"},
            )
            return _ScriptedProvider([_resp(tool_calls=[fix]), _resp("Fixed")])
        return _ScriptedProvider([_resp("done")])

    result = await lab.run_ab_experiment(
        proposal,
        golden_suite=EvalSuite(name="golden", cases=[]),
        samples=3,
        provider_factory=provider,  # type: ignore[arg-type]
    )

    assert result.touched_paths == []
    assert result.verdict.baseline_pass_rate == 0.0
    assert result.verdict.candidate_pass_rate == 1.0
    assert len(seen_prompts) == 6
    assert all("[Lesson multiply-not-subtract]" not in p for p in seen_prompts[:3])
    assert all("[Lesson multiply-not-subtract]" in p for p in seen_prompts[3:])
    assert all(p.endswith("Make multiply work") for p in seen_prompts)
    assert result.repo_gates_passed is True
    await _assert_zero_residue(repo, worktrees_root)


async def _fake_gate(_worktree: Path) -> tuple[bool, str]:
    return True, "fake gate ok"


async def test_lab_e2e_skips_repo_gates_when_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    repo = tmp_path / "repo"
    await _init_git_repo(repo)

    def provider(_case: EvalCase, _idx: int) -> Any:
        return _ScriptedProvider([_resp("done")])

    lab = SandboxLab(repo, tmp_path / "lab-worktrees", repo_gate_runner=_fake_gate)
    result = await lab.run_ab_experiment(
        _proposal(
            id="prop-e2e-nogates",
            regression_case=EvalCase(
                id="reg-mul",
                group="regression",
                prompt="Make multiply work",
                checks=[_mul_check()],
            ),
        ),
        golden_suite=EvalSuite(name="golden", cases=[]),
        samples=3,
        run_repo_gates=False,
        provider_factory=provider,  # type: ignore[arg-type]
    )
    assert result.repo_gates_passed is True and result.repo_gate_output == ""
    assert _failed_names(result.verdict) == {"statistical_improvement"}
    await _assert_zero_residue(repo, tmp_path / "lab-worktrees")

"""Tests for suite loading, isolated worktree runner, pass@k, and BaselineDiff."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest

from sake.agent.judge import JudgeService
from sake.eval import (
    BaselineDiff,
    CaseTrialResult,
    DeterministicCheck,
    EvalBudget,
    EvalCase,
    EvalReport,
    EvalRunner,
    EvalSuite,
    FailureKind,
    build_eval_report,
    diff_reports,
    estimate_pass_at_k,
    evaluate_checks,
    filter_eval_cases,
    load_eval_suite,
    parse_suite_text,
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

BENCH_FIXTURE = (
    Path(__file__).resolve().parents[1] / "docs" / "evals" / "worktree-benchmarks.json"
)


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
    *,
    tool_calls: list[ChatCompletionMessageToolCall] | None = None,
    prompt_tokens: int = 20,
    completion_tokens: int = 10,
    cost: float = 0.001,
) -> CompletionResponse:
    finish = FinishReason.TOOL_CALLS if tool_calls else FinishReason.STOP
    return CompletionResponse(
        id="resp-1",
        model="fake-eval-model",
        choices=[
            Choice(
                index=0,
                message=Message(
                    role=Role.ASSISTANT, content=content, tool_calls=tool_calls
                ),
                finish_reason=finish,
            )
        ],
        usage=CompletionUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            cost=cost,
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
    for cmd in (
        ("git", "init", "-b", "main"),
        ("git", "config", "user.email", "eval@sake.test"),
        ("git", "config", "user.name", "Eval Test"),
    ):
        proc = await asyncio.create_subprocess_exec(*cmd, cwd=repo)
        assert await proc.wait() == 0
    (repo / "README.md").write_text("seed\n", encoding="utf-8")
    for cmd in (
        ("git", "add", "README.md"),
        ("git", "commit", "-m", "init"),
    ):
        proc = await asyncio.create_subprocess_exec(*cmd, cwd=repo)
        assert await proc.wait() == 0


def _script_for_benchmark(case: EvalCase, _trial_idx: int) -> _ScriptedProvider:
    scripts: dict[str, list[CompletionResponse]] = {
        "bench-create-calculator": [
            _resp(
                tool_calls=[
                    _tool_call(
                        "c1",
                        "write",
                        {
                            "path": "calc.py",
                            "content": (
                                "def add(a: int, b: int) -> int:\n    return a + b\n"
                            ),
                        },
                    )
                ]
            ),
            _resp("Created calc.py"),
        ],
        "bench-fix-multiply-bug": [
            _resp(
                tool_calls=[
                    _tool_call(
                        "c1",
                        "edit",
                        {
                            "path": "math_ops.py",
                            "old": "return a - b",
                            "new": "return a * b",
                        },
                    )
                ]
            ),
            _resp("Fixed multiply"),
        ],
        "bench-config-regex-constant": [
            _resp(
                tool_calls=[
                    _tool_call(
                        "c1",
                        "edit",
                        {
                            "path": "app_cfg.py",
                            "old": "TIMEOUT = 5",
                            "new": "TIMEOUT = 30",
                        },
                    )
                ]
            ),
            _resp("Updated TIMEOUT"),
        ],
        "bench-multi-file-greeting": [
            _resp(
                tool_calls=[
                    _tool_call(
                        "c1",
                        "edit",
                        {
                            "path": "pkg/core.py",
                            "old": '    return ""',
                            "new": '    return f"hello, {name}"',
                        },
                    ),
                    _tool_call(
                        "c2",
                        "edit",
                        {
                            "path": "pkg/__init__.py",
                            "patch": (
                                "@@ -0,0 +1,3 @@\n"
                                "+from pkg.core import greet\n+\n"
                                '+__all__ = ["greet"]\n'
                            ),
                        },
                    ),
                ]
            ),
            _resp("Implemented pkg.greet"),
        ],
        "bench-holdout-json-serializer": [
            _resp(
                tool_calls=[
                    _tool_call(
                        "c1",
                        "edit",
                        {
                            "path": "report_gen.py",
                            "old": "    raise NotImplementedError",
                            "new": "    return json.dumps(data, sort_keys=True)",
                        },
                    )
                ]
            ),
            _resp("Implemented to_json_line"),
        ],
        "bench-holdout-preserve-existing-api": [
            _resp(
                tool_calls=[
                    _tool_call(
                        "c1",
                        "edit",
                        {
                            "path": "validator.py",
                            "insert_after": "return 1 <= port <= 65535",
                            "content": (
                                "\n\ndef is_valid_host(host: str) -> bool:\n"
                                "    return bool(host and host.strip())"
                            ),
                        },
                    )
                ]
            ),
            _resp("Added is_valid_host"),
        ],
    }
    return _ScriptedProvider(scripts[case.id])


@pytest.mark.asyncio
async def test_eval_suite_loader_supports_json_and_yaml(tmp_path: Path) -> None:
    suite = await load_eval_suite(BENCH_FIXTURE)
    assert len(suite.cases) >= 5
    assert len(filter_eval_cases(suite, groups=["holdout"])) >= 2
    assert len(filter_eval_cases(suite, tags=["bugfix"])) >= 1

    yaml_text = """
    schema_version: 1 # inline comment
    name: yaml-smoke
    description: >
      multi line
      folded text
    cases:
      - id: yaml-case-1
        group: regression
        base_ref: null
        prompt: |
          Fix file
        fixture_files:
          'a:b.txt': 'single''quoted'
        checks:
          - name: exists
            kind: file_exists
            target: out.txt
        budget:
          max_steps: 5
          max_tokens: null
          timeout_seconds: 12.5
        k: 1
        tags: ["smoke"]
      - id: yaml-case-2
        group: holdout
        prompt: "verify # keep hash"
        checks: []
        tags:
          - holdout-tag
    """
    yaml_path = tmp_path / "suite.yaml"
    yaml_path.write_text(yaml_text, encoding="utf-8")
    parsed = await load_eval_suite(yaml_path)
    assert parsed.name == "yaml-smoke"
    assert "multi line folded text" in parsed.description
    assert parsed.cases[0].group == "regression"
    assert parsed.cases[0].base_ref is None
    assert parsed.cases[0].budget.timeout_seconds == 12.5
    assert parsed.cases[0].fixture_files["a:b.txt"] == "single'quoted"
    assert parsed.cases[1].tags == ["holdout-tag"]

    with pytest.raises(ValueError, match="Duplicate"):
        parse_suite_text(
            json.dumps(
                {
                    "name": "dup",
                    "cases": [
                        {"id": "x", "prompt": "a", "checks": []},
                        {"id": "x", "prompt": "b", "checks": []},
                    ],
                }
            )
        )
    with pytest.raises(ValueError, match="blank"):
        parse_suite_text(
            json.dumps({"name": "b", "cases": [{"id": " ", "prompt": "a"}]})
        )


@pytest.mark.asyncio
async def test_eval_runner_executes_worktree_benchmarks_and_cleans_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    repo = tmp_path / "repo"
    repo.mkdir()
    await _init_git_repo(repo)
    worktrees_root = tmp_path / "worktrees"
    suite = await load_eval_suite(BENCH_FIXTURE)

    runner = EvalRunner(
        project_root=repo,
        worktrees_root=worktrees_root,
        branch_prefix="eval-test",
        provider_factory=_script_for_benchmark,  # type: ignore[arg-type]
        model="fake-eval-model",
        profile="coder",
    )
    scripted_ids = [
        "bench-create-calculator",
        "bench-fix-multiply-bug",
        "bench-config-regex-constant",
        "bench-multi-file-greeting",
        "bench-holdout-json-serializer",
        "bench-holdout-preserve-existing-api",
    ]
    report = await runner.run_suite(
        suite, run_id="run-baseline", case_ids=scripted_ids, k_values=(1,)
    )
    assert len(report.case_summaries) >= 5
    assert report.overall_pass_rate == pytest.approx(1.0), [
        (t.case_id, t.error, t.check_results) for t in report.trials
    ]
    assert report.total_cost_usd > 0.0
    assert report.tool_error_rate == 0.0

    dumped = report.model_dump(mode="json")
    restored = EvalReport.model_validate(dumped)
    assert restored.run_id == "run-baseline"

    assert not list(worktrees_root.glob("*"))
    proc = await asyncio.create_subprocess_exec(
        "git",
        "branch",
        "--list",
        "eval-test/*",
        cwd=repo,
        stdout=asyncio.subprocess.PIPE,
    )
    out, _ = await proc.communicate()
    assert out.decode().strip() == ""


@pytest.mark.asyncio
async def test_eval_runner_handles_check_failure_timeout_budget_and_judge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    repo = tmp_path / "repo"
    repo.mkdir()
    await _init_git_repo(repo)

    case_fail = EvalCase(
        id="fail-check-and-judge",
        group="golden",
        prompt="Do nothing.",
        checks=[
            DeterministicCheck(
                name="must_exist", kind="file_exists", target="missing.py"
            ),
            DeterministicCheck(
                name="no_escape",
                kind="file_contains",
                target="../outside.txt",
                expected="x",
            ),
            DeterministicCheck(
                name="cmd_timeout",
                kind="command",
                target="python3 -c 'import time; time.sleep(2)'",
                timeout_seconds=0.05,
            ),
        ],
        judge_rubric="Ensure missing.py was created",
        budget=EvalBudget(max_steps=2, max_tokens=5, timeout_seconds=10.0),
    )
    judge_prov = _ScriptedProvider(
        [_resp(json.dumps({"ok": False, "reason": "missing.py not created"}))]
    )
    judge = JudgeService(provider=judge_prov, model="gpt-4o-mini")  # type: ignore[arg-type]
    runner = EvalRunner(
        project_root=repo,
        worktrees_root=tmp_path / "wt",
        provider=_ScriptedProvider(
            [_resp("done", prompt_tokens=10, completion_tokens=10)]
        ),  # type: ignore[arg-type]
        judge_service=judge,
        model="fake-model",
    )
    trials = await runner.run_case(case_fail)
    assert len(trials) == 1
    t = trials[0]
    assert not t.passed
    assert t.check_results == {
        "must_exist": False,
        "no_escape": False,
        "cmd_timeout": False,
    }
    kinds = {tag.kind for tag in t.failure_tags}
    assert FailureKind.VERIFICATION_FAILED in kinds
    assert FailureKind.JUDGE_REJECTED in kinds
    assert "token budget exceeded" in (t.error or "")
    assert not list((tmp_path / "wt").glob("*"))

    direct = await evaluate_checks(
        repo,
        [
            DeterministicCheck(
                name="readme", kind="file_contains", target="README.md", expected="seed"
            )
        ],
    )
    assert direct == {"readme": True}


def test_pass_at_k_and_baseline_diff_calculations() -> None:
    assert estimate_pass_at_k(0, 0, 1) == 0.0
    assert estimate_pass_at_k(5, 0, 2) == 0.0
    assert estimate_pass_at_k(5, 4, 2) == 1.0
    assert estimate_pass_at_k(4, 2, 2) == pytest.approx(1.0 - (1 / 6))

    suite = EvalSuite(
        name="s",
        cases=[
            EvalCase(id="g1", group="golden", prompt="p", k=2),
            EvalCase(id="h1", group="holdout", prompt="p", k=2),
            EvalCase(id="r1", group="regression", prompt="p", k=2),
        ],
    )
    base_trials = [
        CaseTrialResult(
            case_id="g1",
            trial_index=0,
            passed=True,
            steps=4,
            cost_usd=0.02,
            tool_calls=2,
            tool_errors=0,
        ),
        CaseTrialResult(
            case_id="g1",
            trial_index=1,
            passed=True,
            steps=4,
            cost_usd=0.02,
            tool_calls=2,
            tool_errors=0,
        ),
        CaseTrialResult(
            case_id="h1",
            trial_index=0,
            passed=True,
            steps=2,
            cost_usd=0.01,
            tool_calls=2,
            tool_errors=0,
        ),
        CaseTrialResult(
            case_id="h1",
            trial_index=1,
            passed=True,
            steps=2,
            cost_usd=0.01,
            tool_calls=2,
            tool_errors=0,
        ),
        CaseTrialResult(
            case_id="r1",
            trial_index=0,
            passed=False,
            steps=6,
            cost_usd=0.03,
            tool_calls=4,
            tool_errors=2,
        ),
        CaseTrialResult(
            case_id="r1",
            trial_index=1,
            passed=False,
            steps=6,
            cost_usd=0.03,
            tool_calls=4,
            tool_errors=2,
        ),
    ]
    cand_trials = [
        CaseTrialResult(
            case_id="g1",
            trial_index=0,
            passed=False,
            steps=6,
            cost_usd=0.03,
            tool_calls=2,
            tool_errors=1,
        ),
        CaseTrialResult(
            case_id="g1",
            trial_index=1,
            passed=True,
            steps=6,
            cost_usd=0.03,
            tool_calls=2,
            tool_errors=0,
        ),
        CaseTrialResult(
            case_id="h1",
            trial_index=0,
            passed=False,
            steps=4,
            cost_usd=0.02,
            tool_calls=2,
            tool_errors=1,
        ),
        CaseTrialResult(
            case_id="h1",
            trial_index=1,
            passed=False,
            steps=4,
            cost_usd=0.02,
            tool_calls=2,
            tool_errors=1,
        ),
        CaseTrialResult(
            case_id="r1",
            trial_index=0,
            passed=True,
            steps=2,
            cost_usd=0.01,
            tool_calls=2,
            tool_errors=0,
        ),
        CaseTrialResult(
            case_id="r1",
            trial_index=1,
            passed=True,
            steps=2,
            cost_usd=0.01,
            tool_calls=2,
            tool_errors=0,
        ),
    ]
    base_rep = build_eval_report(
        run_id="base", suite=suite, trials=base_trials, k_values=(1, 2)
    )
    cand_rep = build_eval_report(
        run_id="cand", suite=suite, trials=cand_trials, k_values=(1, 2)
    )
    diff = BaselineDiff.model_validate(
        diff_reports(base_rep, cand_rep).model_dump(mode="json")
    )

    assert diff.golden_regressions == ["g1"]
    assert diff.holdout_regressions == ["h1"]
    assert diff.improved_cases == ["r1"]
    assert diff.per_case_delta["g1"] == pytest.approx(-0.5)
    assert diff.per_case_delta["r1"] == pytest.approx(1.0)
    assert diff.cost_ratio == pytest.approx(1.0)
    assert diff.avg_steps_ratio == pytest.approx(1.0)

"""Layer B isolated worktree evaluation runner."""

from __future__ import annotations

import asyncio
import json
import re
import tempfile
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from uuid import uuid4

from sake.agent.judge import JudgeService
from sake.agent.loop import LoopResult, LoopStatus
from sake.agent.runtime.tape import TapeEntry, TapeEntryKind
from sake.agent.runtime.types import ToolPolicyCallback
from sake.capability.git_worktree import GitWorktreeCreation, GitWorktreeManager
from sake.capability.runtime_factory import CodingRuntimeSpec, build_coding_runtime
from sake.eval.checks import evaluate_checks, resolve_within
from sake.eval.metrics import build_eval_report
from sake.eval.models import (
    CaseTrialResult,
    EvalCase,
    EvalGroup,
    EvalReport,
    EvalSuite,
    FailureKind,
    FailureTag,
)
from sake.eval.suite import filter_eval_cases
from sake.eval.taxonomy import FailureTaxonomy
from sake.provider.client import ProviderClient
from sake.provider.types import Message, Role
from sake.session import FileTapeStore

ProviderFactory = Callable[[EvalCase, int], ProviderClient | None]


def _write_fixtures_sync(worktree: Path, files: dict[str, str]) -> None:
    for rel, content in files.items():
        target = resolve_within(worktree, rel)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")


def _extract_stats(entries: Sequence[TapeEntry]) -> tuple[int, int, float, int, int]:
    p_tok = c_tok = calls = errors = 0
    cost, saw_usage = 0.0, False
    for e in entries:
        k = e.kind_value
        if k == TapeEntryKind.USAGE and isinstance(u := e.payload.get("usage"), dict):
            saw_usage = True
            p_tok += int(u.get("prompt_tokens") or 0)
            c_tok += int(u.get("completion_tokens") or 0)
            cost += float(u.get("cost") or 0.0)
        elif k == TapeEntryKind.TOOL_RESULT:
            calls += 1
            errors += int(e.payload.get("status") != "ok")
        elif (
            k == TapeEntryKind.EVENT
            and not saw_usage
            and e.payload.get("type") == "trace.llm_call"
        ):
            d = e.payload.get("data") or {}
            p_tok += int(d.get("prompt_tokens") or 0)
            c_tok += int(d.get("completion_tokens") or 0)
            cost += float(d.get("cost_usd") or 0.0)
    return p_tok, c_tok, cost, calls, errors


def _judge_transcript(entries: Sequence[TapeEntry]) -> list[Message]:
    kinds = {
        TapeEntryKind.USER,
        TapeEntryKind.ASSISTANT,
        TapeEntryKind.TOOL_RESULT,
        TapeEntryKind.COMPACTION,
    }
    return [
        Message(
            role=Role.USER,
            content=json.dumps(
                {"entry_id": e.id, "kind": e.kind_value, "payload": e.payload},
                ensure_ascii=False,
                default=str,
            ),
        )
        for e in entries
        if e.kind_value in kinds
    ]


class EvalRunner:
    """Execute declarative coding benchmarks in isolated git worktrees."""

    def __init__(
        self,
        *,
        project_root: Path,
        worktrees_root: Path | None = None,
        branch_prefix: str = "eval",
        provider: ProviderClient | None = None,
        provider_factory: ProviderFactory | None = None,
        judge_service: JudgeService | None = None,
        model: str | None = None,
        profile: str | None = None,
        policy: ToolPolicyCallback | None = None,
        taxonomy: FailureTaxonomy | None = None,
        config_root: Path | None = None,
    ) -> None:
        self._project_root = Path(project_root)
        self._worktrees_root = (
            Path(worktrees_root)
            if worktrees_root is not None
            else self._project_root / ".sake" / "eval-worktrees"
        )
        self._branch_prefix = branch_prefix
        self._provider, self._provider_factory = provider, provider_factory
        self._judge_service = judge_service
        self._model, self._profile, self._policy = model, profile, policy
        self._taxonomy = taxonomy or FailureTaxonomy()
        self._config_root = Path(config_root) if config_root is not None else None

    async def run_suite(
        self,
        suite: EvalSuite,
        *,
        run_id: str | None = None,
        groups: Sequence[EvalGroup] | None = None,
        case_ids: Sequence[str] | None = None,
        trials_override: int | None = None,
        k_values: Sequence[int] = (1,),
    ) -> EvalReport:
        """Run selected suite cases in isolated worktrees and return ``EvalReport``."""
        selected = filter_eval_cases(suite, groups=groups, case_ids=case_ids)
        trials: list[CaseTrialResult] = []
        for case in selected:
            trials.extend(await self.run_case(case, trials=trials_override))
        return build_eval_report(
            run_id=run_id or f"eval-{uuid4().hex[:12]}",
            suite=suite,
            trials=trials,
            model=self._model,
            profile=self._profile,
            k_values=k_values,
        )

    async def run_case(
        self, case: EvalCase, *, trials: int | None = None
    ) -> list[CaseTrialResult]:
        """Run ``k`` isolated trials for one ``EvalCase``."""
        mgr = GitWorktreeManager(
            self._project_root, self._worktrees_root, self._branch_prefix
        )
        count = trials if trials is not None else case.k
        return [await self._run_trial(case, idx, mgr) for idx in range(count)]

    async def _run_trial(
        self, case: EvalCase, idx: int, mgr: GitWorktreeManager
    ) -> CaseTrialResult:
        started = time.perf_counter()
        slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", case.id).strip("-")[:32] or "case"
        target_ref = case.base_ref or await mgr.git.symbolic_ref() or "HEAD"
        creation: GitWorktreeCreation | None = None
        entries: list[TapeEntry] = []
        loop_res: LoopResult | None = None
        checks: dict[str, bool] = {}
        error: str | None = None
        sid: str | None = None
        judge_rej = False
        prov = (
            self._provider_factory(case, idx)
            if self._provider_factory
            else self._provider
        )
        try:
            creation = await mgr.create(
                f"{slug}-t{idx}-{uuid4().hex[:8]}",
                base_ref=case.base_ref,
                target_ref=target_ref,
            )
            wt = Path(creation.record.worktree_path)
            if case.fixture_files:
                await asyncio.to_thread(_write_fixtures_sync, wt, case.fixture_files)
            with tempfile.TemporaryDirectory(prefix="sake-eval-") as sess_dir:
                spec = CodingRuntimeSpec(
                    workspace=wt,
                    config_root=self._config_root or wt,
                    store=FileTapeStore(Path(sess_dir)),
                    provider=prov,
                    policy=self._policy,
                    max_steps=case.budget.max_steps,
                    model=self._model,
                )
                session = build_coding_runtime(spec)
                sid = session.record.meta.id
                loop_res = await asyncio.wait_for(
                    session.submit_user(case.prompt),
                    timeout=case.budget.timeout_seconds,
                )
                entries = session.session.tape.entries
                checks = await evaluate_checks(wt, case.checks)
                if case.judge_rubric and self._judge_service is not None:
                    v = await self._judge_service.evaluate(
                        condition=case.judge_rubric,
                        transcript=_judge_transcript(
                            session.session.tape.provider_entries()
                        ),
                    )
                    if not v.ok and not v.judge_failed:
                        judge_rej, error = True, v.reason
        except TimeoutError:
            error = f"trial exceeded {case.budget.timeout_seconds}s timeout"
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        finally:
            if creation is not None:
                await mgr.force_remove(creation.record)

        return self._finish_trial(
            case, idx, started, entries, loop_res, checks, error, sid, judge_rej
        )

    def _finish_trial(
        self,
        case: EvalCase,
        idx: int,
        started: float,
        entries: list[TapeEntry],
        loop_res: LoopResult | None,
        checks: dict[str, bool],
        error: str | None,
        sid: str | None,
        judge_rej: bool,
    ) -> CaseTrialResult:
        p_tok, c_tok, cost, t_calls, t_errs = _extract_stats(entries)
        if (
            case.budget.max_tokens is not None
            and (p_tok + c_tok) > case.budget.max_tokens
        ):
            error = f"token budget exceeded: {p_tok + c_tok} > {case.budget.max_tokens}"
        tags: list[FailureTag] = self._taxonomy.classify_tape(entries, session_id=sid)
        checks_ok = all(checks.values()) if checks else True
        if not checks_ok and not any(
            t.kind == FailureKind.VERIFICATION_FAILED for t in tags
        ):
            failed = ",".join(k for k, ok in checks.items() if not ok)
            tags.append(
                FailureTag(
                    kind=FailureKind.VERIFICATION_FAILED,
                    confidence=1.0,
                    rule="eval.deterministic_check_failed",
                    session_id=sid,
                    detail=failed,
                )
            )
        if judge_rej and not any(t.kind == FailureKind.JUDGE_REJECTED for t in tags):
            tags.append(
                FailureTag(
                    kind=FailureKind.JUDGE_REJECTED,
                    confidence=0.98,
                    rule="eval.judge_rubric_rejected",
                    session_id=sid,
                    detail=error or "",
                )
            )
        steps = len(loop_res.steps) if loop_res is not None else 0
        completed = loop_res is not None and loop_res.status == LoopStatus.COMPLETED
        if loop_res is not None and loop_res.error and error is None:
            error = loop_res.error
        return CaseTrialResult(
            case_id=case.id,
            trial_index=idx,
            passed=completed and checks_ok and error is None and not judge_rej,
            steps=steps,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            cost_usd=cost,
            latency_ms=(time.perf_counter() - started) * 1000.0,
            tool_calls=t_calls,
            tool_errors=t_errs,
            check_results=checks,
            failure_tags=tags,
            error=error,
        )

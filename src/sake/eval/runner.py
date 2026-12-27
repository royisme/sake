"""Layer B isolated worktree evaluation runner."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import tempfile
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from uuid import uuid4

from sake import config
from sake.agent.harness import AgentSession
from sake.agent.judge import JudgeService
from sake.agent.loop import LoopResult, LoopStatus
from sake.agent.runtime.tape import TapeEntry, TapeEntryKind
from sake.agent.runtime.types import ToolPolicyCallback
from sake.capability.git_worktree import GitWorktreeCreation, GitWorktreeManager
from sake.capability.runtime_factory import CodingRuntimeSpec, build_coding_runtime
from sake.capability.runtime_hooks import try_current_client
from sake.eval.checks import evaluate_checks, resolve_within
from sake.eval.isolation import activate_modes, isolated_config, verify_modes
from sake.eval.metrics import build_eval_report
from sake.eval.models import (
    CaseTrialResult,
    EvalCase,
    EvalGroup,
    EvalReport,
    EvalSuite,
    FailureKind,
    FailureTag,
    recorded_served_models,
)
from sake.eval.stats import collect_usage
from sake.eval.suite import filter_eval_cases
from sake.eval.taxonomy import FailureTaxonomy
from sake.provider.client import ProviderClient
from sake.provider.types import Message, Role
from sake.session import FileTapeStore

_log = logging.getLogger(__name__)

ProviderFactory = Callable[[EvalCase, int], ProviderClient | None]
SessionSetup = Callable[[AgentSession, EvalCase], None]


def _write_fixtures_sync(worktree: Path, files: dict[str, str]) -> None:
    for rel, content in files.items():
        target = resolve_within(worktree, rel)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")


async def _close_modes(session: AgentSession) -> None:
    for attr in ("codemode", "context_mode"):
        closer = getattr(getattr(session, attr, None), "aclose", None)
        if closer is None:
            continue
        try:
            await closer()
        except Exception:
            _log.warning("failed to close %s controller", attr, exc_info=True)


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
        session_setup: SessionSetup | None = None,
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
        self._session_setup = session_setup

    def _client_for(
        self, case: EvalCase, idx: int
    ) -> tuple[ProviderClient | None, str | None]:
        """Return the trial's client and model, else the user's saved selection."""
        client = (
            self._provider_factory(case, idx)
            if self._provider_factory
            else self._provider
        )
        if client is not None:
            return client, self._model
        return try_current_client(), self._model or config.load_prefs().model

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
        backend: str | None = None
        judge_rej = False
        prov, model = self._client_for(case, idx)
        try:
            creation = await mgr.create(
                f"{slug}-t{idx}-{uuid4().hex[:8]}",
                base_ref=case.base_ref,
                target_ref=target_ref,
            )
            wt = Path(creation.record.worktree_path)
            if case.fixture_files:
                await asyncio.to_thread(_write_fixtures_sync, wt, case.fixture_files)
            with tempfile.TemporaryDirectory(prefix="sake-eval-") as tmp:
                root = Path(tmp).resolve()
                spec = CodingRuntimeSpec(
                    workspace=wt,
                    config_root=self._config_root or wt,
                    store=FileTapeStore(root / "sessions"),
                    provider=prov,
                    policy=self._policy,
                    max_steps=case.budget.max_steps,
                    model=model,
                    trusted=True,
                )
                session: AgentSession | None = None
                try:
                    async with isolated_config(root / "home"):
                        session = build_coding_runtime(spec)
                        sid = session.record.meta.id
                        if self._session_setup is not None:
                            self._session_setup(session, case)
                        backend = await activate_modes(session, case)
                    loop_res = await asyncio.wait_for(
                        session.submit_user(case.prompt),
                        timeout=case.budget.timeout_seconds,
                    )
                    verify_modes(session, case)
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
                finally:
                    if session is not None:
                        entries = session.session.tape.entries
                        await _close_modes(session)
        except TimeoutError:
            error = f"trial exceeded {case.budget.timeout_seconds}s timeout"
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        finally:
            if creation is not None:
                await mgr.force_remove(creation.record)

        return self._finish_trial(
            case,
            idx,
            started,
            entries,
            loop_res,
            checks,
            error,
            sid,
            judge_rej,
            backend,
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
        backend: str | None = None,
    ) -> CaseTrialResult:
        usage, cost = collect_usage(entries)
        p_tok, c_tok = usage.input_tokens or 0, usage.output_tokens or 0
        if (
            case.budget.max_tokens is not None
            and (p_tok + c_tok) > case.budget.max_tokens
        ):
            error = f"token budget exceeded: {p_tok + c_tok} > {case.budget.max_tokens}"
        drift_msg: str | None = None
        if case.expected_canonical_model is not None:
            actual = recorded_served_models(entries)
            if not actual or any(a != case.expected_canonical_model for a in actual):
                drift_msg = (
                    f"model drift: served_model={actual or 'missing'} "
                    f"!= expected_canonical_model={case.expected_canonical_model}"
                )
                error = f"{error}; {drift_msg}" if error else drift_msg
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
        if drift_msg and not any(t.rule == "eval.model_drift" for t in tags):
            tags.append(
                FailureTag(
                    kind=FailureKind.VERIFICATION_FAILED,
                    confidence=1.0,
                    rule="eval.model_drift",
                    session_id=sid,
                    detail=drift_msg,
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
            codemode=case.codemode,
            context_mode=case.context_mode,
            sandbox_backend=backend,
            check_results=checks,
            failure_tags=tags,
            error=error,
            **usage.model_dump(),
        )

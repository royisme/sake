"""Harness run state machine for dry-run and local execution."""

import asyncio
from enum import StrEnum
from pathlib import Path
from typing import Protocol
from uuid import uuid4

from pydantic import BaseModel, Field

from sake.agent.runtime.types import ToolPolicyCallback
from sake.capability.git import GitRepo, parse_status_paths, select_task_paths
from sake.capability.pr import PrAdapter
from sake.capability.workflow_verification import VerificationResult, run_verification


class HarnessPhase(StrEnum):
    """Linear V1 harness phases."""

    PREFLIGHT = "preflight"
    INTAKE = "intake"
    PLANNING = "planning"
    EXECUTION = "execution"
    VERIFICATION = "verification"
    COMMIT = "commit"
    PUSH = "push"
    PR = "pr"
    FINAL = "final"


class HarnessRunConfig(BaseModel):
    """Input configuration for one harness run."""

    goal: str
    repo_root: Path
    base_branch: str = "main"
    branch: str | None = None
    verify_commands: list[str] = Field(default_factory=list)
    dry_run: bool = False
    no_push: bool = False
    draft_pr: bool = True
    allow_unverified: bool = False
    max_fix_attempts: int = Field(default=2, ge=0)


class NormalizedGoal(BaseModel):
    """Normalized goal record persisted in the run log."""

    objective: str
    raw: str
    success_criteria: list[str] = Field(default_factory=list)


class HarnessPlan(BaseModel):
    """Concise planning artifact."""

    summary: str
    expected_paths: list[str] = Field(default_factory=list)
    verification: list[str] = Field(default_factory=list)


class HarnessRunState(BaseModel):
    """Mutable state captured across phases."""

    run_id: str
    phase: HarnessPhase
    branch: str
    initial_status: list[str]
    protected_paths: set[Path]
    changed_paths: set[Path] = Field(default_factory=set)
    verification: list[VerificationResult] = Field(default_factory=list)


class HarnessRunResult(BaseModel):
    """Final harness run report."""

    run_id: str
    status: str
    phase: HarnessPhase
    branch: str
    dry_run: bool
    verification: list[VerificationResult] = Field(default_factory=list)
    commit_sha: str | None = None
    pr_url: str | None = None
    pushed: bool = False
    message: str


class HarnessAgent(Protocol):
    """Agent adapter used by the harness phases."""

    async def plan(
        self,
        config: HarnessRunConfig,
        state: HarnessRunState,
        policy: ToolPolicyCallback,
    ) -> HarnessPlan:
        """Create a concise implementation plan."""
        ...

    async def execute(
        self,
        config: HarnessRunConfig,
        state: HarnessRunState,
        policy: ToolPolicyCallback,
    ) -> None:
        """Execute the requested change."""
        ...

    async def fix(
        self,
        config: HarnessRunConfig,
        state: HarnessRunState,
        verification: VerificationResult,
        policy: ToolPolicyCallback,
    ) -> None:
        """Attempt to fix a failing verification result."""
        ...


class UnsupportedExecutionError(RuntimeError):
    """Raised when a harness run has no execution adapter."""


class NoopHarnessAgent:
    """Default local agent adapter used when no provider is wired."""

    async def plan(
        self,
        config: HarnessRunConfig,
        state: HarnessRunState,
        policy: ToolPolicyCallback,
    ) -> HarnessPlan:
        return HarnessPlan(
            summary="No provider configured; recorded goal and repository preflight.",
            verification=config.verify_commands,
        )

    async def execute(
        self,
        config: HarnessRunConfig,
        state: HarnessRunState,
        policy: ToolPolicyCallback,
    ) -> None:
        return None

    async def fix(
        self,
        config: HarnessRunConfig,
        state: HarnessRunState,
        verification: VerificationResult,
        policy: ToolPolicyCallback,
    ) -> None:
        return None


async def run_harness(
    config: HarnessRunConfig,
    agent: HarnessAgent | None = None,
    pr_adapter: PrAdapter | None = None,
) -> HarnessRunResult:
    """Run the V1 harness through planning, execution, and verification."""
    if agent is None and not config.dry_run:
        raise UnsupportedExecutionError(
            "non-dry-run harness execution is unsupported without an execution adapter"
        )

    from sake.capability.log import RunLogger
    from sake.capability.policy import policy_for_phase

    repo = GitRepo(config.repo_root)
    adapter = agent if agent is not None else NoopHarnessAgent()
    run_id = uuid4().hex
    current_branch = await asyncio.to_thread(repo.current_branch)
    initial_status = await asyncio.to_thread(repo.status_short)
    logger = None
    if not config.dry_run:
        logger = await asyncio.to_thread(RunLogger, config.repo_root, run_id)
        if config.branch and config.branch != current_branch:
            await asyncio.to_thread(repo.create_or_switch_branch, config.branch)
    branch = config.branch or current_branch
    state = HarnessRunState(
        run_id=run_id,
        phase=HarnessPhase.PREFLIGHT,
        branch=branch,
        initial_status=initial_status,
        protected_paths=parse_status_paths(initial_status),
    )
    if logger is not None:
        logger.event(
            HarnessPhase.PREFLIGHT,
            "git_status",
            "succeeded",
            "captured initial git status",
            status_lines=initial_status,
        )

    goal = normalize_goal(load_goal_text(config.goal, config.repo_root))
    if logger is not None:
        logger.write_text("goal.md", goal.raw)
        logger.event(HarnessPhase.INTAKE, "goal", "succeeded", goal.objective)

    state.phase = HarnessPhase.PLANNING
    # Agent is responsible for enforcing the passed policy on its tool calls.
    plan = await adapter.plan(
        config,
        state,
        policy_for_phase(
            HarnessPhase.PLANNING,
            repo_root=config.repo_root,
            protected_paths=state.protected_paths,
        ),
    )

    if config.dry_run:
        return _final(
            run_id,
            state,
            config,
            "dry_run",
            "dry-run stopped after planning",
        )

    assert logger is not None
    logger.write_text("plan.md", plan.summary)
    logger.event(HarnessPhase.PLANNING, "plan", "succeeded", plan.summary)

    state.phase = HarnessPhase.EXECUTION
    # Agent is responsible for enforcing the passed policy on its tool calls.
    await adapter.execute(
        config,
        state,
        policy_for_phase(
            HarnessPhase.EXECUTION,
            repo_root=config.repo_root,
            protected_paths=state.protected_paths,
        ),
    )
    state.changed_paths = await asyncio.to_thread(repo.changed_paths)
    logger.event(
        HarnessPhase.EXECUTION,
        "execute",
        "succeeded",
        "execution phase completed",
        changed_paths=sorted(path.as_posix() for path in state.changed_paths),
    )

    state.phase = HarnessPhase.VERIFICATION
    if not config.verify_commands and not config.allow_unverified:
        logger.event(
            HarnessPhase.VERIFICATION,
            "missing_verification",
            "failed",
            "verification is required before commit",
        )
        return _final(
            run_id,
            state,
            config,
            "unverified",
            "no verification commands configured",
        )

    verification = await run_verification(config.verify_commands, config.repo_root)
    state.verification.extend(verification)
    for result in verification:
        logger.event(
            HarnessPhase.VERIFICATION,
            "command",
            "succeeded" if result.passed else "failed",
            result.command,
            exit_code=result.exit_code,
        )

    attempts = 0
    while verification and not all(result.passed for result in verification):
        if attempts >= config.max_fix_attempts:
            return _final(
                run_id,
                state,
                config,
                "verification_failed",
                "verification failed after bounded fix attempts",
            )
        attempts += 1
        failed_result = next(result for result in verification if not result.passed)
        # Agent is responsible for enforcing the passed policy on its tool calls.
        await adapter.fix(
            config,
            state,
            failed_result,
            policy_for_phase(
                HarnessPhase.VERIFICATION,
                repo_root=config.repo_root,
                protected_paths=state.protected_paths,
            ),
        )
        verification = await run_verification(config.verify_commands, config.repo_root)
        state.verification.extend(verification)

    state.phase = HarnessPhase.COMMIT
    commit_sha = await asyncio.to_thread(_commit_verified_changes, repo, state, goal)
    if commit_sha is None:
        logger.event(HarnessPhase.COMMIT, "commit", "skipped", "no task changes")
        return _final(
            run_id,
            state,
            config,
            "verified",
            "verification passed with no task changes to commit",
        )
    logger.event(
        HarnessPhase.COMMIT,
        "commit",
        "succeeded",
        "created local commit",
        commit_sha=commit_sha,
    )

    if config.no_push:
        return _final(
            run_id,
            state,
            config,
            "committed",
            "committed locally; push disabled",
            commit_sha=commit_sha,
        )

    state.phase = HarnessPhase.PUSH
    await asyncio.to_thread(repo.push, state.branch)
    logger.event(HarnessPhase.PUSH, "push", "succeeded", "pushed branch")

    if not config.draft_pr:
        return _final(
            run_id,
            state,
            config,
            "pushed",
            "pushed branch; draft PR disabled",
            commit_sha=commit_sha,
            pushed=True,
        )
    if pr_adapter is None:
        return _final(
            run_id,
            state,
            config,
            "pushed",
            "pushed branch; no PR adapter configured",
            commit_sha=commit_sha,
            pushed=True,
        )

    state.phase = HarnessPhase.PR
    pr = await pr_adapter.create_draft_pr(
        repo_root=config.repo_root,
        title=build_pr_title(goal),
        body=build_pr_body(goal, state, commit_sha),
        base=config.base_branch,
        head=state.branch,
    )
    logger.event(
        HarnessPhase.PR,
        "draft_pr",
        "succeeded",
        "created draft PR",
        pr_url=pr.url,
    )
    return _final(
        logger.run_id,
        state,
        config,
        "pr_created",
        "pushed branch and created draft PR",
        commit_sha=commit_sha,
        pr_url=pr.url,
        pushed=True,
    )


def _commit_verified_changes(
    repo: GitRepo,
    state: HarnessRunState,
    goal: NormalizedGoal,
) -> str | None:
    task_paths = select_task_paths(repo.status_short(), state.protected_paths)
    if not task_paths:
        return None
    repo.stage_paths(task_paths)
    return repo.commit(build_commit_message(goal, task_paths))


def build_commit_message(goal: NormalizedGoal, paths: set[Path]) -> str:
    """Build a concise conventional commit message from goal and diff paths."""
    # ponytail: deterministic template; the COMMIT role slot wires here when
    # commit-message generation goes LLM-backed.
    del paths
    prefix = "feat(agent): "
    summary = " ".join(goal.objective.split())
    if summary.startswith("/goal "):
        summary = summary.removeprefix("/goal ").strip()
    max_summary = 72 - len(prefix)
    if len(summary) > max_summary:
        summary = summary[: max_summary - 3].rstrip() + "..."
    return prefix + (summary or "update harness task")


def build_pr_title(goal: NormalizedGoal) -> str:
    """Build a draft PR title."""
    return build_commit_message(goal, set())


def build_pr_body(
    goal: NormalizedGoal,
    state: HarnessRunState,
    commit_sha: str,
) -> str:
    """Build a draft PR body with objective and verification evidence."""
    verification_lines = [
        f"- `{result.command}`: {'passed' if result.passed else 'failed'}"
        for result in state.verification
    ]
    if not verification_lines:
        verification_lines = ["- Not run; committed with --allow-unverified."]
    return "\n".join(
        [
            "## Objective",
            goal.objective,
            "",
            "## Commit",
            commit_sha,
            "",
            "## Verification",
            *verification_lines,
        ],
    )


def load_goal_text(goal: str, repo_root: Path) -> str:
    """Load inline goal text or a goal file path."""
    candidate = Path(goal)
    if not candidate.is_absolute():
        candidate = repo_root / candidate
    if candidate.exists() and candidate.is_file():
        return candidate.read_text(encoding="utf-8")
    return goal


def normalize_goal(raw: str) -> NormalizedGoal:
    """Normalize raw goal text into a minimal durable record."""
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    objective = lines[0] if lines else raw.strip()
    return NormalizedGoal(objective=objective, raw=raw)


def _final(
    run_id: str,
    state: HarnessRunState,
    config: HarnessRunConfig,
    status: str,
    message: str,
    *,
    commit_sha: str | None = None,
    pr_url: str | None = None,
    pushed: bool = False,
) -> HarnessRunResult:
    state.phase = HarnessPhase.FINAL
    return HarnessRunResult(
        run_id=run_id,
        status=status,
        phase=state.phase,
        branch=state.branch,
        dry_run=config.dry_run,
        verification=state.verification,
        commit_sha=commit_sha,
        pr_url=pr_url,
        pushed=pushed,
        message=message,
    )

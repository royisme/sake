"""Isolated A/B bench: candidate worktrees judged by immutable parent-process code."""

from __future__ import annotations

import asyncio
import re
import shlex
import shutil
from collections.abc import Awaitable, Callable
from contextlib import suppress
from pathlib import Path
from uuid import uuid4

from pydantic import BaseModel

from sake.agent.tools.operations import Operations
from sake.capability.git_ops import AsyncGitOps
from sake.capability.git_worktree import GitWorktreeManager
from sake.capability.sandbox import SandboxBackend, SandboxMode, SandboxPolicy
from sake.capability.tools import LocalOperations
from sake.capability.tools.schemas import BashInput, EditInput, ReadInput, WriteInput
from sake.eval.metrics import diff_reports
from sake.eval.models import BaselineDiff, EvalCase, EvalReport, EvalSuite
from sake.eval.runner import EvalRunner, ProviderFactory
from sake.evolve.anti_gaming import scan_proposal_anti_gaming
from sake.evolve.gate import ImmutableGate, find_blocked_immutable_paths
from sake.evolve.models import EvolutionProposal, FilePatch, GateVerdict

REPO_GATE_TIMEOUT_SECONDS = 900.0
_READ_BYTES = 4_000_000
_COMMIT_IDENTITY = ("-c", "user.name=sake-lab", "-c", "user.email=lab@sake.local")

RepoGateRunner = Callable[[Path], Awaitable[tuple[bool, str]]]

_BOUNDARY_GATES = ("tests/test_architecture_boundaries.py", "tests/test_module_size.py")
_REPO_GATE_COMMANDS: tuple[tuple[str, ...], ...] = (
    ("uv", "run", "pytest", "-q"),
    ("uv", "run", "ruff", "check", "src", "tests"),
    ("uv", "run", "--with", "pyright", "pyright", "src/sake"),
    ("uv", "run", "pytest", "-q", *_BOUNDARY_GATES),
)


class LabError(RuntimeError):
    """A candidate could not be materialized inside its isolated worktree."""


class LabExperimentResult(BaseModel):
    """Complete A/B evidence for one proposal, including its gate verdict."""

    proposal_id: str
    baseline_report: EvalReport
    candidate_report: EvalReport
    diff: BaselineDiff
    repo_gates_passed: bool
    repo_gate_output: str = ""
    touched_paths: list[str]
    verdict: GateVerdict


async def default_repo_gate_runner(worktree: Path) -> tuple[bool, str]:
    """Run pytest, ruff, pyright, and the boundary/size gates inside ``worktree``."""
    outputs: list[str] = []
    for command in _REPO_GATE_COMMANDS:
        label = "$ " + " ".join(command)
        try:
            proc = await asyncio.create_subprocess_exec(
                *command,
                cwd=worktree,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            )
            out, _ = await asyncio.wait_for(
                proc.communicate(), timeout=REPO_GATE_TIMEOUT_SECONDS
            )
        except (TimeoutError, OSError) as exc:
            detail = (
                f"timed out after {REPO_GATE_TIMEOUT_SECONDS:g}s"
                if isinstance(exc, TimeoutError)
                else f"{type(exc).__name__}: {exc}"
            )
            outputs.append(f"{label}\n{detail}")
            return False, "\n".join(outputs)
        outputs.append(f"{label}\n{out.decode('utf-8', errors='replace').strip()}")
        if proc.returncode != 0:
            return False, "\n".join(outputs)
    return True, "\n".join(outputs)


def _candidate_case(case: EvalCase, proposal: EvolutionProposal) -> EvalCase:
    if proposal.lesson_fact is None and proposal.lesson_objective is None:
        return case
    context = (
        f"[Lesson {proposal.lesson_slug or proposal.id}]\n"
        f"Objective: {proposal.lesson_objective or ''}\n"
        f"Fact: {proposal.lesson_fact or ''}"
    )
    return case.model_copy(update={"prompt": f"{context}\n\n{case.prompt}"})


def _merged_suite(
    proposal: EvolutionProposal,
    golden_suite: EvalSuite,
    holdout_suite: EvalSuite | None,
    samples: int,
) -> EvalSuite:
    cases = {case.id: case for case in golden_suite.cases}
    for case in holdout_suite.cases if holdout_suite else ():
        cases.setdefault(case.id, case)
    target = proposal.regression_case
    existing = cases.get(target.id)
    if existing is not None:
        target = target.model_copy(update={"prompt": existing.prompt or target.prompt})
    cases[target.id] = target.model_copy(update={"k": max(target.k, samples)})
    return EvalSuite(name=f"lab-{proposal.id}", cases=list(cases.values()))


async def _apply_patch(operations: Operations, patch: FilePatch) -> None:
    rel, content = patch.rel_path, patch.content or ""
    if patch.operation == "create":
        await operations.write(WriteInput(path=rel, content=content))
        return
    if patch.operation == "update":
        current = await operations.read(ReadInput(path=rel, max_bytes=_READ_BYTES))
        if current.metadata.get("truncated"):
            raise LabError(f"{rel} exceeds {_READ_BYTES} bytes")
        if current.content:
            await operations.edit(EditInput(path=rel, old=current.content, new=content))
            return
    await operations.bash(BashInput(cmd=f"rm -f -- {shlex.quote(rel)}"))
    if patch.operation == "update":
        await operations.write(WriteInput(path=rel, content=content))


def _discard(path: Path) -> None:
    shutil.rmtree(path, ignore_errors=True)
    with suppress(OSError):
        path.parent.rmdir()


def _default_operations_factory(
    sandbox_mode: SandboxMode | None, sandbox_backend: SandboxBackend | None
) -> Callable[[Path], Operations]:
    if sandbox_mode is None:
        return LocalOperations

    def _build(worktree: Path) -> Operations:
        root = Path(worktree).resolve()
        policy = SandboxPolicy(mode=sandbox_mode, workspace_root=root, fail_closed=True)
        return LocalOperations(
            root, sandbox_policy=policy, sandbox_backend=sandbox_backend
        )

    return _build


class SandboxLab:
    """Run baseline-versus-candidate evaluations in disposable isolated worktrees."""

    def __init__(
        self,
        project_root: Path,
        worktrees_root: Path,
        *,
        gate: ImmutableGate | None = None,
        repo_gate_runner: RepoGateRunner | None = None,
        operations_factory: Callable[[Path], Operations] | None = None,
        sandbox_mode: SandboxMode | None = None,
        sandbox_backend: SandboxBackend | None = None,
    ) -> None:
        self._project_root = Path(project_root).resolve()
        self._worktrees_root = Path(worktrees_root)
        self._trials_root = self._worktrees_root / "trials"
        self._gate = gate or ImmutableGate()
        self._repo_gate_runner = repo_gate_runner or default_repo_gate_runner
        self._sandbox_mode = sandbox_mode
        self._sandbox_backend = sandbox_backend
        self._operations_factory = operations_factory or _default_operations_factory(
            sandbox_mode, sandbox_backend
        )

    def operations_for(self, worktree: Path) -> Operations:
        """Return the ``Operations`` backend configured for ``worktree``."""
        return self._operations_factory(worktree)

    async def run_ab_experiment(
        self,
        proposal: EvolutionProposal,
        *,
        golden_suite: EvalSuite,
        holdout_suite: EvalSuite | None = None,
        samples: int = 3,
        provider_factory: ProviderFactory,
        run_repo_gates: bool = True,
        base_ref: str | None = None,
    ) -> LabExperimentResult:
        """Evaluate ``proposal`` against baseline; return evidence and the verdict."""
        suite = _merged_suite(proposal, golden_suite, holdout_suite, max(1, samples))
        patch_paths = [patch.rel_path for patch in proposal.patches]
        if find_blocked_immutable_paths(patch_paths) or scan_proposal_anti_gaming(
            proposal
        ):
            return self._blocked_result(proposal, suite, patch_paths)
        manager = GitWorktreeManager(self._project_root, self._worktrees_root, "lab")
        slug = (
            re.sub(r"[^a-zA-Z0-9_-]+", "-", proposal.id).strip("-")[:24] or "candidate"
        )
        record = (
            await manager.create(f"{slug}-{uuid4().hex[:8]}", base_ref=base_ref)
        ).record
        try:
            worktree = Path(record.worktree_path)
            touched = await self._materialize(worktree, proposal)
            baseline_report = await self._run(
                suite, self._project_root, provider_factory
            )
            candidate_suite = suite.model_copy(
                update={"cases": [_candidate_case(c, proposal) for c in suite.cases]}
            )
            candidate_report = await self._run(
                candidate_suite, worktree, provider_factory
            )
            repo_gates_passed, repo_gate_output = (
                await self._repo_gate_runner(worktree) if run_repo_gates else (True, "")
            )
        finally:
            await manager.force_remove(record)
            await asyncio.to_thread(_discard, self._trials_root)
        return self._result(
            proposal,
            baseline_report,
            candidate_report,
            touched,
            repo_gates_passed,
            repo_gate_output,
        )

    async def _run(
        self, suite: EvalSuite, root: Path, provider_factory: ProviderFactory
    ) -> EvalReport:
        runner = EvalRunner(
            project_root=root,
            worktrees_root=self._trials_root,
            branch_prefix="lab-trial",
            provider_factory=provider_factory,
        )
        return await runner.run_suite(suite)

    async def _materialize(
        self, worktree: Path, proposal: EvolutionProposal
    ) -> list[str]:
        patch_paths = [patch.rel_path for patch in proposal.patches]
        if not proposal.patches:
            return patch_paths
        operations = self.operations_for(worktree)
        for patch in proposal.patches:
            try:
                await _apply_patch(operations, patch)
            except Exception as exc:
                raise LabError(f"patch {patch.rel_path!r} failed: {exc}") from exc
        git = AsyncGitOps(worktree)
        if (await git.run("add", "-A", cwd=worktree))[0] != 0:
            raise LabError("git add failed in candidate worktree")
        message = f"lab candidate {proposal.id}"
        code, _, err = await git.run(
            *_COMMIT_IDENTITY, "commit", "-q", "-m", message, cwd=worktree
        )
        if code != 0:
            raise LabError(f"git commit failed in candidate worktree: {err.strip()}")
        _, changed, _ = await git.run(
            "diff-tree", "--no-commit-id", "--name-only", "-r", "HEAD", cwd=worktree
        )
        return [*patch_paths, *(p for p in changed.split() if p not in patch_paths)]

    def _blocked_result(
        self, proposal: EvolutionProposal, suite: EvalSuite, patch_paths: list[str]
    ) -> LabExperimentResult:
        report = EvalReport(
            run_id=f"lab-blocked-{uuid4().hex[:8]}", suite_name=suite.name
        )
        return self._result(proposal, report, report, patch_paths, False, "")

    def _result(
        self,
        proposal: EvolutionProposal,
        baseline_report: EvalReport,
        candidate_report: EvalReport,
        touched: list[str],
        repo_gates_passed: bool,
        repo_gate_output: str,
    ) -> LabExperimentResult:
        diff = diff_reports(baseline_report, candidate_report)
        verdict = self._gate.evaluate(
            proposal,
            baseline_report=baseline_report,
            candidate_report=candidate_report,
            diff=diff,
            repo_gates_passed=repo_gates_passed,
            touched_paths=touched,
        )
        return LabExperimentResult(
            proposal_id=proposal.id,
            baseline_report=baseline_report,
            candidate_report=candidate_report,
            diff=diff,
            repo_gates_passed=repo_gates_passed,
            repo_gate_output=repo_gate_output,
            touched_paths=touched,
            verdict=verdict,
        )

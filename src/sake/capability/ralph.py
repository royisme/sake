"""Fresh-context Ralph runner: bounded round reports over a shared workspace."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from sake.agent.runtime.types import ToolPolicyCallback
from sake.agent.tools.operations import Operations
from sake.capability.deliverables import (
    WorkspaceChanges,
    capture_workspace_snapshot,
    compute_workspace_changes,
)
from sake.capability.harness_adapter import extract_json_object
from sake.capability.runtime_factory import CodingRuntimeSpec, build_coding_runtime
from sake.capability.workflow_verification import (
    VerificationResult,
    run_verification,
)
from sake.provider.client import ProviderClient

_log = logging.getLogger(__name__)

MAX_REPORT_CHARS = 16_384
REPORT_INSTRUCTION = (
    "The workspace filesystem is the source of truth; earlier rounds are "
    "summarized only in the report below. Finish with exactly one JSON object "
    'and nothing after it: {"status": "continue" | "complete" | "blocked", '
    '"summary": "...", "next_steps": ["..."], "evidence": ["..."], '
    '"blocker": null}. Use "complete" only with verified evidence.'
)


class RalphRoundReport(BaseModel):
    """Bounded hand-off between two fresh-context Ralph rounds."""

    round_index: int
    status: Literal["continue", "complete", "blocked"]
    summary: str
    next_steps: list[str] = Field(default_factory=list)
    evidence: list[str] = Field(default_factory=list)
    blocker: str | None = None

    @model_validator(mode="after")
    def _check_shape(self) -> RalphRoundReport:
        if len(self.model_dump_json()) > MAX_REPORT_CHARS:
            raise ValueError(f"report exceeds {MAX_REPORT_CHARS} characters")
        if self.status == "continue" and not self.next_steps:
            raise ValueError("continue requires next_steps")
        if self.status == "complete":
            if not self.evidence:
                raise ValueError("complete requires evidence")
            if self.next_steps:
                raise ValueError("complete must not carry next_steps")
        if self.status == "blocked" and not self.blocker:
            raise ValueError("blocked requires a blocker")
        return self


class RalphConfig(BaseModel):
    """Inputs for one ``run_ralph`` invocation."""

    objective: str
    workspace: Path
    max_rounds: int = 20
    max_report_chars: int = MAX_REPORT_CHARS
    max_steps_per_round: int = 20
    verify_commands: list[str] = Field(default_factory=list)


class RalphRunResult(BaseModel):
    """Terminal outcome of a Ralph run."""

    status: Literal["complete", "blocked", "round_limit"]
    rounds_run: int
    reports: list[RalphRoundReport]
    final_report: RalphRoundReport | None
    workspace_changes: WorkspaceChanges | None


def _round_prompt(objective: str, index: int, previous: RalphRoundReport | None) -> str:
    lines = [f"Objective: {objective}", f"Round {index}."]
    if previous is not None:
        lines += [
            "Previous round report:",
            previous.model_dump_json(),
        ]
    return "\n".join([*lines, "", REPORT_INSTRUCTION])


async def _run_round(
    config: RalphConfig,
    provider: ProviderClient,
    operations: Operations | None,
    policy: ToolPolicyCallback | None,
    prompt: str,
) -> str:
    session = build_coding_runtime(
        CodingRuntimeSpec(
            workspace=config.workspace,
            provider=provider,
            operations=operations,
            policy=policy,
            max_steps=config.max_steps_per_round,
        )
    )
    session.loop_config = session.loop_config.model_copy(update={"stream": False})
    try:
        result = await session.submit_user(prompt)
        return result.assistant_text or ""
    finally:
        for attr in ("codemode", "context_mode"):
            closer = getattr(getattr(session, attr, None), "aclose", None)
            if closer is None:
                continue
            try:
                await closer()
            except asyncio.CancelledError:
                raise
            except Exception:
                _log.warning("failed to close %s controller", attr, exc_info=True)


def _verification_lines(results: list[VerificationResult]) -> list[str]:
    return [
        f"`{item.command}` exit={item.exit_code} "
        f"{'passed' if item.passed else 'failed'}"
        for item in results
    ]


def _report_from_text(
    text: str, index: int, max_chars: int, verification: list[VerificationResult]
) -> RalphRoundReport:
    checked = _verification_lines(verification)
    payload = extract_json_object(text)
    if payload is not None:
        payload["round_index"] = index
        try:
            report = RalphRoundReport.model_validate(payload)
        except ValueError:
            payload = None
        else:
            return _reconcile(report, checked)
    return RalphRoundReport(
        round_index=index,
        status="blocked",
        summary=(text or "").strip()[:max_chars],
        evidence=checked,
        blocker="round ended without a valid round report",
    )


def _reconcile(report: RalphRoundReport, checked: list[str]) -> RalphRoundReport:
    evidence = [*report.evidence, *checked]
    failing = [line for line in checked if line.endswith("failed")]
    if report.status == "complete" and failing:
        return report.model_copy(
            update={
                "status": "continue",
                "evidence": evidence,
                "next_steps": [f"fix failing verification {line}" for line in failing],
            }
        )
    return report.model_copy(update={"evidence": evidence})


async def run_ralph(
    config: RalphConfig,
    *,
    provider: ProviderClient,
    operations: Operations | None = None,
    policy: ToolPolicyCallback | None = None,
) -> RalphRunResult:
    """Run fresh-context rounds until a report is terminal or rounds run out.

    Each round gets a new ``AgentSession``; only the previous ``RalphRoundReport``
    crosses the round boundary.
    """
    base = await capture_workspace_snapshot(config.workspace)
    reports: list[RalphRoundReport] = []
    status: Literal["complete", "blocked", "round_limit"] = "round_limit"
    for index in range(1, config.max_rounds + 1):
        previous = reports[-1] if reports else None
        text = await _run_round(
            config,
            provider,
            operations,
            policy,
            _round_prompt(config.objective, index, previous),
        )
        verification = await run_verification(config.verify_commands, config.workspace)
        report = _report_from_text(text, index, config.max_report_chars, verification)
        reports.append(report)
        if report.status != "continue":
            status = report.status
            break
    changes = (
        await compute_workspace_changes(config.workspace, base_sha=base)
        if base is not None
        else None
    )
    return RalphRunResult(
        status=status,
        rounds_run=len(reports),
        reports=reports,
        final_report=reports[-1] if reports else None,
        workspace_changes=changes,
    )

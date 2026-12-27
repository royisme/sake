"""Session-backed ``HarnessAgent`` for non-dry-run ``sake harness run``."""

from __future__ import annotations

import json
from collections.abc import Awaitable
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from sake.agent.loop import LoopStatus
from sake.agent.runtime.types import ToolPolicyCallback, ToolPolicyRequest
from sake.agent.tools.operations import Operations
from sake.agent.tools.policy import PolicyDecision
from sake.capability.modes import close_modes
from sake.capability.policy import policy_for_phase
from sake.capability.runtime_factory import CodingRuntimeSpec, build_coding_runtime
from sake.capability.workflow import (
    HarnessPhase,
    HarnessPlan,
    HarnessRunConfig,
    HarnessRunState,
    VerificationResult,
)
from sake.provider.client import ProviderClient
from sake.session import FileTapeStore

PLAN_INSTRUCTION = (
    "Produce a concise implementation plan. Inspect the repository read-only. "
    'End with exactly one JSON object and nothing after it: {"summary": "...", '
    '"expected_paths": ["..."], "verification": ["..."]}'
)
EXECUTE_INSTRUCTION = (
    "Implement the goal. The harness owns branch, commit, and push: never run "
    "git commit, push, checkout, switch, or reset. Do not touch pre-existing "
    "uncommitted files. You may run the verification commands."
)
FIX_INSTRUCTION = (
    "Fix the failing verification with a minimal change. The harness owns "
    "branch, commit, and push: never run git commit, push, checkout, switch, "
    "or reset."
)


class HarnessAgentError(RuntimeError):
    """Raised when a harness phase's agent loop ends without an answer."""


class AgentSessionHarnessAdapter:
    """Run each harness phase in a fresh coding ``AgentSession``.

    The phase ``policy`` injected by ``run_harness`` goes straight to the
    runtime, so every tool call is gated by the calling phase. Fix rounds are
    the exception: they need workspace writes, so they are upgraded.
    """

    def __init__(
        self,
        *,
        provider: ProviderClient | None = None,
        operations: Operations | None = None,
        config_root: Path | None = None,
        store: FileTapeStore | None = None,
        max_steps: int | None = None,
    ) -> None:
        self.provider = provider
        self.operations = operations
        self.config_root = config_root
        self.store = store
        self.max_steps = max_steps

    async def _ask(
        self,
        workspace: Path,
        policy: ToolPolicyCallback,
        prompt: str,
        *,
        persist_artifacts: bool = True,
    ) -> str:
        session = build_coding_runtime(
            CodingRuntimeSpec(
                workspace=workspace,
                config_root=self.config_root,
                provider=self.provider,
                operations=self.operations,
                policy=policy,
                store=self.store,
                max_steps=self.max_steps,
                persist_artifacts=persist_artifacts,
            )
        )
        session.loop_config = session.loop_config.model_copy(update={"stream": False})
        try:
            result = await session.submit_user(prompt)
        finally:
            await close_modes(session)
        if result.status not in (LoopStatus.COMPLETED, LoopStatus.MAX_STEPS):
            raise HarnessAgentError(
                f"agent loop ended with status {result.status.value}"
            )
        return result.assistant_text or ""

    async def plan(
        self,
        config: HarnessRunConfig,
        state: HarnessRunState,
        policy: ToolPolicyCallback,
    ) -> HarnessPlan:
        text = await self._ask(
            config.repo_root,
            policy,
            f"Goal: {config.goal}\n\n{PLAN_INSTRUCTION}",
            persist_artifacts=False,
        )
        payload = extract_json_object(text)
        summary = text.strip() or "no plan produced"
        if payload is None:
            return HarnessPlan(summary=summary)
        try:
            return HarnessPlan.model_validate(payload)
        except ValidationError:
            return HarnessPlan(summary=summary)

    async def execute(
        self,
        config: HarnessRunConfig,
        state: HarnessRunState,
        policy: ToolPolicyCallback,
    ) -> None:
        await self._ask(config.repo_root, policy, _execution_prompt(config))

    async def fix(
        self,
        config: HarnessRunConfig,
        state: HarnessRunState,
        verification: VerificationResult,
        policy: ToolPolicyCallback,
    ) -> None:
        failed = (
            f"\n\nFailing verification command: {verification.command}\n"
            f"Exit code: {verification.exit_code}\n"
            f"stdout tail:\n{verification.stdout_tail}\n"
            f"stderr tail:\n{verification.stderr_tail}\n\n{FIX_INSTRUCTION}"
        )
        await self._ask(
            config.repo_root,
            _with_execution_rights(policy, config, state),
            _execution_prompt(config) + failed,
        )


def _with_execution_rights(
    policy: ToolPolicyCallback,
    config: HarnessRunConfig,
    state: HarnessRunState,
) -> ToolPolicyCallback:
    """Retry a fix round's denied tool call against the EXECUTION policy.

    ``run_harness`` passes the read-only VERIFICATION policy to ``fix``, so the
    retry is what lets a failing verification be repaired. Allowed and fatal
    injected decisions win unchanged, keeping protected paths and lifecycle git
    closed.
    """
    execution = policy_for_phase(
        HarnessPhase.EXECUTION,
        repo_root=config.repo_root,
        protected_paths=state.protected_paths,
    )

    async def decide(request: ToolPolicyRequest) -> PolicyDecision:
        decision = await _resolve_decision(policy(request))
        if decision.allowed or decision.fatal:
            return decision
        upgraded = await _resolve_decision(execution(request))
        if upgraded.allowed:
            return upgraded
        return upgraded if upgraded.fatal else decision

    return decide


async def _resolve_decision(
    pending: PolicyDecision | Awaitable[PolicyDecision],
) -> PolicyDecision:
    if isinstance(pending, PolicyDecision):
        return pending
    return await pending


def _execution_prompt(config: HarnessRunConfig) -> str:
    verification = "\n".join(f"- {cmd}" for cmd in config.verify_commands)
    return (
        f"Goal: {config.goal}\n\n"
        f"Verification commands:\n{verification or '- (none)'}\n\n"
        f"{EXECUTE_INSTRUCTION}"
    )


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Return the last balanced JSON object embedded in ``text``, if any."""
    end = text.rfind("}")
    while end != -1:
        start = text.rfind("{", 0, end)
        while start != -1:
            try:
                payload = json.loads(text[start : end + 1])
            except ValueError:
                start = text.rfind("{", 0, start)
                continue
            if isinstance(payload, dict):
                return payload
            break
        end = text.rfind("}", 0, end)
    return None

"""Reusable runtime callbacks for UI-free and app-composed coding sessions."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from pathlib import Path

from sake import auth
from sake.agent.agents import ContextProjection
from sake.agent.harness import AgentSession, AskUser, Choice, Question
from sake.agent.harness.session import GateRunner, SessionRewire
from sake.agent.judge import JudgeService
from sake.agent.runtime import ApprovalRequest
from sake.agent.runtime.context_projection import (
    RuntimeContextProjection,
    RuntimeContextState,
)
from sake.agent.tools import ToolTimeoutError
from sake.agent.tools.operations import Operations
from sake.capability.git_ops import current_git_branch
from sake.capability.plan_mode import PlanDocument, PlanModeStatus, PlanReviewer
from sake.capability.sandbox import SandboxMode
from sake.capability.tools import BashInput, LocalOperations
from sake.provider.client import ProviderClient
from sake.provider.exceptions import ContextLengthError, ProviderError


def try_current_client() -> ProviderClient | None:
    """Return the configured default provider client, or ``None`` if unavailable."""
    try:
        return auth.current_client()
    except (RuntimeError, KeyError, ProviderError):
        return None
    except ContextLengthError:
        raise


def rebuild_judge_fn() -> Callable[[AgentSession], JudgeService | None]:
    """Return a factory constructing ``JudgeService`` from the THINKING role slot."""

    def rebuild(session: AgentSession) -> JudgeService | None:
        if session.provider is None or session.model is None:
            return None
        client, model = session.resolve_role_runtime("thinking")
        assert model is not None
        return JudgeService(provider=client, model=model)

    return rebuild


def spawn_subagent_fn():
    """Return the coding-domain subagent spawner callback."""

    async def spawn(
        app: AgentSession,
        task: str,
        model: str | None,
        tools: list[str] | None,
        prompt: str,
        context: ContextProjection = "partial",
    ) -> str:
        registry = app.session.tools.allowed({"read", "write", "edit", "bash", "skill"})
        if tools is not None:
            registry = registry.allowed(set(tools))
        return await app._run_subagent(
            task, registry, model, prompt_suffix=prompt, context=context
        )

    return spawn


def capability_gate_runner(
    operations: Operations | None, workspace: Path
) -> GateRunner:
    """Return a goal verification runner backed by ``operations``."""
    ops = operations or LocalOperations(workspace)

    async def run(cmd: str, cwd: Path, timeout: int) -> tuple[bool, str]:
        try:
            async with asyncio.timeout(timeout):
                out = await ops.bash(
                    BashInput(cmd=cmd, cwd=str(cwd), timeout_seconds=timeout),
                )
        except (ToolTimeoutError, TimeoutError) as exc:
            return False, f"gate timed out: {exc}"
        return out.metadata.get("exit_code") == 0, out.content

    return run


def default_rewire_fn(ask_user: AskUser) -> SessionRewire:
    """Return a bus rewire callback resolving ``ApprovalRequest`` via ``ask_user``."""

    async def handle_approval(event: ApprovalRequest) -> None:
        prompt = f"Allow tool `{event.tool_name}`?"
        if event.arguments_summary:
            summary = event.arguments_summary[:300]
            if len(event.arguments_summary) > 300:
                summary += "…"
            prompt = f"{prompt}\n\n{summary}"
        answer = await ask_user(
            Question(
                prompt=prompt,
                options=[
                    Choice(label=option.label, value=option.value)
                    for option in event.options
                ],
            )
        )
        event.resolve(answer)

    def rewire(app: AgentSession) -> None:
        app.session.bus.subscribe(handle_approval, event_type=ApprovalRequest)
        attach_runtime_telemetry(app)

    return rewire


def attach_runtime_telemetry(app: AgentSession) -> None:
    """Attach ``trace.*`` telemetry idempotently to ``app.session``."""
    from sake.agent.runtime.telemetry import attach_telemetry

    attach_telemetry(
        app.session,
        model_getter=lambda: app.model,
        provider_getter=lambda: app.profile,
        compactor_getter=lambda: str(app.session.config.compact_policy.compactor),
    )


def _format_plan_prompt(plan: PlanDocument) -> str:
    sections = [f"Approve plan: {plan.title}\n\n{plan.summary}"]
    if plan.steps:
        steps = "\n".join(f"{i}. {s}" for i, s in enumerate(plan.steps, 1))
        sections.append(f"Steps:\n{steps}")
    if plan.risks:
        sections.append("Risks:\n" + "\n".join(f"- {r}" for r in plan.risks))
    if plan.verification:
        checks = "\n".join(f"- {c}" for c in plan.verification)
        sections.append(f"Verification:\n{checks}")
    return "\n\n".join(sections)


def plan_mode_reviewer_fn(ask_user: AskUser) -> PlanReviewer:
    """Return a ``PlanReviewer`` callback routed through ``ask_user``."""

    async def review(plan: PlanDocument) -> tuple[bool, str | None]:
        answer = await ask_user(
            Question(
                prompt=_format_plan_prompt(plan),
                options=[
                    Choice(label="Approve plan", value="approve"),
                    Choice(label="Reject plan", value="deny"),
                ],
                allow_custom=True,
            )
        )
        normalized = answer.strip()
        if normalized == "approve":
            return True, None
        if normalized in ("", "deny", "reject"):
            return False, None
        return False, normalized

    return review


def attach_context_projection(
    app: AgentSession,
    *,
    sandbox_mode: SandboxMode | None = None,
    active_profile: str | None = None,
) -> RuntimeContextProjection:
    """Attach ``RuntimeContextProjection`` to ``app.session.context_builder``."""
    projection = RuntimeContextProjection()
    plan_mode = getattr(app, "plan_mode", None)
    active_goal = (
        app.goal.objective
        if app.goal is not None and app.goal.status == "active"
        else None
    )
    app.session.context_builder.context_projection = projection
    app.session.context_builder.runtime_state = RuntimeContextState(
        cwd=str(app.workspace),
        git_branch=current_git_branch(app.workspace),
        active_profile=active_profile,
        active_goal=active_goal,
        plan_mode=(
            plan_mode is not None and plan_mode.status is PlanModeStatus.PLANNING
        ),
        sandbox_mode=sandbox_mode.value if sandbox_mode is not None else None,
    )
    return projection

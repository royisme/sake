"""Human-cooperation plan mode with a reviewer-gated ``exit_plan_mode`` tool.

The controller only tracks the planning status. Blocking writes while planning is
the job of ``PermissionMode.PLAN`` in ``sake.app.policy``.
"""

from collections.abc import Awaitable, Callable
from enum import StrEnum
from typing import Any

from pydantic import BaseModel

from sake.agent.runtime.tape import TapeEntryKind
from sake.agent.tools.types import (
    ToolDefinition,
    ToolOutput,
    ToolPermission,
    ToolSideEffect,
)
from sake.capability.tools.utils import coerce_input


class PlanModeStatus(StrEnum):
    INACTIVE = "inactive"
    PLANNING = "planning"
    APPROVED = "approved"


class PlanDocument(BaseModel):
    title: str
    summary: str
    steps: list[str]
    risks: list[str] = []
    verification: list[str] = []


class PlanState(BaseModel):
    status: PlanModeStatus = PlanModeStatus.INACTIVE
    revision: int = 0
    current_plan: PlanDocument | None = None
    reviewer_note: str | None = None


ExitPlanModeInput = PlanDocument

PlanReviewer = Callable[[PlanDocument], Awaitable[tuple[bool, str | None]]]

PLANNING_HINT = (
    "Plan mode: you are planning, not executing. Investigate read-only, then "
    "call exit_plan_mode with the plan (steps, risks, verification) for human "
    "review. Approval is required before implementation."
)


class PlanModeController:
    """Owns the plan-mode status and routes exit requests to a reviewer."""

    def __init__(
        self,
        *,
        tape: Any | None = None,
        on_approved: Callable[[], None] | None = None,
    ) -> None:
        self._tape = tape
        self._state = PlanState()
        self.on_approved = on_approved

    def reset(self, *, tape: Any | None = None) -> None:
        """Reset plan state to inactive and optionally rebind the active tape."""
        if tape is not None:
            self._tape = tape
        self._state = PlanState()

    @property
    def state(self) -> PlanState:
        return self._state.model_copy(deep=True)

    @property
    def status(self) -> PlanModeStatus:
        return self._state.status

    def enter(self) -> PlanState:
        if self._state.status is not PlanModeStatus.PLANNING:
            self._state = PlanState(
                status=PlanModeStatus.PLANNING,
                revision=self._state.revision + 1,
                current_plan=self._state.current_plan,
            )
            self._emit("plan.mode", {"status": PlanModeStatus.PLANNING})
        return self.state

    def restore(self) -> None:
        """Resume planning recorded on the tape, without recording it again."""
        self._state = PlanState(status=PlanModeStatus.PLANNING, revision=1)

    def leave(self) -> PlanState:
        if self._state.status is not PlanModeStatus.INACTIVE:
            self._state = PlanState(
                revision=self._state.revision + 1,
                current_plan=self._state.current_plan,
            )
            self._emit("plan.mode", {"status": PlanModeStatus.INACTIVE})
        return self.state

    def render_planning_hint(self) -> str | None:
        if self._state.status is PlanModeStatus.PLANNING:
            return PLANNING_HINT
        return None

    async def request_exit(
        self,
        plan: PlanDocument,
        *,
        reviewer: PlanReviewer,
    ) -> PlanState:
        if self._state.status is not PlanModeStatus.PLANNING:
            msg = (
                "exit_plan_mode requires plan mode; status is "
                f"{self._state.status.value}. Call enter() first."
            )
            raise RuntimeError(msg)
        reviewed = self._state
        approved, note = await reviewer(plan)
        if self._state is not reviewed:
            # The user left (or restarted) plan mode while the review was open.
            return self.state
        if approved:
            self._state = PlanState(
                status=PlanModeStatus.APPROVED,
                revision=self._state.revision + 1,
                current_plan=plan,
            )
        else:
            self._state = PlanState(
                status=PlanModeStatus.PLANNING,
                revision=self._state.revision + 1,
                current_plan=plan,
                reviewer_note=note,
            )
        self._emit(
            "plan.mode",
            {
                "status": self._state.status,
                "approved": approved,
                "plan": plan.model_dump(mode="json"),
                "reviewer_note": note,
            },
        )
        if approved and self.on_approved is not None:
            self.on_approved()
        return self.state

    def _emit(self, event_type: str, data: dict[str, Any]) -> None:
        if self._tape is not None:
            self._tape.append(TapeEntryKind.EVENT, {"type": event_type, "data": data})


def make_exit_plan_mode_tool(
    controller: PlanModeController,
    *,
    reviewer: PlanReviewer,
) -> ToolDefinition:
    """Return ``exit_plan_mode``; outside plan mode it explains the status."""

    async def handler(input_data: Any, context: Any = None) -> ToolOutput:
        if controller.status is not PlanModeStatus.PLANNING:
            state = controller.state
            guidance = (
                "exit_plan_mode ignored: plan mode is not active "
                f"(status: {state.status.value})."
            )
            if state.status is PlanModeStatus.APPROVED:
                guidance += " The plan is approved; proceed with implementation."
            return ToolOutput(
                content=guidance,
                metadata={"status": state.status, "acted": False},
            )
        plan = coerce_input(input_data, ExitPlanModeInput)
        state = await controller.request_exit(plan, reviewer=reviewer)
        if state.status is PlanModeStatus.APPROVED:
            content = "Plan approved. Proceed with implementation."
        elif state.status is PlanModeStatus.INACTIVE:
            content = "Plan mode ended during the review; the review was discarded."
        else:
            content = "Plan rejected: keep planning."
            if state.reviewer_note:
                content += f" Reviewer note: {state.reviewer_note}"
        return ToolOutput(
            content=content,
            metadata={
                "status": state.status,
                "revision": state.revision,
                "reviewer_note": state.reviewer_note,
                "acted": True,
            },
        )

    return ToolDefinition(
        name="exit_plan_mode",
        description=(
            "Submit the plan (title, summary, steps, risks, verification) for "
            "human review. Approval ends plan mode; rejection returns a note."
        ),
        input_model=ExitPlanModeInput,
        handler=handler,
        side_effect=ToolSideEffect.NONE,
        permission=ToolPermission.READ_WORKSPACE,
    )

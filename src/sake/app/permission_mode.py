"""Permission modes, cycling/display helpers, and plan-mode tool gating."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from sake.agent.runtime.context_projection import (
    RuntimeContextProjection,
    RuntimeContextState,
)
from sake.agent.tools.types import ToolSideEffect
from sake.capability.plan_mode import PLANNING_HINT

if TYPE_CHECKING:
    from sake.agent.harness import AgentSession


class PermissionMode(StrEnum):
    """Runtime tool-approval mode for interactive sessions."""

    AUTO = "auto"
    PLAN = "plan"
    ACCEPT_EDITS = "accept_edits"
    ASK = "ask"


_MODE_ALIASES: dict[str, PermissionMode] = {
    "bypass": PermissionMode.AUTO,
}

_CYCLE_NEXT: dict[PermissionMode, PermissionMode] = {
    PermissionMode.AUTO: PermissionMode.PLAN,
    PermissionMode.PLAN: PermissionMode.ASK,
    PermissionMode.ASK: PermissionMode.AUTO,
    PermissionMode.ACCEPT_EDITS: PermissionMode.PLAN,
}

PLAN_BLOCKED_TOOLS: frozenset[str] = frozenset(
    {
        "write",
        "edit",
        "bash",
        "run_code",
        "memory_save",
        "memory_forget",
        "ctx_index",
        "ctx_purge",
        "job_start",
        "job_kill",
        "swarm",
        "post_message",
        "swarm_wait",
    }
)

PLAN_ALLOWED_TOOLS: frozenset[str] = frozenset({"exit_plan_mode", "subagent"})


def parse_permission_mode(raw: str) -> PermissionMode | None:
    """Parse a permission mode name or alias (``bypass`` -> ``auto``)."""
    normalized = raw.strip().lower()
    if normalized in _MODE_ALIASES:
        return _MODE_ALIASES[normalized]
    try:
        return PermissionMode(normalized)
    except ValueError:
        return None


def cycle_permission_mode(current: PermissionMode) -> PermissionMode:
    """Advance the 3-state cycle ``auto -> plan -> ask -> auto``."""
    return _CYCLE_NEXT.get(current, PermissionMode.PLAN)


def effective_permission_mode(mode: PermissionMode, trusted: bool | None) -> str:
    """Return the effective display state for status bar and welcome surfaces."""
    if trusted is False:
        return "ro"
    if trusted is None and mode is PermissionMode.AUTO:
        return PermissionMode.ASK.value
    return mode.value


def is_tool_allowed_in_plan(tool_name: str, side_effect: ToolSideEffect) -> bool:
    """Return whether ``tool_name`` may execute while in ``PermissionMode.PLAN``."""
    if tool_name in PLAN_ALLOWED_TOOLS:
        return True
    if tool_name in PLAN_BLOCKED_TOOLS or tool_name.startswith(("mcp__", "swarm_")):
        return False
    return side_effect in (ToolSideEffect.NONE, ToolSideEffect.READ)


def _resolve_trusted(
    trusted: bool | None,
    trust_fn: Callable[[], bool | None] | None,
) -> bool | None:
    return trust_fn() if trust_fn is not None else trusted


def _recorded_modes(
    app: AgentSession, initial: PermissionMode
) -> tuple[PermissionMode, PermissionMode]:
    """Replay the session tape into its (mode, mode to return to after plan).

    A swarm worker follows its owner, so a tape forked into it is ignored.
    """
    mode = previous = initial
    if app.record.meta.internal:
        return mode, previous
    for entry in app.record.tape.entries:
        if entry.payload.get("type") != "permission.mode":
            continue
        recorded = PermissionMode(entry.payload["data"]["mode"])
        if recorded is PermissionMode.PLAN and mode is not PermissionMode.PLAN:
            previous = mode
        mode = recorded
    return mode, previous


def shared_permission_mode(runtimes: Sequence[Any]) -> PermissionMode:
    """The mode last chosen on one session, given every loaded runtime driving it.

    A session nobody has loaded counts as ask.
    """
    if not runtimes:
        return PermissionMode.ASK
    mode = _recorded_modes(runtimes[0], PermissionMode.AUTO)[0]
    if mode is PermissionMode.ACCEPT_EDITS and all(
        runtime.permission_mode is not mode for runtime in runtimes
    ):
        # Reopening without trust drops this grant but leaves it on the tape.
        return PermissionMode.ASK
    return mode


def attach_permission_mode(
    app: AgentSession,
    *,
    initial_mode: PermissionMode = PermissionMode.AUTO,
    trusted: bool | None = None,
    trust_fn: Callable[[], bool | None] | None = None,
    on_reset: Callable[[], None] | None = None,
) -> None:
    """Bind permission mode state, PlanModeController sync, and mutators on ``app``."""
    session_any: Any = app
    previous_mode: list[PermissionMode] = [initial_mode]

    def get_effective_permission_mode() -> str:
        live_trusted = _resolve_trusted(trusted, trust_fn)
        return effective_permission_mode(session_any.permission_mode, live_trusted)

    def _sync_runtime_plan_flag(is_plan: bool) -> None:
        ctx_builder = getattr(getattr(app, "session", None), "context_builder", None)
        runtime_state = getattr(ctx_builder, "runtime_state", None)
        if runtime_state is not None:
            runtime_state.plan_mode = is_plan
            if is_plan:
                runtime_state.extra["plan_mode_hint"] = PLANNING_HINT
            else:
                runtime_state.extra.pop("plan_mode_hint", None)

    def set_permission_mode(
        mode: PermissionMode,
        *,
        sync_plan_controller: bool = True,
    ) -> tuple[PermissionMode, str | None]:
        live_trusted = _resolve_trusted(trusted, trust_fn)
        current: PermissionMode = session_any.permission_mode
        if live_trusted is False:
            if current is not PermissionMode.PLAN or mode is PermissionMode.PLAN:
                return (
                    current,
                    "untrusted directory is read-only; "
                    f"cannot switch to '{mode.value}'",
                )
            # Trust was revoked while planning: leaving plan must stay possible.
            mode = previous_mode[0]
        if mode is PermissionMode.PLAN and current is not PermissionMode.PLAN:
            previous_mode[0] = current
        session_any.permission_mode = mode
        effective = effective_permission_mode(mode, live_trusted)

        if sync_plan_controller:
            plan_ctrl = getattr(app, "plan_mode", None)
            if plan_ctrl is not None:
                if mode is PermissionMode.PLAN:
                    plan_ctrl.enter()
                else:
                    plan_ctrl.leave()

        _sync_runtime_plan_flag(mode is PermissionMode.PLAN)

        # Another runtime on the same tape may have switched since this one did.
        if mode is not current or mode is not _recorded_modes(app, initial_mode)[0]:
            app.session.tape.append_event(
                "permission.mode",
                {"mode": mode.value, "effective": effective},
            )
        return mode, None

    def _on_plan_approved() -> None:
        if session_any.permission_mode is PermissionMode.PLAN:
            set_permission_mode(previous_mode[0], sync_plan_controller=False)

    def cycle_mode() -> tuple[PermissionMode, str | None]:
        return set_permission_mode(cycle_permission_mode(session_any.permission_mode))

    def restore_recorded_mode() -> None:
        mode, previous = _recorded_modes(app, initial_mode)
        if _resolve_trusted(trusted, trust_fn) is not True:
            # accept_edits is a grant here, and a grant does not outlive its session.
            mode, previous = (
                initial_mode if m is PermissionMode.ACCEPT_EDITS else m
                for m in (mode, previous)
            )
        previous_mode[0] = previous
        session_any.permission_mode = mode
        is_plan = mode is PermissionMode.PLAN
        plan_ctrl = getattr(app, "plan_mode", None)
        if is_plan and plan_ctrl is not None:
            plan_ctrl.restore()
        _sync_runtime_plan_flag(is_plan)

    def reset_permission_mode() -> None:
        if on_reset is not None:
            on_reset()
        plan_ctrl = getattr(app, "plan_mode", None)
        if plan_ctrl is not None and hasattr(plan_ctrl, "reset"):
            plan_ctrl.reset(tape=app.record.tape)
        restore_recorded_mode()

    plan_ctrl = getattr(app, "plan_mode", None)
    if plan_ctrl is not None:
        plan_ctrl.on_approved = _on_plan_approved

    ctx_builder = getattr(getattr(app, "session", None), "context_builder", None)
    if (
        ctx_builder is not None
        and getattr(ctx_builder, "context_projection", None) is None
    ):
        ctx_builder.context_projection = RuntimeContextProjection()
        ctx_builder.runtime_state = RuntimeContextState()

    restore_recorded_mode()
    session_any._effective_permission_mode_fn = get_effective_permission_mode
    session_any.get_effective_permission_mode = get_effective_permission_mode
    session_any.set_permission_mode = set_permission_mode
    session_any.cycle_permission_mode = cycle_mode
    session_any.reset_permission_mode = reset_permission_mode

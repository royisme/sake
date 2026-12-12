"""``/compose`` — toggle compose orchestrator mode (C6).

Compose mode appends the compose orchestrator prompt + the
``<compose_skills>`` block (enumerating hidden ``compose:*`` skills)
to the system prompt. The agent becomes the orchestrator: it dispatches
work via subagents, routes decisions through ``compose:ask``, and
gates completion on verification evidence.

Grammar::

    /compose                  # toggle ON (or show status if already on)
    /compose <task>           # toggle ON and dispatch <task> as the prompt
    /compose off              # toggle OFF

The handler is a free function taking the router (which supplies
``runtime``) so this module has no base-class coupling — the router
binds it as ``_cmd_compose``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sake.app.commands.types import CommandResult

if TYPE_CHECKING:
    from sake.app.commands.router import SlashCommandRouter


async def handle_compose(router: SlashCommandRouter, args: list[str]) -> CommandResult:
    """Handle ``/compose`` and its sub-forms."""
    runtime = router.runtime

    # /compose off — turn it off.
    if args == ["off"]:
        if not runtime.run_state.compose_active:
            return CommandResult("Compose mode already off.")
        runtime.set_compose_mode(False)
        runtime.session.tape.append_event("compose", {"action": "off"})
        return CommandResult("Compose mode off.")

    # /compose (no args)  — toggle on, or show status.
    if not args:
        if runtime.run_state.compose_active:
            return CommandResult(
                "Compose mode is on. Use /compose off to disable, or "
                "/compose <task> to dispatch a new task."
            )
        runtime.set_compose_mode(True)
        runtime.session.tape.append_event("compose", {"action": "on"})
        return CommandResult("Compose mode on.")

    # /compose <task...> — turn on (idempotent) and dispatch as prompt.
    task = " ".join(args)
    if not runtime.run_state.compose_active:
        runtime.set_compose_mode(True)
        runtime.session.tape.append_event("compose", {"action": "on", "task": task})
        message = f"Compose mode on. Dispatching: {task}"
    else:
        message = f"Dispatching to compose: {task}"

    goal_suffix = " with verification evidence shown in the transcript"
    attached = _maybe_set_compose_goal(runtime, task + goal_suffix)
    if attached:
        message = f"{message} (judge goal attached)"
    return CommandResult(message, prompt=task)


def _maybe_set_compose_goal(runtime, condition: str) -> bool:
    """Set a judge goal for the compose task, unless one is already active."""
    try:
        from sake.agent.harness import Goal

        if runtime.goal is not None and runtime.goal.status == "active":
            return False
        runtime.goal = Goal(objective=condition, gate_kind="judge", status="active")
        runtime.refresh_goal_context()
        runtime.session.tape.append_event(
            "compose",
            {"action": "auto_goal", "condition": condition},
        )
        return True
    except Exception:
        return False

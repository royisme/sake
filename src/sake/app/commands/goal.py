"""``/goal`` — the control-plane command.

``/goal`` never reaches the model: it manages the harness ``Goal``
lifecycle (set / clear / pause / resume / gate / complete) and records
``goal`` tape events.

G4 grammar (judge-gate by default; shell-gate and no-gate are opt-in):

::

    /goal                                # show current goal
    /goal <text>                         # set with judge gate (default)
    /goal --shell <text>                 # propose a shell gate via propose_gate
    /goal --no-gate <text>               # set with no gate (complete manually)
    /goal clear | reset                  # clear the active goal
    /goal pause | resume                 # lifecycle
    /goal gate <cmd...>                  # set/replace the shell gate
    /goal complete                       # run shell gate (or mark complete)

Setting a goal also dispatches the objective text as the user prompt for
the turn (mirrors MiMo's ``template: "$ARGUMENTS"``) — the agent starts
pursuing it immediately. ``CommandResult(prompt=...)`` is the seam; the
router submits it via ``runtime.submit_user``.

See ``docs/tasks/goal-judge-plan.md`` §G4.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sake.agent.harness import Choice, Goal, GoalGateKind, Question
from sake.agent.harness.goals import change_goal
from sake.app.commands.types import CommandResult

if TYPE_CHECKING:
    from sake.app.commands.router import SlashCommandRouter


async def handle_goal(router: SlashCommandRouter, args: list[str]) -> CommandResult:
    """Handle ``/goal`` and its subcommands."""
    runtime = router.runtime
    ask_user = router.ask_user

    if not args:
        cap = getattr(getattr(runtime.session, "config", None), "max_goal_react", 12)
        return CommandResult(_render_goal_status(runtime.goal, max_react=cap))

    # /goal clear | reset  (reset is a MiMo-style alias)
    if args[0] in ("clear", "reset") and len(args) == 1:
        change_goal(runtime, "clear")
        return CommandResult("Goal cleared.")

    # /goal pause
    if args == ["pause"]:
        if runtime.goal is None:
            return CommandResult("No active goal.")
        change_goal(runtime, "pause")
        return CommandResult("Goal paused.")

    # /goal resume
    if args == ["resume"]:
        if runtime.goal is None:
            return CommandResult("No active goal.")
        change_goal(runtime, "resume")
        return CommandResult("Goal resumed.")

    # /goal gate <cmd...>
    if args[0] == "gate" and len(args) > 1:
        if runtime.goal is None:
            return CommandResult("No active goal.")
        gate = " ".join(args[1:])
        # /goal gate always switches the kind to "shell" — it's the
        # legacy setter that pairs with /goal complete. Pre-G4 callers
        # that constructed Goal(gate=...) now go through shell_gate=.
        change_goal(runtime, "gate", gate=gate)
        return CommandResult(f"Gate set: {gate}")

    # /goal complete
    if args == ["complete"]:
        return await _handle_complete(runtime)

    # /goal <new objective text>
    return await _handle_set(runtime, ask_user, args)


def _render_goal_status(goal: Goal | None, *, max_react: int = 12) -> str:
    """One-line / multi-line status per gate_kind."""
    if goal is None:
        return "No active goal."
    kind_label = {
        "judge": "judge",
        "shell": "shell",
        "none": "none",
    }.get(goal.gate_kind, goal.gate_kind)
    lines = [f"Goal ({goal.status}, {kind_label}): {goal.objective}"]
    if goal.gate_kind == "shell" and goal.shell_gate:
        lines.append(f"  gate: {goal.shell_gate}")
    if goal.gate_kind == "judge":
        lines.append(f"  judge re-entries: {goal.react}/{max_react}")
    return "\n".join(lines)


async def _handle_complete(runtime) -> CommandResult:  # type: ignore[no-untyped-def]
    """``/goal complete`` — run the shell gate or mark complete.

    The judge gate is NOT run here: it fires automatically at the loop's
    stop boundary via ``_goal_judge_gate`` (G3). ``/goal complete`` is
    the manual override for shell/no-gate goals.
    """
    if runtime.goal is None:
        return CommandResult("No active goal.")
    goal = runtime.goal
    # Judge-mode goals: explain that completion is automatic.
    if goal.gate_kind == "judge":
        return CommandResult(
            "Judge goals complete automatically at stop time; "
            "there is nothing to run manually. Use /goal clear to abort."
        )
    if goal.shell_gate == "":
        change_goal(runtime, "complete", evidence="manual")
        return CommandResult("Goal marked complete (no gate).")
    passed, output = await runtime.check_goal_gate()
    gate = goal.shell_gate
    if passed:
        change_goal(runtime, "complete", evidence="gate", gate=gate)
        return CommandResult("Goal complete — gate passed.")
    change_goal(runtime, "complete_blocked")
    return CommandResult("Gate failed; goal stays active:\n" + output[:1500])


async def _handle_set(  # type: ignore[no-untyped-def]
    runtime, ask_user, args: list[str]
) -> CommandResult:
    """``/goal [--shell | --no-gate] <text>`` — set a new goal."""
    # Parse the leading flag (if any). Only the first token is checked;
    # subsequent --flags are part of the objective text.
    flag: GoalGateKind | None = None
    if args and args[0] == "--shell":
        flag = "shell"
        args = args[1:]
    elif args and args[0] == "--no-gate":
        flag = "none"
        args = args[1:]
    if not args:
        return CommandResult(
            "Usage: /goal <text> | /goal --shell <text> | /goal --no-gate <text>"
        )

    objective = " ".join(args)

    # Default: judge gate, no AskUser round-trip (the most common case
    # and the one MiMo optimises for). The condition text itself becomes
    # the prompt for this turn — the agent starts working immediately.
    if flag is None:
        change_goal(runtime, "set", objective=objective, gate_kind="judge")
        # Dispatch the objective as the user turn (MiMo's $ARGUMENTS).
        return CommandResult(f"Goal set (judge): {objective}", prompt=objective)

    if flag == "none":
        change_goal(runtime, "set", objective=objective, gate_kind="none")
        return CommandResult(f"Goal set (no gate): {objective}", prompt=objective)

    # flag == "shell": legacy propose-gate flow. AskUser confirms or
    # declines; on decline we fall back to judge mode (the new default)
    # rather than the pre-G4 "no gate" — keeps the agent moving.
    gate = await runtime.propose_gate(objective)
    if gate is not None:
        answer = await ask_user(
            Question(
                prompt=f"Proposed completion gate: `{gate}` — use it?",
                options=[
                    Choice(label="Accept", value="accept"),
                    Choice(label="No gate (complete manually)", value="nogate"),
                    Choice(label="Cancel", value="cancel"),
                ],
            )
        )
        if answer == "cancel":
            return CommandResult("Goal not set.")
        if answer == "accept":
            change_goal(
                runtime, "set", objective=objective, gate_kind="shell", gate=gate
            )
            return CommandResult(
                f"Goal set (shell): {objective}\nGate: {gate}",
                prompt=objective,
            )
    else:
        answer = await ask_user(
            Question(
                prompt=(
                    "Could not derive a reliable completion gate. Proceed without one?"
                ),
                options=[
                    Choice(label="No gate (complete manually)", value="nogate"),
                    Choice(label="Cancel", value="cancel"),
                ],
            )
        )
        if answer == "cancel":
            return CommandResult("Goal not set.")

    # Declined shell gate or no gate derivable: fall back to no-gate mode.
    change_goal(runtime, "set", objective=objective, gate_kind="none")
    return CommandResult(f"Goal set (no gate): {objective}", prompt=objective)

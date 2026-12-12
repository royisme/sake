"""``/task`` — user-owned control-plane command for the task tree.

Mirrors ``/goal``'s structure (free function taking the router, bound as
``_cmd_task``). Critically, it shares the SAME state path as the model-owned
``task`` tool: both call ``runtime.tasks.apply(...)`` + ``record(...)`` so user
edits and model edits converge on one ledger. See
``mimo-context-tasks-subagents.md`` §4.

Grammar:
  /task                       — show the tree
  /task add <summary> [--parent T1]  — create a (sub)task
  /task done <id>             — mark complete
  /task abandon <id>          — mark abandoned
  /task start <id>            — mark in_progress
  /task rename <id> <summary> — rename
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sake.agent.harness.tasks import record
from sake.app.commands.types import CommandResult

if TYPE_CHECKING:
    from sake.agent.harness import AgentSession
    from sake.app.commands.router import SlashCommandRouter


async def handle_task(router: SlashCommandRouter, args: list[str]) -> CommandResult:
    """Handle ``/task`` and its subcommands."""
    runtime = router.runtime

    if not args or args == ["list"]:
        rendered = runtime.tasks.render()
        return CommandResult(rendered if rendered else "(no tasks)")

    action = args[0]

    # /task add <summary> [--parent T1]
    if action == "add":
        rest = args[1:]
        parent_id: str | None = None
        if "--parent" in rest:
            i = rest.index("--parent")
            if i + 1 >= len(rest):
                return CommandResult("Usage: /task add <summary> [--parent <id>]")
            parent_id = rest[i + 1]
            rest = rest[:i] + rest[i + 2 :]
        summary = " ".join(rest).strip()
        if not summary:
            return CommandResult("Usage: /task add <summary> [--parent <id>]")
        return _apply_and_render(
            runtime, "create", summary=summary, parent_id=parent_id
        )

    # /task done|abandon|start <id>
    if action in {"done", "abandon", "start"}:
        if len(args) < 2:
            return CommandResult(f"Usage: /task {action} <id>")
        task_id = args[1]
        verb = {"done": "complete", "abandon": "abandon", "start": "start"}[action]
        return _apply_and_render(runtime, verb, id=task_id)

    # /task rename <id> <summary...>
    if action == "rename":
        if len(args) < 3:
            return CommandResult("Usage: /task rename <id> <summary>")
        return _apply_and_render(
            runtime, "rename", id=args[1], summary=" ".join(args[2:])
        )

    return CommandResult(
        "Usage: /task [add <summary> [--parent <id>] | start|done|abandon <id> | "
        "rename <id> <summary>]"
    )


def _apply_and_render(
    runtime: AgentSession,
    action: str,
    *,
    id: str | None = None,
    summary: str | None = None,
    parent_id: str | None = None,
) -> CommandResult:
    """Apply a mutation through the shared ledger path, persist, refresh.

    Same path the model-owned ``task`` tool uses, so user and model edits land
    in one consistent state (and one tape event log).
    """
    if action == "create":
        # Let the ledger assign the id; record the assigned id so replay
        # reproduces the tree exactly.
        new_id, result = runtime.tasks.create(summary or "(untitled task)", parent_id)
        if new_id is not None:
            record(
                runtime.session.tape,
                action="create",
                id=new_id,
                summary=summary,
                parent_id=parent_id,
            )
        runtime.refresh_task_ledger()
        return CommandResult(result)
    result = runtime.tasks.apply(action, id=id, summary=summary, parent_id=parent_id)
    record(
        runtime.session.tape,
        action=action,
        id=id,
        summary=summary,
        parent_id=parent_id,
    )
    runtime.refresh_task_ledger()
    return CommandResult(result)

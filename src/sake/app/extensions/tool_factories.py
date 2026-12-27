"""Built-in extension-backed tool factories."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any, Literal

from pydantic import BaseModel, Field, create_model, model_validator

from sake.agent.agents import AgentRegistry
from sake.agent.harness.tasks import record
from sake.agent.tools import (
    ToolDefinition,
    ToolExecutionError,
    ToolOutput,
    ToolPermission,
    ToolSideEffect,
)

SubagentSpawner = Callable[..., Awaitable[str]]


def make_subagent_tool(
    spawner: SubagentSpawner, agents: AgentRegistry
) -> ToolDefinition:
    """Build the ``subagent`` tool over the enabled subagent definitions."""
    names = [d.name for d in agents.definitions() if d.mode == "subagent"]
    if names:
        from typing import cast as _cast

        agent_type: Any = _cast(Any, Literal[tuple(names)]) | None  # type: ignore[valid-type]
    else:
        agent_type = type(None)
    default_help = (
        "Omit for the default 'general' agent."
        if agents.get_enabled("general") is not None
        else "Specify an enabled agent."
    )

    input_model: type[BaseModel] = create_model(
        "SubagentInput",
        task=(
            str,
            Field(
                description=(
                    "A self-contained task for the sub-agent to complete. Most"
                    " agents also get an excerpt of the recent parent turns;"
                    " some (such as `explore`) get the task alone, so write it"
                    " to stand on its own. The sub-agent returns only a final"
                    " answer."
                ),
            ),
        ),
        agent=(
            agent_type,
            Field(
                default=None,
                description=(
                    "Named agent type to use (see the tool description for the list). "
                    f"{default_help}"
                ),
            ),
        ),
        model=(
            str | None,
            Field(
                default=None,
                description=(
                    "Optional model override. Omit to use the agent's configured"
                    " model; or a model id / shortcut (e.g. 'sonnet') for a"
                    " cheaper run in the same profile; or 'profile@model' to run"
                    " on another profile."
                ),
            ),
        ),
    )

    roster = "\n".join(f"- {d.name}: {d.description}" for d in agents.definitions())

    async def handler(args: BaseModel) -> ToolOutput:
        if not isinstance(args, input_model):  # pragma: no cover - executor validates
            msg = "invalid subagent arguments"
            raise ToolExecutionError(msg)
        _args: Any = args
        defn = (
            agents.get_enabled(_args.agent)
            if _args.agent
            else agents.get_enabled("general")
        )
        if defn is None:
            available = ", ".join(agents.names())
            requested = _args.agent or "general"
            msg = f"unknown or disabled agent {requested!r}; available: {available}"
            raise ToolExecutionError(msg)
        if defn.mode == "primary":
            msg = (
                f"agent {defn.name!r} has mode=primary and cannot be "
                "dispatched as a sub-agent"
            )
            raise ToolExecutionError(msg)
        result = await spawner(
            _args.task,
            model=_args.model or defn.model,
            tools=list(defn.tools) if defn.tools is not None else None,
            prompt=defn.prompt,
            context=defn.context,
        )
        return ToolOutput(content=result)

    return ToolDefinition(
        name="subagent",
        description=(
            "Spawn a one-level sub-agent to handle a self-contained sub-task "
            "end-to-end; it returns only its final answer. Some agents (such as "
            "`explore`) see only the task, so write it to stand alone. Pick an "
            "`agent` type:\n"
            f"{roster}\n"
            "Set `model` to override the agent's model — a cheaper model "
            "(e.g. 'sonnet') or another profile ('profile@model')."
        ),
        input_model=input_model,
        handler=handler,
        side_effect=ToolSideEffect.WRITE,
        permission=ToolPermission.WRITE_WORKSPACE,
        timeout_seconds=1800,
    )


class _TaskInput(BaseModel):
    """Input for the ``task`` tool."""

    action: Literal["create", "start", "complete", "abandon", "rename", "list"]
    id: str | None = Field(
        default=None,
        description="Task id (T1, T1.2, …). Required for non-create actions.",
    )
    summary: str | None = Field(
        default=None,
        description="Task summary. Required for create/rename.",
    )
    parent_id: str | None = Field(
        default=None,
        description="Parent task id to nest under (creates a subtask).",
    )

    @model_validator(mode="after")
    def _validate_action_fields(self) -> _TaskInput:
        if self.action == "create" and not self.summary:
            raise ValueError("create requires a summary")
        if self.action == "rename" and (not self.id or not self.summary):
            raise ValueError("rename requires id and summary")
        if self.action in {"start", "complete", "abandon"} and not self.id:
            raise ValueError(f"{self.action} requires an id")
        return self


def make_task_tool(session: Any) -> ToolDefinition:
    """Build the ``task`` tool: manage the model-owned task tree."""

    async def handler(args: BaseModel) -> ToolOutput:
        if not isinstance(args, _TaskInput):  # pragma: no cover - executor validates
            msg = "invalid task arguments"
            raise ToolExecutionError(msg)
        if args.action == "list":
            return ToolOutput(content=session.tasks.render() or "(no tasks)")
        if args.action == "create":
            new_id, result = session.tasks.create(
                args.summary or "(untitled task)", args.parent_id
            )
            if new_id is not None:
                record(
                    session.session.tape,
                    action="create",
                    id=new_id,
                    summary=args.summary,
                    parent_id=args.parent_id,
                )
            return ToolOutput(content=f"{result}\n\n{session.tasks.render()}")
        result = session.tasks.apply(
            args.action,
            id=args.id,
            summary=args.summary,
            parent_id=args.parent_id,
        )
        record(
            session.session.tape,
            action=args.action,
            id=args.id,
            summary=args.summary,
            parent_id=args.parent_id,
        )
        return ToolOutput(content=f"{result}\n\n{session.tasks.render()}")

    return ToolDefinition(
        name="task",
        description=(
            "Manage the task tree: decompose work into trackable subtasks. "
            "Actions: create (needs summary, optional parent_id), start/complete/"
            "abandon (need id), rename (needs id + summary), list. Use this "
            "whenever work has 3+ steps so progress survives compaction."
        ),
        input_model=_TaskInput,
        handler=handler,
        side_effect=ToolSideEffect.NONE,
        permission=ToolPermission.READ_WORKSPACE,
    )

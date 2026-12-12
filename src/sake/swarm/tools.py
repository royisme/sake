"""Model-facing swarm tool surface (swarm.md §6).

Registered only for active swarm participants. Caller identity is bound from
the immutable ``(SwarmService, member_name)`` closure — tool arguments can
never spoof ``sender``. Workers receive the read-only action subset.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, Field, model_validator

from sake.agent.tools import (
    ToolDefinition,
    ToolExecutionError,
    ToolOutput,
    ToolPermission,
    ToolSideEffect,
)
from sake.swarm.board import BoardMessage
from sake.swarm.types import SwarmError

if TYPE_CHECKING:
    from sake.swarm.service import SwarmService
    from sake.swarm.types import SwarmMember

# The /swarm slash protocol shared by app/commands/swarm.py and the server's
# read-only intercept: server/ may import swarm/ but never app/.
SLASH_RESERVED_SUBCOMMANDS = frozenset({"status", "board", "stop"})
SLASH_READONLY_SUBCOMMANDS = frozenset({"status", "board"})

SWARM_TOOL_NAMES: tuple[str, ...] = (
    "swarm",
    "post_message",
    "read_board",
    "swarm_wait",
)


@dataclass(frozen=True)
class SwarmToolContext:
    """One participant's immutable binding to its swarm service.

    ``member_name`` is the authenticated ``sender`` for every board action.
    ``worker_ready(member_name, session_id)`` finalizes a freshly added worker
    session and ``title_setter`` renames the swarm; both are injected by the
    composition root.
    """

    service: SwarmService
    member_name: str
    role: Literal["coordinator", "worker"]
    models_report: Callable[[], str]
    worker_ready: Callable[[str, str], None] | None = None
    title_setter: Callable[[str], str] | None = None


class _SwarmActionInput(BaseModel):
    action: Literal["title", "models", "status", "add", "model", "kill"]
    name: str | None = Field(
        default=None, description="Target member (add/model/kill)."
    )
    brief: str | None = Field(default=None, description="Worker task brief (add).")
    model: str | None = Field(default=None, description="Model spec (add/model).")
    title: str | None = Field(default=None, description="New swarm title (title).")
    workspace: Literal["inherit", "share"] = Field(
        default="inherit",
        description="Worker workspace mode; 'share' isolates in a git worktree.",
    )
    fork: str | None = Field(
        default=None,
        description=(
            "Existing member (or 'coordinator') whose tape history the new "
            "worker forks from (add)."
        ),
    )
    tasks: list[str] | None = Field(
        default=None,
        description=(
            "One shard objective per worker: spawns name-1..name-n, each with "
            "its slice appended to the brief (add)."
        ),
    )
    n: int | None = Field(
        default=None,
        description="Number of identical workers name-1..name-n (add).",
    )

    @model_validator(mode="after")
    def _require_action_fields(self) -> _SwarmActionInput:
        if self.tasks is not None and self.n is not None:
            raise ValueError("add takes tasks or n, not both")
        if self.n is not None and self.n < 1:
            raise ValueError("n must be at least 1")
        if self.tasks is not None and not self.tasks:
            raise ValueError("tasks must not be empty")
        if self.fork is not None and self.action != "add":
            raise ValueError("fork is only valid with action='add'")
        if self.action == "add" and not self.name:
            raise ValueError("add requires name")
        if self.action == "add" and not (self.brief or self.tasks or (self.n or 0) > 1):
            raise ValueError("add requires name and brief")
        if self.action == "model" and not (self.name and self.model):
            raise ValueError("model requires name and model")
        if self.action == "kill" and not self.name:
            raise ValueError("kill requires name")
        if self.action == "title" and not self.title:
            raise ValueError("title requires title")
        return self


class _PostMessageInput(BaseModel):
    text: str = Field(description="Board text; @name / @all mentions route wake-ups.")


class _ReadBoardInput(BaseModel):
    since: int | None = Field(
        default=None, description="Only messages with seq greater than this."
    )
    seqs: list[int] | None = Field(
        default=None, description="Explicit seq set (sparse read)."
    )
    limit: int = Field(default=20, description="Maximum messages returned.")


class _SwarmWaitInput(BaseModel):
    since: int = Field(description="Deliver unread posts above this cursor, then park.")
    mentions_only: bool = Field(
        default=True,
        description="Deliver only posts that @mention you or @all.",
    )


def render_messages(messages: list[BoardMessage]) -> str:
    if not messages:
        return "(no board messages)"
    return "\n".join(f"[#{m.seq}] {m.sender}: {m.text}" for m in messages)


def render_status(service: SwarmService) -> str:
    lines = [f"swarm {service.roster.swarm_id}"]
    for member in service.roster.members():
        model = member.resolved_model_id or member.requested_model or "-"
        state = member.state.value
        if member.stop_reason:
            state = f"{state} ({member.stop_reason})"
        lines.append(
            f"- {member.name} [{member.role}] {state} "
            f"model={model} pending={len(member.pending_seqs)}"
        )
    return "\n".join(lines)


async def _swarm_action(args: BaseModel, context: SwarmToolContext) -> ToolOutput:
    if not isinstance(args, _SwarmActionInput):  # pragma: no cover - executor validates
        msg = "invalid swarm arguments"
        raise ToolExecutionError(msg)
    if context.role == "worker" and args.action not in ("status", "models"):
        raise ToolExecutionError(
            f"worker {context.member_name!r} may only use swarm actions "
            "'status' and 'models'"
        )
    service = context.service
    try:
        if args.action == "status":
            return ToolOutput(content=render_status(service))
        if args.action == "models":
            return ToolOutput(content=context.models_report())
        if args.action == "add":
            return await _do_add(args, context)
        if args.action == "model":
            member = await service.switch_model(args.name or "", args.model or "")
            return ToolOutput(
                content=(
                    f"member {member.name!r} now on "
                    f"{member.resolved_auth_profile}@{member.resolved_model_id}."
                )
            )
        if args.action == "kill":
            member = await service.kill(args.name or "")
            content = f"member {member.name!r} killed."
            removal = service.removal_for(member.name)
            if removal is not None:
                content = f"{content}\n{removal.describe()}"
            return ToolOutput(content=content)
        if context.title_setter is None:
            msg = "swarm title setting is not configured"
            raise ToolExecutionError(msg)
        return ToolOutput(content=context.title_setter(args.title or ""))
    except SwarmError as exc:
        raise ToolExecutionError(str(exc)) from exc


async def _do_add(args: _SwarmActionInput, context: SwarmToolContext) -> ToolOutput:
    name = args.name or ""
    brief = args.brief or ""
    count = args.n or 0
    shards = args.tasks or ([brief] * count if count > 1 else None)
    if shards is not None:
        briefs = _shard_briefs(brief, shards) if args.tasks else shards
        members = await context.service.add_sharded(
            name,
            briefs,
            fork=args.fork,
            requested_model=args.model,
            workspace=args.workspace,
        )
        for member in members:
            if context.worker_ready is not None:
                context.worker_ready(member.name, member.session_id)
        return ToolOutput(content=_sharded_summary(members))
    member = await _spawn_one(name, brief, args, context)
    if context.worker_ready is not None:
        context.worker_ready(member.name, member.session_id)
    content = f"worker {member.name!r} added; its brief was posted to the board."
    if member.worktree_warning:
        content = f"{content}\nwarning: {member.worktree_warning}"
    return ToolOutput(content=content)


async def _spawn_one(
    name: str, brief: str, args: _SwarmActionInput, context: SwarmToolContext
) -> SwarmMember:
    if args.fork is not None:
        return await context.service.add_forked(
            name,
            brief,
            source=args.fork,
            requested_model=args.model,
            workspace=args.workspace,
        )
    return await context.service.add(
        name, brief, requested_model=args.model, workspace=args.workspace
    )


def _shard_briefs(brief: str, tasks: list[str]) -> list[str]:
    total = len(tasks)
    return [
        f"{brief}\n\nShard {index}/{total}: {task}".strip()
        for index, task in enumerate(tasks, start=1)
    ]


def _sharded_summary(members: list[SwarmMember]) -> str:
    names = ", ".join(member.name for member in members)
    lines = [f"{len(members)} workers added: {names}."]
    lines.extend(
        f"warning: {member.worktree_warning}"
        for member in members
        if member.worktree_warning
    )
    return "\n".join(lines)


async def _post_message(args: BaseModel, context: SwarmToolContext) -> ToolOutput:
    if not isinstance(args, _PostMessageInput):  # pragma: no cover - executor validates
        msg = "invalid post_message arguments"
        raise ToolExecutionError(msg)
    message = await context.service.post(context.member_name, args.text)
    return ToolOutput(content=f"posted board #{message.seq}.")


async def _read_board(args: BaseModel, context: SwarmToolContext) -> ToolOutput:
    if not isinstance(args, _ReadBoardInput):  # pragma: no cover - executor validates
        msg = "invalid read_board arguments"
        raise ToolExecutionError(msg)
    messages = await context.service.read_board(
        context.member_name, since=args.since, seqs=args.seqs, limit=args.limit
    )
    return ToolOutput(content=render_messages(messages))


async def _swarm_wait(args: BaseModel, context: SwarmToolContext) -> ToolOutput:
    if not isinstance(args, _SwarmWaitInput):  # pragma: no cover - executor validates
        msg = "invalid swarm_wait arguments"
        raise ToolExecutionError(msg)
    try:
        messages, terminate = await context.service.park_member(
            context.member_name, args.since, args.mentions_only
        )
    except SwarmError as exc:
        raise ToolExecutionError(str(exc)) from exc
    if terminate:
        return ToolOutput(
            content="Parked on the board; a matching post will wake you.",
            terminate=True,
        )
    return ToolOutput(content=render_messages(messages))


def _swarm_description(worker: bool) -> str:
    text = (
        "Operate this session's swarm. Actions: status (roster and states), "
        "models (allowlisted model metadata), add (spawn a worker with name "
        "and brief; 'tasks' shards one brief per name-1..name-n worker, 'n' "
        "clones it n times, 'fork' seeds the worker from a member's tape), "
        "model (rebind a WAITING/STOPPED member), kill (tombstone "
        "a member), title (rename the swarm)."
    )
    if worker:
        text += " This worker may only use status and models."
    return text


def make_swarm_tools(context: SwarmToolContext) -> list[ToolDefinition]:
    """Build the role-appropriate swarm tool set for one participant."""
    worker = context.role == "worker"
    tools = [
        ToolDefinition(
            name="swarm",
            description=_swarm_description(worker),
            input_model=_SwarmActionInput,
            handler=lambda args: _swarm_action(args, context),
            side_effect=ToolSideEffect.WRITE,
            permission=ToolPermission.WRITE_WORKSPACE,
        ),
        ToolDefinition(
            name="post_message",
            description=(
                "Append one message to the swarm board. Your sender identity "
                "is bound to this session. @name / @all mentions route wake-ups."
            ),
            input_model=_PostMessageInput,
            handler=lambda args: _post_message(args, context),
            side_effect=ToolSideEffect.WRITE,
            permission=ToolPermission.WRITE_WORKSPACE,
        ),
        ToolDefinition(
            name="read_board",
            description=(
                "Read swarm board messages. 'since' returns posts after that "
                "seq; 'seqs' does a sparse read; 'limit' caps output (1-100). "
                "Sequential reads advance your cursor."
            ),
            input_model=_ReadBoardInput,
            handler=lambda args: _read_board(args, context),
            side_effect=ToolSideEffect.READ,
            permission=ToolPermission.READ_WORKSPACE,
        ),
        ToolDefinition(
            name="swarm_wait",
            description=(
                "Deliver unread board posts above 'since', then park this "
                "session until a matching post wakes you. Use whenever you "
                "are waiting on other members."
            ),
            input_model=_SwarmWaitInput,
            handler=lambda args: _swarm_wait(args, context),
            side_effect=ToolSideEffect.WRITE,
            permission=ToolPermission.WRITE_WORKSPACE,
        ),
    ]
    return tools

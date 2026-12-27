"""/swarm slash command: activation, reserved subcommands, and the session gate.

Activation mounts a ``SwarmService`` on the coordinator session, registers
the swarm tools (respecting the profile tool allow-list), and appends the
swarm prompt section; ``/reload`` re-injects both through the same
composition-root hooks. Reserved subcommands never feed the model.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from sake.app.commands.types import CommandResult
from sake.app.swarm_builder import (
    SwarmBinding,
    SwarmMemberSpec,
    allowlist_allows,
    binding_for,
    builder_for,
    clear_binding,
    coordinator_prompt,
    models_report,
    resolve_model_spec,
    set_binding,
    swarm_dir,
)
from sake.host import AgentHost
from sake.swarm.service import SwarmService
from sake.swarm.tools import (
    SLASH_RESERVED_SUBCOMMANDS,
    SwarmToolContext,
    make_swarm_tools,
    render_messages,
    render_status,
)
from sake.swarm.types import MemberState, SwarmError

if TYPE_CHECKING:
    from sake.agent.harness import AgentSession
    from sake.app.commands.router import SlashCommandRouter

_USAGE = (
    "Usage: /swarm <goal> — activate a swarm and hand it the goal\n"
    "       /swarm status | board | stop"
)

_BLOCKED_COMMANDS = frozenset(
    {"new", "clear", "resume", "fork", "profile", "rewind", "undo"}
)


def swarm_gate(
    router: SlashCommandRouter, command: str, args: list[str]
) -> CommandResult | None:
    """Refuse session-switching commands while a swarm is mounted.

    ``/resume`` onto an internal worker session is refused even without an
    active swarm. Returns None when the command may proceed.
    """
    if command == "swarm":
        return None
    if command == "resume" and args and _is_internal(router, args[0]):
        return CommandResult(
            f"Session {args[0]!r} is an internal swarm worker session; resume "
            "a user session instead."
        )
    if command not in _BLOCKED_COMMANDS:
        return None
    service = _service_for(router)
    if service is None:
        return None
    return CommandResult(
        f"Swarm {service.roster.swarm_id} is active — run /swarm stop first "
        f"to use /{command}."
    )


async def handle_swarm(router: SlashCommandRouter, args: list[str]) -> CommandResult:
    """Run /swarm: reserved subcommands or goal-text activation."""
    if not args:
        return CommandResult(_USAGE)
    head, rest = args[0], args[1:]
    if head in SLASH_RESERVED_SUBCOMMANDS:
        if rest:
            return CommandResult(f"Usage: /swarm {head}")
        if head == "status":
            return CommandResult(_status_text(router))
        if head == "board":
            return CommandResult(_board_text(router))
        return await _stop(router)
    return await _activate(router, " ".join(args))


def _status_text(router: SlashCommandRouter) -> str:
    service = _service_for(router)
    if service is None:
        return "No active swarm."
    return render_status(service)


def _board_text(router: SlashCommandRouter) -> str:
    service = _service_for(router)
    if service is None:
        return "No active swarm."
    return render_messages(service.board.messages[-20:])


def _host_of(router: SlashCommandRouter) -> AgentHost | None:
    host = router.host
    return host if isinstance(host, AgentHost) else None


def _service_for(router: SlashCommandRouter) -> SwarmService | None:
    host = _host_of(router)
    if host is None:
        return None
    sid = router.active_session_id or router.runtime.record.meta.id
    for service in host.services:
        if not isinstance(service, SwarmService):
            continue
        if any(
            member.role == "coordinator" and member.session_id == sid
            for member in service.roster.members()
        ):
            return service
    return None


def _is_internal(router: SlashCommandRouter, session_id: str) -> bool:
    try:
        record = router.runtime.store.load(session_id)
    except FileNotFoundError:
        return False
    return record.meta.internal


async def _activate(router: SlashCommandRouter, goal: str) -> CommandResult:
    host = _host_of(router)
    if host is None:
        return CommandResult("/swarm needs an in-process AgentHost; none was injected.")
    runtime = router.runtime
    sid = router.active_session_id or runtime.record.meta.id
    existing = binding_for(runtime)
    if existing is not None:
        return CommandResult(
            message=(
                f"Swarm {existing.service.roster.swarm_id} is already active; "
                "the goal was delivered to the coordinator."
            ),
            prompt=goal,
        )
    service = SwarmService(
        host,
        swarm_id=sid,
        coordinator_sid=sid,
        swarm_dir=swarm_dir(host.workspace, sid),
        model_resolver=resolve_model_spec,
        member_prepare=builder_for(host).prepare_member,
    )
    try:
        await service.start()
    except SwarmError as exc:
        host.unpin_session(sid, service._pin_owner)
        return CommandResult(f"Swarm activation failed: {exc}")
    host.services.append(service)
    if service not in host._started_services:
        host._started_services.append(service)
    _rehydrate_specs(host, service)
    _mount_coordinator(host, runtime, service)
    return CommandResult(
        message=f"Swarm {service.roster.swarm_id} active — goal delivered.",
        prompt=goal,
    )


def _rehydrate_specs(host: AgentHost, service: SwarmService) -> None:
    """Register specs for recovered workers and refresh cached sessions."""
    builder = builder_for(host)
    for member in service.roster.members():
        if member.role != "worker" or member.state is MemberState.KILLED:
            continue
        builder.specs[member.session_id] = SwarmMemberSpec(
            session_id=member.session_id,
            member_name=member.name,
            swarm_id=service.roster.swarm_id,
            owner_session_id=member.owner_session_id,
            service=service,
        )
        cached = host.get_session(member.session_id)
        if cached is not None:
            builder.customize(cached)


def _mount_coordinator(
    host: AgentHost, runtime: AgentSession, service: SwarmService
) -> None:
    coordinator = next(
        member for member in service.roster.members() if member.role == "coordinator"
    )
    service.member_ready = _worker_ready(host, service)
    context = SwarmToolContext(
        service=service,
        member_name=coordinator.name,
        role="coordinator",
        models_report=models_report,
        title_setter=_title_setter(runtime),
    )
    tools = [
        tool
        for tool in make_swarm_tools(context)
        if allowlist_allows(runtime, tool.name)
    ]
    section = coordinator_prompt(service.roster.swarm_id)
    set_binding(
        runtime,
        SwarmBinding(
            service=service,
            member_name=coordinator.name,
            role="coordinator",
            tools=tools,
            prompt_section=section,
        ),
    )
    registered = set(runtime.session.tools.names())
    for tool in tools:
        if tool.name not in registered:
            runtime.session.tools.register(tool)
    runtime.session.set_config(
        runtime.session.config.model_copy(
            update={
                "system_prompt": f"{runtime.session.config.system_prompt}\n\n{section}"
            }
        )
    )


def _worker_ready(host: AgentHost, service: SwarmService) -> Callable[[str, str], None]:
    """Finalize a freshly added worker session before its brief is posted."""

    def hook(member_name: str, session_id: str) -> None:
        session = host.get_session(session_id)
        if session is None:
            return
        member = service.roster.require(member_name)
        builder = builder_for(host)
        builder.specs[session_id] = SwarmMemberSpec(
            session_id=session_id,
            member_name=member_name,
            swarm_id=service.roster.swarm_id,
            owner_session_id=member.owner_session_id,
            service=service,
        )
        builder.customize(session)

    return hook


def _title_setter(runtime: AgentSession) -> Callable[[str], str]:
    def setter(title: str) -> str:
        runtime.record.meta.title = f"Swarm: {title}"
        runtime.record.meta.updated = datetime.now(UTC)
        runtime.record.tape.rewrite()
        return f"swarm titled {title!r}."

    return setter


async def _stop(router: SlashCommandRouter) -> CommandResult:
    service = _service_for(router)
    if service is None:
        return CommandResult("No active swarm.")
    host = _host_of(router)
    assert host is not None
    runtime = router.runtime
    swarm_id = service.roster.swarm_id
    clear_binding(runtime)
    host.services.remove(service)
    if service in host._started_services:
        host._started_services.remove(service)
    builder_for(host).forget(swarm_id)
    runtime.reload_extensions()
    await service.stop()
    return CommandResult(f"Swarm {swarm_id} stopped.")

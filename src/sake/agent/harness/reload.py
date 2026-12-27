"""Runtime reload and record replacement helpers for ``AgentSession``."""

from __future__ import annotations

from typing import Any, Protocol

from sake.agent.harness.tasks import TaskLedger
from sake.agent.runtime import RuntimeSession
from sake.session import SessionRecord


class ReloadHost(Protocol):
    """Session slice for reload and record replacement.

    ``rewire_session_fn`` is an injected app-layer callback; ``rebuild_prompt``
    / ``build_registry`` are injected factories. ``refresh_task_ledger`` is a
    facade method this module calls back into. Structural.
    """

    record: SessionRecord
    session: RuntimeSession
    tasks: TaskLedger
    skills: list[Any]
    commands: dict[str, Any]
    extension_manager: Any | None
    set_skill_enabled_fn: Any | None
    rewire_session_fn: Any | None
    rebuild_prompt: Any | None
    build_registry: Any | None

    def refresh_task_ledger(self) -> None: ...
    def bind_memory_resolver(self) -> None: ...


def _rebind_modes(owner: ReloadHost) -> None:
    for attr in ("codemode", "context_mode"):
        rebind = getattr(getattr(owner, attr, None), "rebind_after_reload", None)
        if rebind is not None:
            rebind()


def _preserve_projection_and_plan(
    owner: ReloadHost, prev_builder: Any, *, reset_projection: bool
) -> None:
    projection = getattr(prev_builder, "context_projection", None)
    if projection is not None and reset_projection:
        projection.reset()
    builder = owner.session.context_builder
    builder.context_projection = projection
    builder.runtime_state = getattr(prev_builder, "runtime_state", None)
    if reset_projection:
        reset_fn = getattr(owner, "reset_permission_mode", None)
        if callable(reset_fn):
            reset_fn()
        else:
            if (runtime_state := builder.runtime_state) is not None:
                runtime_state.plan_mode = False
            plan_mode = getattr(owner, "plan_mode", None)
            if plan_mode is not None and hasattr(plan_mode, "reset"):
                plan_mode.reset(tape=owner.record.tape)
    plan_mode = getattr(owner, "plan_mode", None)
    if plan_mode is not None:
        owner.session.plan_mode = plan_mode  # type: ignore[attr-defined]


def replace_record(owner: ReloadHost, record: SessionRecord) -> None:
    """Replace the active session record and runtime tape."""
    prev_builder = owner.session.context_builder
    owner.record = record
    owner.session = RuntimeSession(
        owner.session.config,
        owner.session.tools,
        policy=owner.session.executor.policy,
        stream_sinks=owner.session.stream_sinks,
        tool_event_sinks=owner.session.tool_event_sinks,
        tape=record.tape,
    )
    _preserve_projection_and_plan(owner, prev_builder, reset_projection=True)
    owner.tasks = TaskLedger.from_tape(record.tape.entries)
    run_state = getattr(owner, "run_state", None)
    if run_state is not None:
        run_state.side_query_ledger.clear()
    owner.refresh_task_ledger()
    owner.bind_memory_resolver()
    if owner.rewire_session_fn is not None:
        owner.rewire_session_fn(owner)
    _rebind_modes(owner)


def reload_extensions(owner: ReloadHost) -> str:
    """Re-scan commands/skills and rebuild prompt + tool registry."""
    if owner.rebuild_prompt is None or owner.build_registry is None:
        return "No extension reload configured."
    manager = getattr(owner, "extension_manager", None)
    if manager is not None:
        manager.reload()
    system_prompt = owner.rebuild_prompt(owner, owner.skills)
    registry = owner.build_registry(owner)
    new_config = owner.session.config.model_copy(
        update={"system_prompt": system_prompt},
    )
    prev_builder = owner.session.context_builder
    owner.session = RuntimeSession(
        new_config,
        registry,
        policy=owner.session.executor.policy,
        stream_sinks=owner.session.stream_sinks,
        tool_event_sinks=owner.session.tool_event_sinks,
        tape=owner.record.tape,
    )
    _preserve_projection_and_plan(owner, prev_builder, reset_projection=False)
    owner.refresh_task_ledger()
    owner.bind_memory_resolver()
    if owner.rewire_session_fn is not None:
        owner.rewire_session_fn(owner)
    _rebind_modes(owner)
    return f"Reloaded {len(owner.skills)} skill(s), {len(owner.commands)} command(s)."


def set_skill_enabled(owner: ReloadHost, name: str, *, enabled: bool) -> str:
    """Enable/disable a skill by name through the injected app/capability hook."""
    if owner.set_skill_enabled_fn is None:
        return f"Skill toggling not configured for {name}."
    return owner.set_skill_enabled_fn(owner, name, enabled)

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


def replace_record(owner: ReloadHost, record: SessionRecord) -> None:
    """Replace the active session record and runtime tape."""
    owner.record = record
    owner.session = RuntimeSession(
        owner.session.config,
        owner.session.tools,
        policy=owner.session.executor.policy,
        stream_sinks=owner.session.stream_sinks,
        tool_event_sinks=owner.session.tool_event_sinks,
        tape=record.tape,
    )
    owner.tasks = TaskLedger.from_tape(record.tape.entries)
    run_state = getattr(owner, "run_state", None)
    if run_state is not None:
        run_state.side_query_ledger.clear()
    owner.refresh_task_ledger()
    owner.bind_memory_resolver()
    if owner.rewire_session_fn is not None:
        owner.rewire_session_fn(owner)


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
    owner.session = RuntimeSession(
        new_config,
        registry,
        policy=owner.session.executor.policy,
        stream_sinks=owner.session.stream_sinks,
        tool_event_sinks=owner.session.tool_event_sinks,
        tape=owner.record.tape,
    )
    owner.refresh_task_ledger()
    owner.bind_memory_resolver()
    if owner.rewire_session_fn is not None:
        owner.rewire_session_fn(owner)
    return f"Reloaded {len(owner.skills)} skill(s), {len(owner.commands)} command(s)."


def set_skill_enabled(owner: ReloadHost, name: str, *, enabled: bool) -> str:
    """Enable/disable a skill by name through the injected app/capability hook."""
    if owner.set_skill_enabled_fn is None:
        return f"Skill toggling not configured for {name}."
    return owner.set_skill_enabled_fn(owner, name, enabled)

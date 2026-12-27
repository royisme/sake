"""Injection-seam factories for `build_app_runtime`."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from sake import config
from sake.agent.agents import AgentRegistry
from sake.agent.harness import AgentSession
from sake.agent.harness.session import GateRunner
from sake.agent.memory.tools import MEMORY_TOOL_NAMES
from sake.agent.runtime import ApprovalRequest
from sake.agent.tools import ToolDefinition, ToolRegistry
from sake.agent.tools.operations import Operations
from sake.app.extensions import (
    ExtensionManager,
    Skill,
    discover_skills,
    load_commands,
    make_skill_tool,
    make_subagent_tool,
    make_task_tool,
)
from sake.app.mcp_wiring import mcp_prompt_block, sync_mcp_tools
from sake.app.policy import approval_event_handler
from sake.app.swarm_builder import binding_for
from sake.capability.modes import modes_prompt_sections
from sake.capability.prompts import build_system_prompt
from sake.capability.runtime_factory import (
    compact_policy_from_prefs as _compact_policy_from_prefs,
)
from sake.capability.runtime_factory import (
    load_prompt_pack_fragments,
)
from sake.capability.runtime_factory import (
    resolve_session_record as _resolve_record,
)
from sake.capability.runtime_hooks import (
    attach_runtime_telemetry,
    capability_gate_runner,
)
from sake.capability.runtime_hooks import (
    rebuild_judge_fn as _rebuild_judge_fn,
)
from sake.capability.runtime_hooks import (
    spawn_subagent_fn as _spawn_subagent_fn,
)
from sake.capability.runtime_hooks import (
    try_current_client as _try_current_client,
)
from sake.capability.tools import create_core_registry
from sake.capability.tools.jobs import create_job_tools

__all__ = [
    "PromptBundle",
    "_build_registry_fn",
    "_capability_gate_runner",
    "_capability_registry",
    "_capability_system_prompt",
    "_compact_policy_from_prefs",
    "_merged_commands",
    "_rebuild_judge_fn",
    "_rebuild_prompt_fn",
    "_resolve_record",
    "_rewire_session_fn",
    "_set_skill_enabled_fn",
    "_spawn_subagent_fn",
    "_try_current_client",
]


@dataclass(frozen=True)
class PromptBundle:
    """The consumer's PromptPack: prompt *content* describing who the agent is."""

    identity: str | None = None

    @classmethod
    def load(cls, profile_dir: Path) -> PromptBundle:
        fragments = load_prompt_pack_fragments(profile_dir)
        return cls(identity=fragments[0] if fragments else None)

    def fragments(self) -> list[str]:
        """Ordered prompt-pack fragments for ``build_system_prompt``."""
        return [self.identity] if self.identity else []


def _capability_system_prompt(
    workspace: Path,
    *,
    compose_mode: bool = False,
    skills: list[Skill] | None = None,
    prompt_dir: Path | None = None,
    execution_cwd: Path | None = None,
) -> str:
    """The coding capability's system prompt — prompt *content* only."""
    pack = PromptBundle.load(prompt_dir if prompt_dir is not None else workspace)
    system_prompt = build_system_prompt(
        workspace, prompt_pack=pack.fragments(), execution_cwd=execution_cwd
    )
    if compose_mode and skills is not None:
        from sake.capability.compose_prompt import build_compose_block

        block = build_compose_block(skills)
        if block:
            system_prompt = f"{system_prompt}\n\n{block}"
    return system_prompt


def _merged_commands(
    sake_dir: Path, manager: ExtensionManager | None
) -> dict[str, object]:
    """Merge code-module commands with prompt-template commands."""
    commands: dict[str, object] = dict(manager.commands) if manager is not None else {}
    commands.update(load_commands(sake_dir / "commands"))
    return commands


def _capability_registry(
    workspace: Path,
    skills: list[Skill],
    extension_tools: list[ToolDefinition] | None = None,
    *,
    operations: Operations | None = None,
) -> ToolRegistry:
    """Core coding tools + skill tool + extension tools."""
    registry = create_core_registry(workspace, operations=operations)
    registry.register(make_skill_tool(skills))
    for tool in extension_tools or []:
        registry.register(tool)
    return registry


def _build_registry_fn(
    workspace: Path,
    *,
    tool_allowlist: frozenset[str] | None = None,
    interactive: bool = False,
    can_approve_plan: bool | None = None,
):
    """Injected ``build_registry``: rebuilds tools for reload_extensions."""
    allow_plan_exit = interactive if can_approve_plan is None else can_approve_plan

    def _allows(name: str) -> bool:
        return tool_allowlist is None or name in tool_allowlist

    def build(app: AgentSession) -> ToolRegistry:
        from sake.agent.harness.side_query import ask_image_question
        from sake.capability.tools.local import LocalOperations

        operations = (
            app.extension_manager.operations
            if app.extension_manager is not None
            else None
        )
        binding = binding_for(app)
        internal = app.record.meta.internal
        root = (
            binding.exec_root
            if internal and binding is not None and binding.exec_root is not None
            else workspace
        )
        if operations is None:
            operations = LocalOperations(root)
        if isinstance(operations, LocalOperations):
            from sake.agent.runtime.nested import current_active_model

            operations.bind_vision_delegate(
                image_question_fn=lambda img, q: ask_image_question(app, img, q),
                active_model_fn=lambda: current_active_model() or app.model,
            )
        if internal and binding is not None and binding.exec_root is not None:
            registry = create_core_registry(binding.exec_root, operations=operations)
            registry = registry.allowed(binding.core_tools)
        else:
            registry = create_core_registry(workspace, operations=operations)
            if app.job_manager is not None:
                for tool in create_job_tools(
                    app.job_manager, owner_id=app.record.meta.id
                ):
                    registry.register(tool)
            if tool_allowlist is not None:
                registry = registry.allowed(tool_allowlist)
            if internal:
                registry = registry.allowed({"read"})
        if _allows("skill") and not internal:
            registry.register(make_skill_tool(app.skills))
        if app.extension_manager is not None:
            for tool in app.extension_manager.tools:
                if tool.name == "exit_plan_mode":
                    continue
                if _allows(tool.name) and not internal:
                    registry.register(tool)
        agent_registry = AgentRegistry.load(
            config.config_dir() / "agents",
            workspace / ".sake" / "agents",
        )
        if _allows("subagent") and not internal:
            registry.register(make_subagent_tool(app.spawn_subagent, agent_registry))
        if _allows("task") and not internal:
            registry.register(make_task_tool(app))
        if binding is not None:
            for tool in binding.tools:
                if tool.name == "exit_plan_mode" and not allow_plan_exit:
                    continue
                if _allows(tool.name):
                    registry.register(tool)
        for tool in app.session.tools.definitions():
            keep_plan = (
                tool.name == "exit_plan_mode"
                and allow_plan_exit
                and _allows(tool.name)
                and not internal
            )
            if (
                tool.name in MEMORY_TOOL_NAMES or keep_plan
            ) and tool.name not in registry.names():
                registry.register(tool)
        sync_mcp_tools(app, registry)
        if not allow_plan_exit:
            registry.remove("exit_plan_mode")
        return registry

    return build


def _rebuild_prompt_fn(
    workspace: Path,
    *,
    prompt_dir: Path | None = None,
    profile_disabled_skills: frozenset[str] | None = None,
):
    """Injected ``rebuild_prompt``: re-scans skills + rebuilds system prompt."""

    def rebuild(app: AgentSession, skills: list[Skill]) -> str:
        if app.extension_manager is not None:
            app.commands = _merged_commands(workspace / ".sake", app.extension_manager)
        prefs = config.effective_prefs(workspace)
        _profile_disabled = (
            set(profile_disabled_skills) if profile_disabled_skills else set()
        )
        rediscovered = discover_skills(
            config.skill_roots(workspace, prefs),
            set(prefs.disabled_skills) | _profile_disabled,
            include_compose=True,
        )
        app.skills = rediscovered
        binding = binding_for(app)
        execution_cwd = (
            binding.exec_root
            if binding is not None and binding.exec_root is not None
            else app.workspace
        )
        prompt = _capability_system_prompt(
            workspace,
            compose_mode=getattr(
                getattr(app, "run_state", None), "compose_active", False
            ),
            skills=rediscovered,
            prompt_dir=prompt_dir,
            execution_cwd=execution_cwd,
        )
        if binding is not None:
            prompt = f"{prompt}\n\n{binding.prompt_section}"
        if modes_section := modes_prompt_sections(app):
            prompt = f"{prompt}\n\n{modes_section}"
        if mcp_section := mcp_prompt_block(app):
            prompt = f"{prompt}\n\n{mcp_section}"
        return prompt

    return rebuild


def _rewire_session_fn(
    ask_user,
    allowlist: set[str],
    extension_manager: ExtensionManager | None = None,
):
    """Build the app-side session bus wiring callback."""

    def rewire(app: AgentSession) -> None:
        app.session.bus.subscribe(
            approval_event_handler(ask_user, allowlist),
            event_type=ApprovalRequest,
        )
        manager = (
            app.extension_manager
            if app.extension_manager is not None
            else extension_manager
        )
        if manager is None:
            attach_runtime_telemetry(app)
            return
        for event_type, handler in manager.event_handlers:
            app.session.bus.subscribe(handler, event_type=event_type)
        attach_runtime_telemetry(app)

    return rewire


def _set_skill_enabled_fn(workspace: Path):
    """Injected ``set_skill_enabled_fn``: persists the skill toggle and reloads."""

    def toggle(app: AgentSession, name: str, enabled: bool) -> str:
        prefs = config.load_project_prefs(workspace)
        disabled = set(prefs.disabled_skills)
        if enabled:
            disabled.discard(name)
        else:
            disabled.add(name)
        prefs.disabled_skills = sorted(disabled)
        config.save_project_prefs(workspace, prefs)
        app.reload_extensions()
        return f"Skill {name} {'enabled' if enabled else 'disabled'}."

    return toggle


def _capability_gate_runner(manager: ExtensionManager | None) -> GateRunner:
    """Bind explicit goal checks to the current execution backend, including reloads."""

    async def run(cmd: str, cwd: Path, timeout: int) -> tuple[bool, str]:
        base = manager.operations if manager is not None else None
        return await capability_gate_runner(base, cwd)(cmd, cwd, timeout)

    return run

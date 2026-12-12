"""App-side composition root for the interactive sake app."""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial
from pathlib import Path

from sake import config
from sake.agent.agents import AgentRegistry
from sake.agent.harness import AgentSession, AskUser, Goal, auto_deny
from sake.agent.runtime import ToolPolicyCallback
from sake.agent.runtime.stream import StreamSink
from sake.agent.runtime.tool_events import ToolEventSink
from sake.app.build_seam import (
    PromptBundle,
    _build_registry_fn,
    _capability_gate_runner,
    _merged_commands,
    _rebuild_prompt_fn,
    _resolve_record,
    _rewire_session_fn,
    _set_skill_enabled_fn,
)
from sake.app.build_seam import (
    _capability_system_prompt as _capability_system_prompt,
)
from sake.app.build_seam import (
    _rebuild_judge_fn as _rebuild_judge_fn,
)
from sake.app.extensions import (
    BUILTIN_EXTENSIONS,
    ExtensionManager,
    SetupFn,
    discover_skills,
    make_skill_tool,
    make_subagent_tool,
    make_task_tool,
)
from sake.app.mcp_wiring import McpConfigSources, attach_mcp, project_mcp_paths
from sake.app.policy import approval_policy
from sake.app.swarm_builder import remember_allowlist
from sake.capability.runtime_factory import CodingRuntimeSpec, build_coding_runtime
from sake.profile import AgentProfile
from sake.provider.client import ProviderClient
from sake.session import FileTapeStore

__all__ = ["AgentSession", "Goal", "PromptBundle", "build_app_runtime"]


def build_app_runtime(
    workspace: Path | str,
    *,
    store: FileTapeStore | None = None,
    session_id: str | None = None,
    continue_latest: bool = False,
    stream_sinks: list[StreamSink] | None = None,
    tool_event_sinks: list[ToolEventSink] | None = None,
    ask_user: AskUser = auto_deny,
    provider: ProviderClient | None = None,
    policy: ToolPolicyCallback | None = None,
    trusted: bool | None = None,
    profile: AgentProfile | None = None,
    project_root: Path | None = None,
    builtins: Sequence[tuple[str, SetupFn]] | None = None,
) -> AgentSession:
    """Build the provider, persistent tape, runtime session, and app state."""
    workspace_path = Path(workspace)
    config_root = Path(project_root) if project_root is not None else workspace_path
    member_build = project_root is not None
    effective_trusted = (
        trusted if trusted is not None else config.trust_decision(config_root)
    )
    session_store = store or FileTapeStore(config.project_dir(config_root) / "sessions")
    prefs = config.effective_prefs(config_root)
    effective_model = (profile.model if profile else None) or prefs.model
    record = _resolve_record(
        session_store,
        workspace_path,
        session_id=session_id,
        continue_latest=continue_latest,
        profile=prefs.profile,
        model=effective_model,
    )
    allowlist: set[str] = set()
    runtime_policy = policy or approval_policy(allowlist, trusted=effective_trusted)
    sake_dir = config_root / ".sake"
    runtime_holder: dict[str, AgentSession] = {}
    extension_manager: ExtensionManager | None = None
    effective_builtins = BUILTIN_EXTENSIONS if builtins is None else builtins
    if not member_build:
        extensions_dir = sake_dir / "extensions"
        extension_manager = ExtensionManager(
            extensions_dir,
            workspace=workspace_path,
            runtime_getter=lambda: runtime_holder.get("runtime"),
            session_id_getter=lambda: (
                runtime_holder["runtime"].record.meta.id
                if "runtime" in runtime_holder
                else record.meta.id
            ),
            trusted=bool(effective_trusted),
            builtins=effective_builtins,
        )
        extension_manager.reload()
    commands = _merged_commands(sake_dir, extension_manager)
    disabled_skills = set(prefs.disabled_skills) | (
        set(profile.disabled_skills) if profile and profile.disabled_skills else set()
    )
    skills = discover_skills(
        config.skill_roots(config_root, prefs),
        disabled_skills,
        include_compose=True,
    )
    tool_allowlist: frozenset[str] | None = profile.tools if profile else None
    manager_tools = extension_manager.tools if extension_manager else None
    manager_ops = extension_manager.operations if extension_manager else None
    rewire_fn = _rewire_session_fn(ask_user, allowlist, extension_manager)
    app = build_coding_runtime(
        CodingRuntimeSpec(
            workspace=workspace_path,
            config_root=config_root,
            profile=profile,
            provider=provider,
            store=session_store,
            record=record,
            operations=manager_ops,
            policy=runtime_policy,
            extra_tools=[make_skill_tool(skills), *(manager_tools or ())],
            stream_sinks=stream_sinks,
            tool_event_sinks=tool_event_sinks,
            ask_user=ask_user,
            trusted=effective_trusted,
            trust_decision_fn=partial(config.trust_decision, config_root),
            enable_memory=not member_build,
            enable_jobs=not member_build,
            rewire_session_fn=rewire_fn,
        )
    )
    runtime_holder["runtime"] = app
    prompt_dir = profile.dir if profile and profile.dir is not None else None
    app.commands = commands
    app.skills = skills
    app.extension_manager = extension_manager
    app.build_registry = _build_registry_fn(config_root, tool_allowlist=tool_allowlist)
    app.rebuild_prompt = _rebuild_prompt_fn(
        config_root,
        prompt_dir=prompt_dir,
        profile_disabled_skills=(profile.disabled_skills if profile else None),
    )
    app.set_skill_enabled_fn = _set_skill_enabled_fn(config_root)
    app.gate_runner = _capability_gate_runner(extension_manager)
    remember_allowlist(app, tool_allowlist)
    agent_registry = AgentRegistry.load(
        config.config_dir() / "agents",
        config_root / ".sake" / "agents",
    )

    def _allows(name: str) -> bool:
        if record.meta.internal:
            return False
        return tool_allowlist is None or name in tool_allowlist

    if _allows("subagent"):
        app.session.tools.register(
            make_subagent_tool(app.spawn_subagent, agent_registry)
        )
    if _allows("task"):
        app.session.tools.register(make_task_tool(app))
    if not member_build and not record.meta.internal:
        attach_mcp(
            app,
            McpConfigSources(
                config.config_dir() / "mcp.json",
                project_mcp_paths(config_root),
                effective_trusted,
            ),
            fs_root=config.project_dir(config_root) / "mcp",
        )
    return app

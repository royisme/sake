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
from sake.app.permission_mode import PermissionMode, attach_permission_mode
from sake.app.policy import approval_policy, enforce_mandatory_policy
from sake.app.swarm_builder import remember_allowlist
from sake.capability.runtime_factory import CodingRuntimeSpec, build_coding_runtime
from sake.profile import AgentProfile
from sake.provider.client import ProviderClient
from sake.session import FileTapeStore

__all__ = [
    "AgentSession",
    "Goal",
    "PromptBundle",
    "build_app_runtime",
]


def _can_approve_plan(interactive: bool, ask_user: AskUser | None) -> bool:
    if interactive:
        return True
    if ask_user is None or ask_user is auto_deny:
        return False
    return not bool(getattr(ask_user, "_is_auto_deny", False))


def build_app_runtime(
    workspace: Path | str,
    *,
    store: FileTapeStore | None = None,
    session_id: str | None = None,
    continue_latest: bool = False,
    stream_sinks: list[StreamSink] | None = None,
    tool_event_sinks: list[ToolEventSink] | None = None,
    ask_user: AskUser | None = auto_deny,
    provider: ProviderClient | None = None,
    policy: ToolPolicyCallback | None = None,
    trusted: bool | None = None,
    profile: AgentProfile | None = None,
    project_root: Path | None = None,
    builtins: Sequence[tuple[str, SetupFn]] | None = None,
    interactive: bool = False,
    add_dirs: Sequence[Path | str] = (),
    model: str | None = None,
    load_workspace_extensions: bool = True,
    load_mcp: bool = True,
) -> AgentSession:
    """Build the provider, persistent tape, runtime session, and app state.

    ``load_workspace_extensions=False`` skips ``<workspace>/.sake/extensions``
    code (built-in extensions still load); ``load_mcp=False`` attaches no MCP
    servers. Headless callers that must not execute task-supplied code pass
    both as ``False``.
    """
    model = (model or "").strip() or None
    workspace_path = Path(workspace)
    config_root = Path(project_root) if project_root is not None else workspace_path
    member_build = project_root is not None
    effective_trusted = (
        trusted if trusted is not None else config.trust_decision(config_root)
    )
    can_approve_plan = _can_approve_plan(interactive, ask_user)
    resolved_ask_user = auto_deny if ask_user is None else ask_user
    can_add_read_dir = interactive and effective_trusted is True and not member_build
    extra_add_dirs = tuple(add_dirs) if can_add_read_dir else ()
    session_store = store or FileTapeStore(config.project_dir(config_root) / "sessions")
    prefs = config.effective_prefs(config_root)
    effective_model = model or (profile.model if profile else None) or prefs.model
    record = _resolve_record(
        session_store,
        workspace_path,
        session_id=session_id,
        continue_latest=continue_latest,
        profile=prefs.profile,
        model=effective_model,
    )
    allowlist: set[str] = set()
    runtime_holder: dict[str, AgentSession] = {}

    def _run_code_sandboxed() -> bool:
        rt = runtime_holder.get("runtime")
        if rt is None:
            return False
        cm = getattr(rt, "codemode", None)
        if cm is None or cm.mode == "off" or not cm.sandboxed:
            return False
        owns = getattr(cm, "owns_run_code_tool", None)
        return bool(owns(rt.session)) if callable(owns) else True

    live_trust_fn = (
        None if trusted is not None else partial(config.trust_decision, config_root)
    )

    def mode_fn() -> PermissionMode:
        return getattr(
            runtime_holder.get("runtime"), "permission_mode", PermissionMode.AUTO
        )

    runtime_policy = (
        enforce_mandatory_policy(
            policy,
            trusted=effective_trusted,
            trust_fn=live_trust_fn,
            is_run_code_sandboxed=_run_code_sandboxed,
            mode_fn=mode_fn,
            allowlist=allowlist,
        )
        if policy is not None
        else approval_policy(
            allowlist,
            trusted=effective_trusted,
            trust_fn=live_trust_fn,
            is_run_code_sandboxed=_run_code_sandboxed,
            mode_fn=mode_fn,
        )
    )
    sake_dir = config_root / ".sake"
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
            load_workspace_extensions=load_workspace_extensions,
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
    manager_tools = extension_manager.tools if extension_manager else ()
    manager_ops = extension_manager.operations if extension_manager else None
    rewire_fn = _rewire_session_fn(resolved_ask_user, allowlist, extension_manager)
    filtered_manager_tools = [
        tool for tool in manager_tools if tool.name != "exit_plan_mode"
    ]
    app = build_coding_runtime(
        CodingRuntimeSpec(
            workspace=workspace_path,
            config_root=config_root,
            profile=profile,
            provider=provider,
            model=model,
            store=session_store,
            record=record,
            operations=manager_ops,
            policy=runtime_policy,
            approval_enforced=True,
            extra_tools=[make_skill_tool(skills), *filtered_manager_tools],
            stream_sinks=stream_sinks,
            tool_event_sinks=tool_event_sinks,
            ask_user=resolved_ask_user,
            trusted=effective_trusted,
            trust_decision_fn=partial(config.trust_decision, config_root),
            enable_memory=not member_build,
            enable_jobs=not member_build,
            enable_plan_mode=not member_build,
            rewire_session_fn=rewire_fn,
            interactive=interactive,
            add_dirs=extra_add_dirs,
            can_add_read_dir=can_add_read_dir,
            confine_reads=member_build or effective_trusted is not True,
        )
    )
    runtime_holder["runtime"] = app
    if not can_approve_plan:
        app.session.tools.remove("exit_plan_mode")
    attach_permission_mode(
        app,
        trusted=effective_trusted,
        trust_fn=live_trust_fn,
        on_reset=allowlist.clear,
    )
    prompt_dir = profile.dir if profile and profile.dir is not None else None
    app.commands = commands
    app.skills = skills
    app.extension_manager = extension_manager
    app.build_registry = _build_registry_fn(
        config_root,
        tool_allowlist=tool_allowlist,
        interactive=interactive,
        can_approve_plan=can_approve_plan,
    )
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
    if load_mcp and not member_build and not record.meta.internal:
        attach_mcp(
            app,
            McpConfigSources(
                config.config_dir() / "mcp.json",
                project_mcp_paths(config_root),
                effective_trusted,
            ),
            fs_root=config.project_dir(config_root) / "mcp",
            allowed_tools=tool_allowlist,
        )
    return app

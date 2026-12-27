"""UI-free coding runtime assembly shared by app composition and eval runners."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from sake import auth, config
from sake.agent.harness import AgentSession, AskUser, auto_deny
from sake.agent.harness.goals import goal_from_tape
from sake.agent.harness.memory_flow import auto_memory_eligible
from sake.agent.harness.session import SessionRewire
from sake.agent.harness.tasks import TaskLedger
from sake.agent.loop import LoopConfig
from sake.agent.memory import (
    CompositeMemoryContextProvider,
    FileMemoryContextProvider,
    FileMemoryStore,
    SelectorMemoryProvider,
    make_memory_tools,
)
from sake.agent.memory.selector import (
    SELECTOR_MAX_TOKENS,
    SELECTOR_TIMEOUT_S,
    SelectorAsk,
)
from sake.agent.runtime import (
    CompactPolicy,
    RuntimeConfig,
    RuntimeSession,
    ToolPolicyCallback,
)
from sake.agent.runtime.compaction import ExtractCompactor
from sake.agent.runtime.roots import AccessRoots
from sake.agent.runtime.stream import StreamSink
from sake.agent.runtime.tool_events import ToolEventSink
from sake.agent.tools import ToolDefinition, ToolRegistry
from sake.agent.tools.operations import Operations
from sake.capability.jobs import LocalJobManager
from sake.capability.modes import attach_modes
from sake.capability.plan_mode import PlanModeController, make_exit_plan_mode_tool
from sake.capability.prompts import build_system_prompt
from sake.capability.runtime_hooks import (
    attach_context_projection,
    attach_runtime_telemetry,
    capability_gate_runner,
    default_rewire_fn,
    plan_mode_reviewer_fn,
    rebuild_judge_fn,
    spawn_subagent_fn,
    try_current_client,
)
from sake.capability.sandbox import SandboxMode, SandboxPolicy
from sake.capability.tools import LocalOperations, create_core_registry
from sake.capability.tools.jobs import create_job_tools
from sake.capability.tools.todo import TodoBoard, make_todo_tool
from sake.profile import AgentProfile
from sake.provider.client import ProviderClient
from sake.session import FileTapeStore, SessionRecord

__all__ = [
    "CodingRuntimeSpec",
    "build_coding_runtime",
    "compact_policy_from_prefs",
    "load_prompt_pack_fragments",
    "resolve_session_record",
]


@dataclass(frozen=True)
class CodingRuntimeSpec:
    """Configuration for assembling a UI-free coding ``AgentSession``."""

    workspace: Path | str
    config_root: Path | None = None
    profile: AgentProfile | None = None
    provider: ProviderClient | None = None
    store: FileTapeStore | None = None
    record: SessionRecord | None = None
    session_id: str | None = None
    continue_latest: bool = False
    operations: Operations | None = None
    policy: ToolPolicyCallback | None = None
    # Set only by a composition whose policy asks the user about every unsandboxed
    # run_code call; a plain policy may allow it without asking.
    approval_enforced: bool = False
    # False for a read-only phase: oversized output is previewed, never saved.
    persist_artifacts: bool = True
    extra_tools: Sequence[ToolDefinition] = ()
    prompt_pack_fragments: Sequence[str] = ()
    extra_system_blocks: Sequence[str] = ()
    stream_sinks: list[StreamSink] | None = None
    tool_event_sinks: list[ToolEventSink] | None = None
    ask_user: AskUser = auto_deny
    trusted: bool | None = None
    trust_decision_fn: Callable[[], bool | None] | None = None
    enable_memory: bool = False
    max_steps: int | None = None
    interactive: bool = False
    model: str | None = None
    role_models: Mapping[str, str] | None = None
    rewire_session_fn: SessionRewire | None = None
    sandbox_mode: SandboxMode | None = None
    enable_todo_tool: bool = False
    enable_plan_mode: bool = False
    enable_context_projection: bool = False
    enable_fs_observation_guard: bool = False
    enable_jobs: bool = False
    add_dirs: Sequence[Path | str] = ()
    can_add_read_dir: bool = False
    confine_reads: bool = False


def load_prompt_pack_fragments(prompt_dir: Path) -> list[str]:
    """Load prompt-pack fragments (``soul.md``) from ``prompt_dir``."""
    soul = Path(prompt_dir) / "soul.md"
    text = soul.read_text(encoding="utf-8").strip() if soul.exists() else ""
    return [text] if text else []


def compact_policy_from_prefs(prefs: config.Prefs) -> CompactPolicy:
    """Build the compaction policy from preferences, keeping unset defaults."""
    defaults = CompactPolicy()
    return CompactPolicy(
        compactor=prefs.compactor or defaults.compactor,
        mode=prefs.compact_mode or defaults.mode,
        compact_at_context_fraction=(
            prefs.compact_at_context_fraction
            if prefs.compact_at_context_fraction is not None
            else defaults.compact_at_context_fraction
        ),
        prune_tool_output=(
            prefs.prune_tool_output
            if prefs.prune_tool_output is not None
            else defaults.prune_tool_output
        ),
    )


def resolve_session_record(
    store: FileTapeStore,
    workspace: Path,
    *,
    session_id: str | None = None,
    continue_latest: bool = False,
    profile: str | None = None,
    model: str | None = None,
) -> SessionRecord:
    """Load an existing session record or create a fresh one."""
    if session_id:
        return store.load(session_id)
    if continue_latest and (meta := store.newest()) is not None:
        return store.load(meta.id)
    return store.create(cwd=workspace, profile=profile, model=model)


def _resolve_model_settings(
    prefs: config.Prefs, spec: CodingRuntimeSpec
) -> tuple[str | None, dict[str, str]]:
    effective_model = (
        spec.model
        if spec.model is not None
        else ((spec.profile.model if spec.profile else None) or prefs.model)
    )
    if spec.role_models is not None:
        role_models = dict(spec.role_models)
    elif spec.profile is not None and spec.profile.role_models is not None:
        role_models = dict(spec.profile.role_models)
    else:
        role_models = dict(prefs.role_models)
    return effective_model, role_models


def _build_system_prompt(
    config_root: Path, spec: CodingRuntimeSpec, execution_cwd: Path
) -> str:
    if spec.prompt_pack_fragments:
        fragments = [f.strip() for f in spec.prompt_pack_fragments if f.strip()]
    else:
        prompt_dir = (
            spec.profile.dir
            if spec.profile is not None and spec.profile.dir is not None
            else config_root
        )
        fragments = load_prompt_pack_fragments(prompt_dir)
    prompt = build_system_prompt(
        config_root, prompt_pack=fragments, execution_cwd=execution_cwd
    )
    extra = [block.strip() for block in spec.extra_system_blocks if block.strip()]
    if extra:
        prompt = "\n\n".join([prompt.rstrip(), *extra]) + "\n"
    return prompt


def _resolve_operations(
    workspace: Path,
    spec: CodingRuntimeSpec,
    *,
    job_manager: LocalJobManager | None = None,
    owner_id: str = "default",
) -> Operations:
    if spec.operations is not None:
        return spec.operations
    policy: SandboxPolicy | None = None
    if spec.sandbox_mode is not None:
        root = workspace if workspace.is_absolute() else workspace.resolve()
        policy = SandboxPolicy(
            mode=spec.sandbox_mode, workspace_root=root, fail_closed=True
        )
    return LocalOperations(
        workspace,
        sandbox_policy=policy,
        job_manager=job_manager,
        job_owner_id=owner_id,
    )


def _build_optional_tools(
    record: SessionRecord, spec: CodingRuntimeSpec
) -> tuple[list[ToolDefinition], TodoBoard | None, PlanModeController | None]:
    tools: list[ToolDefinition] = []
    todo_board = TodoBoard(tape=record.tape) if spec.enable_todo_tool else None
    if todo_board is not None:
        tools.append(make_todo_tool(todo_board, tape=record.tape))
    plan_mode = PlanModeController(tape=record.tape) if spec.enable_plan_mode else None
    if plan_mode is not None:
        reviewer = plan_mode_reviewer_fn(spec.ask_user)
        tools.append(make_exit_plan_mode_tool(plan_mode, reviewer=reviewer))
    return tools, todo_board, plan_mode


def _build_tool_registry(
    workspace: Path,
    spec: CodingRuntimeSpec,
    *,
    operations: Operations | None,
    builtin_tools: Sequence[ToolDefinition] = (),
    internal: bool,
) -> ToolRegistry:
    registry = create_core_registry(workspace, operations=operations)
    for tool in (*builtin_tools, *spec.extra_tools):
        registry.register(tool)
    if spec.profile is not None and spec.profile.tools is not None:
        registry = registry.allowed(spec.profile.tools)
    if internal:
        registry = registry.allowed({"read"})
    return registry


def _build_memory(
    config_root: Path,
) -> tuple[
    FileMemoryStore,
    FileMemoryStore,
    CompositeMemoryContextProvider,
    list[ToolDefinition],
]:
    """Assemble project + global stores, the composite provider, and memory tools."""
    memory_root = config.project_dir(config_root) / "memory"
    global_root = config.global_memory_dir()
    project_store = FileMemoryStore(memory_root)
    global_store = FileMemoryStore(global_root)
    provider = CompositeMemoryContextProvider(
        FileMemoryContextProvider(memory_root), FileMemoryContextProvider(global_root)
    )
    tools = make_memory_tools(
        project_store, global_store=global_store, provider=provider
    )
    return project_store, global_store, provider, tools


def _memory_selector_ask(session: AgentSession) -> SelectorAsk:
    async def ask(prompt: str) -> str | None:
        if not auto_memory_eligible(session):
            return None
        return await session.side_query(
            prompt,
            slot="fast",
            max_tokens=SELECTOR_MAX_TOKENS,
            timeout_s=SELECTOR_TIMEOUT_S,
            allow_default_fallback=False,
            caller="memory_selector",
        )

    return ask


def build_coding_runtime(spec: CodingRuntimeSpec) -> AgentSession:
    """Assemble a UI-free coding ``AgentSession`` from ``spec``."""
    workspace_path = Path(spec.workspace)
    config_root = (
        Path(spec.config_root) if spec.config_root is not None else workspace_path
    )
    session_store = spec.store or FileTapeStore(
        config.project_dir(config_root) / "sessions"
    )
    prefs = config.effective_prefs(config_root)
    effective_model, effective_role_models = _resolve_model_settings(prefs, spec)
    record = spec.record or resolve_session_record(
        session_store,
        workspace_path,
        session_id=spec.session_id,
        continue_latest=spec.continue_latest,
        profile=prefs.profile,
        model=effective_model,
    )
    rewire_fn = spec.rewire_session_fn or default_rewire_fn(spec.ask_user)
    trust_fn = spec.trust_decision_fn
    if trust_fn is None and spec.trusted is None:
        trust_fn = partial(config.trust_decision, config_root)
    effective_trusted = (
        spec.trusted
        if spec.trusted is not None
        else (trust_fn() if trust_fn is not None else None)
    )
    roots = AccessRoots(primary=workspace_path)
    if spec.interactive and effective_trusted is True:
        for raw_path in spec.add_dirs:
            roots = roots.with_grant(raw_path)
    runtime_config = RuntimeConfig(
        workspace=workspace_path,
        system_prompt=_build_system_prompt(config_root, spec, workspace_path),
        compact_policy=compact_policy_from_prefs(prefs),
        enable_fs_observation_guard=spec.enable_fs_observation_guard,
        roots=roots,
        can_add_read_dir=spec.can_add_read_dir,
        confine_reads=spec.confine_reads or effective_trusted is not True,
    )
    if prefs.idle_compact_at_tokens is not None:
        runtime_config = runtime_config.model_copy(
            update={"idle_compact_at_tokens": prefs.idle_compact_at_tokens}
        )
    job_manager: LocalJobManager | None = (
        LocalJobManager(workspace_path)
        if spec.enable_jobs and not record.meta.internal
        else None
    )
    operations = _resolve_operations(
        workspace_path,
        spec,
        job_manager=job_manager,
        owner_id=record.meta.id,
    )
    optional_tools, todo_board, plan_mode = _build_optional_tools(record, spec)
    if job_manager is not None:
        optional_tools.extend(create_job_tools(job_manager, owner_id=record.meta.id))
    memory_store: FileMemoryStore | None = None
    global_store: FileMemoryStore | None = None
    memory_provider: CompositeMemoryContextProvider | None = None
    if spec.enable_memory:
        memory_store, global_store, memory_provider, memory_tools = _build_memory(
            config_root
        )
        optional_tools.extend(memory_tools)
    registry = _build_tool_registry(
        workspace_path,
        spec,
        operations=operations,
        builtin_tools=optional_tools,
        internal=record.meta.internal,
    )
    session = RuntimeSession(
        runtime_config,
        registry,
        policy=spec.policy,
        stream_sinks=spec.stream_sinks,
        tool_event_sinks=spec.tool_event_sinks,
        tape=record.tape,
    )
    resolved_provider = (
        spec.provider if spec.provider is not None else try_current_client()
    )
    stale_profile = resolved_provider is None and prefs.profile is not None
    explicit_model = spec.model is not None or (
        spec.profile is not None and spec.profile.model is not None
    )
    active_profile = None if stale_profile else prefs.profile
    active_model = None if stale_profile and not explicit_model else effective_model
    default_max_steps = None if spec.interactive else config.DEFAULT_SESSION_MAX_STEPS
    max_steps = (
        spec.max_steps
        if spec.max_steps is not None
        else config.effective_max_steps(config_root, prefs, default=default_max_steps)
    )
    app = AgentSession(
        workspace=workspace_path,
        store=session_store,
        record=record,
        session=session,
        provider=resolved_provider,
        profile=active_profile,
        model=active_model,
        role_models=effective_role_models,
        loop_config=LoopConfig(max_steps=max_steps),
        compactor=(
            ExtractCompactor()
            if runtime_config.compact_policy.compactor == "extract"
            else None
        ),
        memory_store=memory_store,
        global_memory_store=global_store,
        memory_provider=memory_provider,
        trusted=(effective_trusted is True),
        _trust_decision_fn=trust_fn,
        spawn_subagent_fn=spawn_subagent_fn(),
        client_for_profile_fn=auth.client_for_profile,
        rewire_session_fn=rewire_fn,
        gate_runner=capability_gate_runner(operations, workspace_path),
        _rebuild_judge=rebuild_judge_fn(),
    )
    if isinstance(operations, LocalOperations):
        from sake.agent.harness.side_query import ask_image_question
        from sake.agent.runtime.nested import current_active_model

        operations.bind_vision_delegate(
            image_question_fn=lambda img, q: ask_image_question(app, img, q),
            active_model_fn=lambda: current_active_model() or app.model,
        )
    if spec.model and record.meta.model != spec.model:
        served_by = active_profile or record.meta.profile
        record.tape.update_meta(profile=served_by, model=spec.model)
        record.tape.append_model_change(profile=served_by or "", model=spec.model)
    if app.memory_provider is not None and prefs.memory_selector is True:
        app.memory_provider = SelectorMemoryProvider(
            app.memory_provider,
            ask=_memory_selector_ask(app),
            is_eligible=lambda: auto_memory_eligible(app),
        )
        app.bind_memory_resolver()
    app.tasks = TaskLedger.from_tape(session.tape.entries)
    mode_allowlist = spec.profile.tools if spec.profile is not None else None
    attach_modes(
        app,
        prefs=prefs,
        operations=operations,
        tool_allowlist=mode_allowlist,
        effective_trusted=effective_trusted,
        trust_fn=trust_fn,
        interactive=spec.interactive,
        approval_enforced=spec.approval_enforced,
        persist_artifacts=spec.persist_artifacts,
    )
    app.refresh_task_ledger()
    app.goal = goal_from_tape(session.tape.entries)
    app.refresh_goal_context()
    app.job_manager = job_manager
    if isinstance(operations, LocalOperations) and job_manager is not None:
        app.background_active_step = operations.background_active_bash
    for name, obj in (("todo_board", todo_board), ("plan_mode", plan_mode)):
        if obj is not None:
            setattr(app, name, obj)
            setattr(app.session, name, obj)
    if spec.enable_context_projection:
        active_profile = spec.profile.name if spec.profile else prefs.profile
        attach_context_projection(
            app, sandbox_mode=spec.sandbox_mode, active_profile=active_profile
        )
    rewire_fn(app)
    attach_runtime_telemetry(app)
    return app

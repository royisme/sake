"""Generic composed session + turn orchestration (the harness composition root).

``AgentSession`` is what every front-end (TUI, server channel) drives. It owns
turn execution, context-budget compaction, goal lifecycle, sub-agent spawning,
and extension reload — all as *generic mechanism*. The domain-specific content
(the tool registry, the system prompt, the completion-gate prompt, the shell
runner used by goal gates, the sub-agent factory) is **injected** through
callables so this module imports only ``sake.agent.*`` / ``sake.provider.*`` /
``sake.session`` — never ``sake.capability`` or ``sake.app``.

See ``docs/design/harness-layer.md``. Behavior is identical to the former
``app/build.py::AgentSession``; this is the extraction of its generic half.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import Any, ClassVar, Literal

import sake.agent.harness.compact_triggers as _compact_triggers
import sake.agent.harness.compaction_flow as _compaction_flow
import sake.agent.harness.context_budget as _context_budget
import sake.agent.harness.diagnostics as _diagnostics
import sake.agent.harness.goals as _goals
import sake.agent.harness.memory_flow as _memory_flow
import sake.agent.harness.overflow_recovery as _overflow_recovery
import sake.agent.harness.provider_options as _provider_options
import sake.agent.harness.provider_switch as _provider_switch
import sake.agent.harness.queues as _queues
import sake.agent.harness.reload as _reload
import sake.agent.harness.run_flow as _run_flow
import sake.agent.harness.side_query as _side_query
import sake.agent.harness.subagents as _subagents
import sake.agent.harness.tool_output_prune as _tool_output_prune
from sake.agent.agents import ContextProjection
from sake.agent.harness.run_state import RunState
from sake.agent.harness.tasks import TaskLedger
from sake.agent.judge import JudgeService
from sake.agent.loop import LoopConfig, LoopResult, TurnSnapshot
from sake.agent.loop.types import UserQueueItem
from sake.agent.memory import FileMemoryStore
from sake.agent.runtime import RuntimeSession
from sake.agent.runtime.compaction import Compactor
from sake.agent.tools import ToolRegistry
from sake.provider.client import ProviderClient
from sake.provider.types import ImageAttachment, ReasoningLevel
from sake.session import FileTapeStore, SessionRecord

RegistryFactory = Callable[["AgentSession"], ToolRegistry]
PromptFactory = Callable[["AgentSession", list[Any]], str]
SubagentFactory = Callable[
    ["AgentSession", str, "str | None", "list[str] | None", str, ContextProjection],
    Awaitable[str],
]
GateRunner = Callable[[str, Path, int], Awaitable[tuple[bool, str]]]
SkillToggle = Callable[["AgentSession", str, bool], str]
SessionRewire = Callable[["AgentSession"], None]


@dataclass
class AgentSession:
    """Facade for generic turn orchestration shared by all front-ends."""

    workspace: Path
    store: FileTapeStore
    record: SessionRecord
    session: RuntimeSession
    provider: ProviderClient | None = None
    profile: str | None = None
    model: str | None = None
    # Model-role slot → spec map (from effective_prefs). Subagent specs that
    # name a reserved slot resolve through this; see sake.roles.
    role_models: dict[str, str] = field(default_factory=dict)
    loop_config: LoopConfig = field(default_factory=LoopConfig)
    # None means resolve the live-provider default compactor per call.
    compactor: Compactor | None = None
    memory_store: FileMemoryStore | None = None
    global_memory_store: FileMemoryStore | None = None
    memory_provider: Any | None = None
    trusted: bool = False
    _trust_decision_fn: Callable[[], bool | None] | None = None
    commands: dict[str, Any] = field(default_factory=dict)
    skills: list[Any] = field(default_factory=list)
    extension_manager: Any | None = None
    goal: _goals.Goal | None = None
    tasks: TaskLedger = field(default_factory=TaskLedger)
    queue_mode: Literal["all", "one_at_a_time"] = "one_at_a_time"
    steering_queue: deque[UserQueueItem] = field(default_factory=deque)
    follow_up_queue: deque[UserQueueItem] = field(default_factory=deque)
    _queue_lock: Lock = field(default_factory=Lock)
    _queue_rev: int = 0
    build_registry: RegistryFactory | None = None
    rebuild_prompt: PromptFactory | None = None
    spawn_subagent_fn: SubagentFactory | None = None
    client_for_profile_fn: Callable[[str, str | None], ProviderClient] | None = None
    set_skill_enabled_fn: SkillToggle | None = None
    rewire_session_fn: SessionRewire | None = None
    gate_prompt: str = _goals.GATE_SYSTEM_DEFAULT
    gate_runner: GateRunner | None = None
    # App-owned MCP fleet (opaque here); ``ensure_mcp_ready`` runs before each
    # turn so eager servers come up inside a running event loop.
    mcp_manager: Any | None = None
    mcp_diagnostics: Any | None = None
    ensure_mcp_ready: Callable[[], Awaitable[None]] | None = None
    job_manager: Any | None = None
    background_active_step: Callable[[], bool] | None = None
    run_state: RunState = field(default_factory=RunState)
    _pending_provider_switch: _provider_switch.PendingProviderSwitch | None = None
    _TASK_GATE_MAX_NUDGES: ClassVar[int] = 2
    _reasoning_override: ReasoningLevel | None = None
    _subagents_in_flight: int = 0
    _judge: JudgeService | None = None
    _rebuild_judge: Callable[[AgentSession], JudgeService | None] | None = None

    def __post_init__(self) -> None:
        self.bind_memory_resolver()

    def bind_memory_resolver(self) -> None:
        """Bind live trust- and store-aware memory attachment projection."""
        builder = getattr(self.session, "context_builder", None)
        if builder is not None:
            builder.memory_attachment_resolver = self._resolve_memory_attachments

    def auto_memory_eligible(self) -> bool:
        """Return whether automatic memory recall, recording, and projection apply."""
        return _memory_flow.auto_memory_eligible(self)

    def _resolve_memory_attachments(self, entries: Sequence[Any]) -> dict[int, str]:
        return _memory_flow.resolve_memory_attachments(self, entries)

    def set_compose_mode(self, enabled: bool) -> None:
        """Toggle compose orchestrator mode."""
        _run_flow.set_compose_mode(self, enabled)

    async def submit_user(
        self,
        text: str,
        *,
        images: Sequence[ImageAttachment] | None = None,
    ) -> LoopResult:
        """Append user text and optional images and run one agent loop turn."""
        return await _run_flow.submit_user(self, text, images=images)

    async def _run_agent_once(self) -> LoopResult:
        """Run one loop attempt without appending another user message."""
        return await _run_flow.run_agent_once(self)

    async def _pre_stop_chain(self) -> str | None:
        """Composed pre-stop hook: task gate first, then goal judge gate."""
        return await _goals.pre_stop_chain(self)

    async def _goal_judge_gate(self) -> str | None:
        """Judge an active goal at stop-time."""
        return await _goals.goal_judge_gate(self)

    def _transcript_for_judge(self) -> list[Any]:
        """Return the runtime message list the judge should see."""
        return _goals.transcript_for_judge(self)

    def _last_assistant_message_id(self) -> str | None:
        return _goals.last_assistant_message_id(self)

    async def _record_goal_verdict(
        self,
        verdict: Any,
        message_id: str | None,
        *,
        final: bool,
        capped: bool = False,
    ) -> None:
        await _goals.record_goal_verdict(
            self, verdict, message_id, final=final, capped=capped
        )

    @staticmethod
    def _render_goal_reminder(condition: str, reason: str) -> str:
        """Synthetic user turn injected when the judge says the goal is not done."""
        return _goals.render_goal_reminder(condition, reason)

    async def _task_stop_gate(self) -> str | None:
        """Pre-stop nudge: remind the model about incomplete tasks."""
        return await _goals.task_stop_gate(self)

    def effective_reasoning(self) -> ReasoningLevel:
        """Resolve the thinking effort for the next run."""
        return _provider_options.effective_reasoning(self)

    def effective_max_tokens(self) -> int | None:
        """Resolve max output tokens: profile config > registry > client floor."""
        return _provider_options.effective_max_tokens(self)

    @property
    def subagents_in_flight(self) -> int:
        """Number of sub-agent loops currently running under this session."""
        return self._subagents_in_flight

    @property
    def effective_permission_mode(self) -> str:
        """Live effective permission mode string when bound by app composition."""
        fn = getattr(self, "_effective_permission_mode_fn", None)
        return str(fn()) if callable(fn) else "auto"

    def _provider_request_kwargs(self) -> dict[str, Any]:
        """Pre-translate effective reasoning + max_tokens to provider kwargs."""
        return _provider_options.provider_request_kwargs(self)

    def set_reasoning(self, level: ReasoningLevel | None) -> None:
        """Set the runtime reasoning override (``/reasoning``). Applies next run."""
        _provider_options.set_reasoning(self, level)

    def _compaction_ladder(self) -> list[tuple[str, Callable[[], Awaitable[bool]]]]:
        """Progressive context-reduction steps, cheapest first."""
        return _overflow_recovery.compaction_ladder(self)

    async def _retry_after_context_overflow(self, result: LoopResult) -> LoopResult:
        """Recover from context overflow with progressive compaction."""
        return await _overflow_recovery.retry_after_context_overflow(self, result)

    def _context_window(self) -> int:
        """The active model's context window in tokens (0 if unknown)."""
        return _compaction_flow.context_window(self)

    async def _maybe_preflight_compact(self) -> None:
        """Compact before the provider call when the projected prompt is too full."""
        await _compaction_flow.maybe_preflight_compact(self)

    def steer(
        self,
        text: str,
        *,
        images: Sequence[ImageAttachment] | None = None,
    ) -> None:
        """Queue a steering message for the next turn boundary."""
        _queues.steer(self, text, images=images)

    def follow_up(
        self,
        text: str,
        *,
        images: Sequence[ImageAttachment] | None = None,
    ) -> None:
        """Queue a follow-up message after the current run would otherwise stop."""
        _queues.follow_up(self, text, images=images)

    def pending_snapshot(self) -> _queues.PendingSnapshot:
        """Return an atomic snapshot of pending steer/follow-up messages."""
        return _queues.snapshot(self)

    def pop_pending(
        self,
        *,
        expected_rev: int | None = None,
        expected_mode: _queues.BusyMode | None = None,
    ) -> _queues.PoppedQueueItem | None:
        """Remove and return the bottom displayed pending message, if unchanged."""
        return _queues.pop_last(
            self, expected_rev=expected_rev, expected_mode=expected_mode
        )

    def _drain(self, queue: deque[UserQueueItem]) -> list[UserQueueItem]:
        """Drain one or all queued messages according to the session queue mode."""
        return _queues.drain(self, queue)

    async def _drain_steering(self) -> list[UserQueueItem]:
        return await _queues.drain_steering(self)

    async def _drain_follow_up(self) -> list[UserQueueItem]:
        items = await _queues.drain_follow_up(self)
        if not items:
            return []
        try:
            return await _memory_flow.recall_for_follow_ups(self, items)
        except BaseException:
            _queues.requeue_front(self, "follow_up", items)
            raise

    async def _prepare_next_turn(
        self,
        turn: int,
        snapshot: TurnSnapshot,
    ) -> TurnSnapshot | None:
        """Apply pending provider/model changes at a turn boundary."""
        return await _provider_switch.prepare_next_turn(self, turn, snapshot)

    def estimate_context_tokens(self) -> int:
        """Provider-context size in tokens."""
        return _context_budget.estimate_context_tokens(self.session, self.model)

    def context_token_breakdown(self) -> dict[str, int]:
        """Per-category token counts used by compaction triggers and `/context`."""
        return _context_budget.context_token_breakdown(self.session, self.model)

    def context_breakdown(self) -> dict[str, int]:
        """Per-category char counts mirroring context token estimation."""
        return _context_budget.context_breakdown(self.session)

    async def _maybe_idle_compact(self) -> None:
        """Auto-compact when the estimated context crosses the configured budget."""
        await _compaction_flow.maybe_idle_compact(self)

    def _maybe_threshold_checkpoints(self) -> None:
        """Write rewind checkpoints for configured context-fill thresholds."""
        _compaction_flow.maybe_threshold_checkpoints(self)

    def prune_tool_output(self, *, force: bool = False) -> dict[str, int]:
        """Replace old tool-result bodies with placeholders."""
        return _tool_output_prune.prune_tool_output(self, force=force)

    async def memory_view(self) -> str:
        """Show long-term lessons and this session's short-term note count."""
        return await _diagnostics.memory_view(self)

    async def memory_search(self, query: str) -> str:
        """Search memory through the configured memory provider."""
        return await _diagnostics.memory_search(self, query)

    async def memory_add(
        self, slug: str, fact: str, *, objective: str = "", scope: str = "project"
    ) -> str:
        """Save or update a durable lesson in ``scope`` and reconcile the index."""
        return await _diagnostics.memory_add(
            self, slug, fact, objective=objective, scope=scope
        )

    async def memory_forget(self, slug: str, *, scope: str = "project") -> str:
        """Delete a durable lesson in ``scope`` and reconcile the index."""
        return await _diagnostics.memory_forget(self, slug, scope=scope)

    async def memory_reindex(self) -> str:
        """Rebuild the derived memory index from source files."""
        return await _diagnostics.memory_reindex(self)

    async def memory_audit(self, *, fix: bool = False) -> str:
        """Scan project and global memory stores for security/hygiene issues."""
        return await _diagnostics.memory_audit(self, fix=fix)

    def _raw_compact_threshold(self) -> int:
        """Effective compaction threshold in tokens before the reserve margin."""
        return _compact_triggers.raw_compact_threshold(self)

    def _find_compact_cut_point(
        self,
        *,
        keep_recent: int,
        force: bool = False,
    ) -> int | None:
        """Find the first entry id that remains raw after compaction."""
        return _compaction_flow.find_compact_cut_point(
            self, keep_recent=keep_recent, force=force
        )

    def _resolve_compactor(self, *, focus: str = "") -> Compactor:
        """Return the active compactor."""
        return _compaction_flow.resolve_compactor(self, focus=focus)

    async def compact(
        self, *, keep_recent: int | None = None, force: bool = False, focus: str = ""
    ) -> str:
        """Summarize the oldest branch turns into one append-only entry."""
        return await _compaction_flow.compact(
            self, keep_recent=keep_recent, force=force, focus=focus
        )

    def doctor(self) -> str:
        """Local environment health check."""
        return _diagnostics.doctor(self)

    def audit(self) -> str:
        """Session diagnostics + config/safety review (read-only)."""
        return _diagnostics.audit(self)

    def switch_provider(
        self,
        provider: ProviderClient,
        *,
        profile: str,
        model: str,
    ) -> None:
        """Switch the provider/model used by the next loop run."""
        _provider_switch.switch_provider(self, provider, profile=profile, model=model)

    def _apply_provider_switch(
        self,
        provider: ProviderClient,
        *,
        profile: str,
        model: str,
    ) -> None:
        """Apply a provider/model switch immediately."""
        _provider_switch.apply_provider_switch(
            self, provider, profile=profile, model=model
        )

    def replace_record(self, record: SessionRecord) -> None:
        """Replace the active session record and runtime tape."""
        _reload.replace_record(self, record)

    async def spawn_subagent(
        self,
        task: str,
        *,
        model: str | None = None,
        tools: list[str] | None = None,
        prompt: str = "",
        context: ContextProjection = "partial",
    ) -> str:
        """Run a sub-agent on a fresh tape."""
        if self.spawn_subagent_fn is None:
            return "No model selected; cannot spawn sub-agent."
        return await self.spawn_subagent_fn(self, task, model, tools, prompt, context)

    _SUBAGENT_TAIL_TURNS = 4

    def _subagent_context_preamble(self) -> str:
        """Build a structured context preamble for a spawned sub-agent."""
        return _subagents.subagent_context_preamble(self)

    def _request_kwargs_for(
        self, client: ProviderClient | None, model: str | None
    ) -> dict[str, Any]:
        """Translate reasoning and max_tokens for an arbitrary client/model."""
        return _subagents.request_kwargs_for(client, model)

    def _resolve_subagent_runtime(
        self, spec: str | None
    ) -> tuple[ProviderClient, str | None, dict[str, Any]]:
        """Resolve a sub-agent model spec."""
        return _subagents.resolve_subagent_runtime(self, spec)

    def resolve_role_runtime(self, slot: str) -> tuple[ProviderClient, str | None]:
        """Resolve a role slot to (client, model) for an aspect job (compaction,
        judge). Unassigned slot → this session's own provider+model. Cross-provider
        when the slot names ``<profile>@<model>`` on another profile."""
        client, model, _kwargs = _subagents.resolve_model_spec(self, slot)
        return client, model

    async def side_query(
        self,
        prompt: str,
        *,
        slot: str = "fast",
        max_tokens: int = 48,
        timeout_s: float = 8.0,
        reasoning: ReasoningLevel = ReasoningLevel.NONE,
        allow_default_fallback: bool = False,
        caller: str = "extension",
    ) -> str | None:
        """Run an untaped single-shot completion against a role slot."""
        return await _side_query.side_query(
            self,
            prompt,
            slot=slot,
            max_tokens=max_tokens,
            timeout_s=timeout_s,
            reasoning=reasoning,
            allow_default_fallback=allow_default_fallback,
            caller=caller,
        )

    async def _run_subagent(
        self,
        task: str,
        registry: ToolRegistry,
        model: str | None,
        prompt_suffix: str = "",
        context: ContextProjection = "partial",
    ) -> str:
        """Generic sub-agent mechanism."""
        return await _subagents.run_subagent(
            self, task, registry, model, prompt_suffix, context
        )

    def reload_extensions(self) -> str:
        """Re-scan commands/skills and rebuild prompt/tool registry state."""
        return _reload.reload_extensions(self)

    def set_skill_enabled(self, name: str, *, enabled: bool) -> str:
        """Enable/disable a skill by name."""
        return _reload.set_skill_enabled(self, name, enabled=enabled)

    def refresh_goal_context(self) -> None:
        """Sync session.config.goal_context from the current goal state."""
        _goals.refresh_goal_context(self)

    def refresh_task_ledger(self) -> None:
        """Sync session.config.task_ledger_context from the current task tree."""
        self.session.config.task_ledger_context = self.tasks.render()

    async def propose_gate(self, objective: str) -> str | None:
        """Ask the model for a one-command completion gate; return None if unsure."""
        return await _goals.propose_gate(self, objective)

    async def check_goal_gate(self) -> tuple[bool, str]:
        """Run the active goal's injected shell gate."""
        return await _goals.check_goal_gate(self)

"""Runtime configuration, policy, and shared loop-facing aliases."""

from collections.abc import Awaitable, Callable
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, model_validator

from sake.agent.loop import RuntimeContext, ToolExecutionBatch
from sake.agent.runtime.roots import AccessRoots
from sake.agent.tools import ToolPermission, ToolSideEffect
from sake.agent.tools.policy import PolicyDecision

CompactMode = Literal["sake", "codex", "claude"]


class CompactPolicy(BaseModel):
    """Conversation compaction settings for one runtime session.

    See ``docs/design/compaction-strategies.md``. The new fields ship the layered
    behavior **off by default**: ``compactor="llm"`` keeps today's summarizer,
    ``compact_at_context_fraction=None`` keeps the fixed token trigger, and
    ``prune_tool_output=False`` disables the zero-LLM prune. Each is opted into
    independently.
    """

    keep_recent_turns: int = Field(default=4, ge=1)
    reserve_tokens: int = Field(default=8_000, ge=0)
    retry_on_context_length: bool = True
    # Caps the progressive-compaction ladder on context overflow (Phase 0b A3):
    # each pass applies the next reduction rung (prune → summarize old turns →
    # summarize down to the last turn → summarize within the turn) and re-runs
    # the turn. Default covers the full ladder; set to 1 for the old single-pass
    # behavior, 0 to disable.
    max_context_length_retries: int = Field(default=4, ge=0, le=4)
    # Which compactor produces the summary.
    compactor: Literal["llm", "extract"] = "llm"
    # Model-aware trigger: when set, compact at ``window * fraction`` instead of
    # the fixed ``idle_compact_at_tokens``. ``None`` keeps the fixed trigger.
    compact_at_context_fraction: float | None = Field(default=None, ge=0.1, le=0.95)
    # Zero-LLM tool-output prune lever (runs before any compactor).
    prune_tool_output: bool = False
    prune_protect_tokens: int = Field(default=40_000, ge=0)
    prune_minimum_tokens: int = Field(default=20_000, ge=0)
    # Multi-threshold checkpoint schedule: context-fill fractions at which a
    # rewind checkpoint label is written (independent of compaction). Empty
    # list (default) disables it. E.g. [0.4, 0.6, 0.8] writes a checkpoint when
    # usage crosses 40%, 60%, 80% of the model's window. Each fires once per
    # run, reset on compaction (the estimate drops). See
    # mimo-context-tasks-subagents.md §C.
    checkpoint_thresholds: list[float] = Field(default_factory=list)
    mode: CompactMode = "sake"


class RuntimeConfig(BaseModel):
    """Configuration for one runtime session."""

    workspace: Path
    system_prompt: str = ""
    goal_context: str = ""
    max_tool_concurrency: int = Field(default=8, ge=1, le=64)
    tool_timeout_seconds: int = Field(default=60, ge=1)
    # Approval prompt timeout. Remote channels (Telegram) need minutes, not
    # seconds, for a human to respond. server/telegram/ask.py mirrors this
    # value - if they drift, the executor may deny while the chat later shows
    # "approved". See docs/tasks/c-c-telegram-plan.md Slice 4 decision 7.
    approval_timeout_seconds: float = Field(default=300.0, ge=1)
    max_tool_output_bytes: int = Field(default=200_000, ge=1)
    idle_compact_at_tokens: int = Field(default=90_000, ge=0)
    compact_policy: CompactPolicy = Field(default_factory=CompactPolicy)
    # Budgeted injection: per-section token caps on the system-message sections
    # assembled by ContextBuilder (see docs/design/mimo-context-tasks-subagents.md
    # §1). Each section is tail-truncated when it exceeds its cap — the tail of a
    # system prompt / goal is usually the most operative.
    system_prompt_token_cap: int = Field(default=32_000, ge=1)
    goal_context_token_cap: int = Field(default=4_000, ge=1)
    task_ledger_context: str = ""
    task_ledger_token_cap: int = Field(default=2_000, ge=1)
    # G2: cap on judge-driven pre_stop re-entries per goal. Mirrors MiMo's
    # MAX_GOAL_REACT (12). Bounds the worst case where the judge keeps
    # saying "not yet" but progress is genuine — the agent is allowed to
    # stop after this many rounds so a flaky or overly-strict judge can
    # never trap the user indefinitely. Tunable per session; default
    # matches the upstream constant. See docs/tasks/goal-judge-plan.md §G2.
    max_goal_react: int = Field(default=12, ge=1, le=64)
    # Read-before-write version guard for write-class tools; off by default so
    # existing sessions and tests keep their current behavior.
    enable_fs_observation_guard: bool = False
    # Identical-call counts at which the repeat guard appends a soft reminder.
    repeat_reminder_thresholds: tuple[int, ...] = (3, 5, 8)
    roots: AccessRoots | None = None
    can_add_read_dir: bool = False
    confine_reads: bool = False
    max_context_images: int = Field(default=20, ge=0)
    image_eviction_step_percent: int = Field(default=25, ge=1, le=100)

    @model_validator(mode="after")
    def _default_roots(self) -> "RuntimeConfig":
        if self.roots is None:
            self.roots = AccessRoots(primary=self.workspace)
        return self


class ToolExecutionStatus(StrEnum):
    """Runtime-level tool execution statuses."""

    OK = "ok"
    DENIED = "denied"
    INVALID_ARGUMENTS = "invalid_arguments"
    UNKNOWN_TOOL = "unknown_tool"
    TIMEOUT = "timeout"
    ERROR = "error"


class ToolPolicyRequest(BaseModel):
    """Input passed to a harness policy callback before handler execution."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    tool_call_id: str = ""
    tool_name: str
    permission: ToolPermission
    side_effect: ToolSideEffect
    arguments: BaseModel
    workspace: Path


ToolPolicyCallback = Callable[
    [ToolPolicyRequest],
    PolicyDecision | Awaitable[PolicyDecision],
]


class RecalledText(str):
    """Queued user text that carries the memory refs recalled for it.

    ``RuntimeSession.append_user`` anchors ``memory_refs`` on the USER tape entry,
    so a queued follow-up gets recall without the loop knowing about memory.
    """

    memory_refs: tuple[dict[str, Any], ...]

    def __new__(
        cls, text: str, memory_refs: tuple[dict[str, Any], ...]
    ) -> "RecalledText":
        obj = super().__new__(cls, text)
        obj.memory_refs = memory_refs
        return obj


class MemoryContextProvider(Protocol):
    """Optional read-only memory context provider boundary."""

    async def for_run(self, run_id: str, objective: str) -> list[str]:
        """Return memory snippets relevant to ``objective`` for this run."""
        ...


__all__ = [
    "CompactMode",
    "CompactPolicy",
    "MemoryContextProvider",
    "RecalledText",
    "RuntimeConfig",
    "RuntimeContext",
    "ToolExecutionBatch",
    "ToolExecutionStatus",
    "ToolPolicyCallback",
    "ToolPolicyRequest",
]

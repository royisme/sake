"""Public types and narrow protocols for the agent loop."""

from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Protocol

from pydantic import BaseModel, Field

from sake.agent.tools import ToolResult
from sake.provider.types import (
    ChatCompletionMessageToolCall,
    CompletionResponse,
    ImageAttachment,
    MessageInput,
    StreamEvent,
    StreamFunction,
)


class LoopStatus(StrEnum):
    """Terminal status for a loop run."""

    COMPLETED = "completed"
    MAX_STEPS = "max_steps"
    PROVIDER_ERROR = "provider_error"
    TOOL_ERROR = "tool_error"
    CANCELLED = "cancelled"


class RetryConfig(BaseModel):
    """Provider-call retry policy for transient failures."""

    max_attempts: int = Field(default=3, ge=1, le=10)
    base_delay_seconds: float = Field(default=1.0, ge=0)
    max_delay_seconds: float = Field(default=30.0, ge=0)
    jitter_seconds: float = Field(default=0.25, ge=0)


class LoopConfig(BaseModel):
    """Configuration for one loop run; ``max_steps=None`` disables the step cap."""

    max_steps: int | None = Field(default=20, ge=1)
    loop_gate_threshold: int = Field(default=3, ge=0, le=20)
    loop_gate_redirects: int = Field(default=1, ge=0, le=5)
    stream: bool = True
    provider_retry: RetryConfig = Field(default_factory=RetryConfig)


class LoopStep(BaseModel):
    """Summary of one provider step."""

    index: int
    finish_reason: str | None = None
    tool_call_count: int = 0
    assistant_text: str = ""


class LoopResult(BaseModel):
    """Final loop result returned to the harness."""

    status: LoopStatus
    steps: list[LoopStep]
    assistant_text: str
    stop_reason: str | None = None
    error: str | None = None
    error_type: str | None = None
    error_class: str | None = None


class RuntimeContext(BaseModel):
    """Provider-ready context built by the runtime."""

    messages: list[MessageInput]
    tool_specs: list[dict[str, Any]] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ToolExecutionBatch(BaseModel):
    """Ordered tool execution results from the runtime."""

    results: list[ToolResult]

    @property
    def fatal(self) -> bool:
        """Return whether any tool result should stop the loop."""
        return any(result.fatal for result in self.results)

    @property
    def terminate(self) -> bool:
        """Return whether any tool asked the loop to stop gracefully."""
        return any(result.terminate for result in self.results)


class CreateCompletionFunction(Protocol):
    """Injected non-streaming provider call used by the loop."""

    async def __call__(
        self,
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> CompletionResponse:
        """Create one normalized completion."""
        ...


@dataclass(frozen=True)
class TurnSnapshot:
    """Provider-facing state frozen for one loop turn."""

    model: str | None
    stream: bool
    create_completion: CreateCompletionFunction
    stream_completion: StreamFunction
    request_kwargs: dict[str, Any] = field(default_factory=dict)
    """Extra provider request kwargs for this turn (already provider-specific):
    the resolved thinking config and ``max_tokens``. Pre-translated by the
    session so the loop stays provider-agnostic — it just merges this in."""


@dataclass(frozen=True)
class QueuedUserMessage:
    """User prompt plus optional image attachments queued mid-run."""

    text: str
    images: tuple[ImageAttachment, ...] = ()


UserQueueItem = str | QueuedUserMessage


class RuntimeForLoop(Protocol):
    """Small runtime protocol consumed by the loop."""

    async def build_context(self) -> RuntimeContext:
        """Build provider-ready context for the next step."""
        ...

    async def append_assistant_response(
        self,
        response: CompletionResponse,
        *,
        model: str | None = None,
    ) -> None:
        """Append the full assistant response to runtime tape."""
        ...

    async def append_user(
        self,
        content: str,
        *,
        images: Sequence[ImageAttachment] | None = None,
    ) -> None:
        """Inject a user message (steering / follow-up) before the next turn."""
        ...

    async def execute_tool_calls(
        self,
        tool_calls: list[ChatCompletionMessageToolCall],
    ) -> ToolExecutionBatch:
        """Execute model-requested tools and append tool results."""
        ...

    async def emit_stream_event(self, event: StreamEvent) -> None:
        """Relay a provider stream event to runtime sinks."""
        ...

    async def append_event(self, event_type: str, data: Mapping[str, object]) -> None:
        """Emit a structured runtime event onto the bus."""
        ...


class ProviderForLoop(Protocol):
    """Provider subset consumed by the loop."""

    async def create_chat_completion(
        self,
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> CompletionResponse:
        """Create one non-streaming completion."""
        ...

    def stream_chat_completion(
        self,
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamEvent]:
        """Stream one completion and end with a done event."""
        ...

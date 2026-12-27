"""Runtime engine state consumed by the agent loop (formerly ``session.py``).

One ``RuntimeSession`` is the per-run state container — tape, config, tool
registry, event bus + sinks, policy — that the loop runs inside. Renamed from
``session.py`` to disambiguate from ``harness/session.py`` (the composition
root); see ``docs/design/front-end-structure.md`` Change 2.
"""

import inspect
from collections.abc import Mapping, Sequence
from pathlib import Path

from sake.agent.loop import RuntimeContext, ToolExecutionBatch
from sake.agent.runtime.context import ContextBuilder
from sake.agent.runtime.events import EventBus, RuntimeEvent
from sake.agent.runtime.executor import ToolExecutor
from sake.agent.runtime.roots import AccessRoots
from sake.agent.runtime.stream import StreamSink
from sake.agent.runtime.tape import InMemoryTape
from sake.agent.runtime.tool_events import ToolEvent, ToolEventSink
from sake.agent.runtime.types import RuntimeConfig, ToolPolicyCallback
from sake.agent.tools import ToolRegistry
from sake.provider.types import (
    ChatCompletionMessageToolCall,
    CompletionResponse,
    ImageAttachment,
    StreamEvent,
)


class RuntimeSession:
    """Execution environment for one loop run."""

    def __init__(
        self,
        config: RuntimeConfig,
        tools: ToolRegistry | None = None,
        *,
        policy: ToolPolicyCallback | None = None,
        stream_sinks: list[StreamSink] | None = None,
        tool_event_sinks: list[ToolEventSink] | None = None,
        tape: InMemoryTape | None = None,
    ) -> None:
        self._config: RuntimeConfig = config
        self.tape = tape or InMemoryTape()
        self.tools = tools if tools is not None else ToolRegistry()
        self.context_builder = ContextBuilder(config, self.tape, self.tools)
        # The bus is the single emit path. Observer sinks stay as plain lists
        # (append/remove/copy-forward friendly) driven by fan-out subscribers;
        # lifecycle events are persisted to tape by the RuntimeEvent subscriber.
        self.bus = EventBus()
        self.stream_sinks: list[StreamSink] = list(stream_sinks or [])
        self.tool_event_sinks: list[ToolEventSink] = list(tool_event_sinks or [])
        self.bus.subscribe(self._persist_event, event_type=RuntimeEvent)
        self.bus.subscribe(self._fan_out_stream, event_type=StreamEvent)
        self.bus.subscribe(self._fan_out_tool, event_type=ToolEvent)
        self.executor = ToolExecutor(config, self.tools, self.tape, policy, self.bus)

    @classmethod
    def create(
        cls,
        workspace: str | Path,
        *,
        system_prompt: str = "",
        tools: ToolRegistry | None = None,
        policy: ToolPolicyCallback | None = None,
        stream_sinks: list[StreamSink] | None = None,
        tool_event_sinks: list[ToolEventSink] | None = None,
    ) -> "RuntimeSession":
        """Create a runtime session from ergonomic constructor inputs."""
        config = RuntimeConfig(
            workspace=Path(workspace),
            system_prompt=system_prompt,
        )
        return cls(
            config,
            tools,
            policy=policy,
            stream_sinks=stream_sinks,
            tool_event_sinks=tool_event_sinks,
        )

    @property
    def config(self) -> RuntimeConfig:
        """Current runtime configuration shared by session components."""
        return self._config

    @config.setter
    def config(self, config: RuntimeConfig) -> None:
        self.set_config(config)

    def set_config(self, config: RuntimeConfig) -> None:
        """Replace runtime config across session, context, executor, and pipeline."""
        self._config = config
        self.context_builder.config = config
        self.executor.config = config
        self.executor.pipeline.config = config

    def set_roots(self, roots: AccessRoots) -> None:
        """Replace access roots and keep all runtime components in sync."""
        self.set_config(self.config.model_copy(update={"roots": roots}))

    async def build_context(self) -> RuntimeContext:
        """Build provider-ready messages and tool specs."""
        context = await self.context_builder.build()
        await self.append_event(
            "runtime.context.build",
            {
                "message_count": len(context.messages),
                "tool_count": len(context.tool_specs),
            },
        )
        await self.tape.flush()
        return context

    async def flush(self) -> None:
        """Flush buffered tape writes to durable storage."""
        await self.tape.flush()

    async def append_assistant_response(
        self,
        response: CompletionResponse,
        *,
        model: str | None = None,
    ) -> None:
        """Append an assistant response to tape."""
        self.tape.append_assistant_response(response, model=model)
        if response.usage is not None:
            self.context_builder.record_usage_attachments(self.tape.entries[-1].id)

    async def append_user(
        self,
        content: str,
        *,
        images: Sequence[ImageAttachment] | None = None,
    ) -> None:
        """Inject a user message mid-run (steering / follow-up injection)."""
        self.tape.append_user(
            str(content),
            images=images,
            memory_refs=getattr(content, "memory_refs", None),
        )

    async def execute_tool_calls(
        self,
        tool_calls: list[ChatCompletionMessageToolCall],
    ) -> ToolExecutionBatch:
        """Execute provider tool calls through the registry."""
        return await self.executor.execute(tool_calls)

    async def emit_stream_event(self, event: StreamEvent) -> None:
        """Emit one provider stream event onto the bus."""
        await self.bus.emit(event)

    async def emit_tool_event(self, event: ToolEvent) -> None:
        """Emit one tool event onto the bus."""
        await self.bus.emit(event)

    async def append_event(self, event_type: str, data: Mapping[str, object]) -> None:
        """Emit a lifecycle event onto the bus (persisted to tape)."""
        await self.bus.emit(RuntimeEvent(type=event_type, data=dict(data)))

    def _persist_event(self, event: RuntimeEvent) -> None:
        """Bus subscriber: write a lifecycle event to tape."""
        self.tape.append_event(event.type, event.data)

    async def _fan_out_stream(self, event: StreamEvent) -> None:
        """Bus subscriber: forward to stream sinks, isolating sink failures."""
        for sink in list(self.stream_sinks):
            try:
                result = sink(event)
                if inspect.isawaitable(result):
                    await result
            except Exception as exc:
                self.bus.errors.append(str(exc))

    async def _fan_out_tool(self, event: ToolEvent) -> None:
        """Bus subscriber: forward to tool-event sinks, isolating sink failures."""
        for sink in list(self.tool_event_sinks):
            try:
                result = sink(event)
                if inspect.isawaitable(result):
                    await result
            except Exception as exc:
                self.bus.errors.append(str(exc))

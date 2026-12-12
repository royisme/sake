"""Three-stage tool call pipeline: pre-execute, execute, post-execute."""

import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from sake.agent.runtime.executor_support import (
    absolute_paths,
    call_handler,
    denied_result,
    escaped_result,
    failure_result,
    first_escape,
    resolve_call,
    spilled_result,
    timeout_for,
)
from sake.agent.runtime.spill import SpillPolicy, SpillStore
from sake.agent.runtime.types import RuntimeConfig
from sake.agent.tools import (
    ToolContext,
    ToolDefinition,
    ToolOutput,
    ToolRegistry,
    ToolResult,
    ToolSideEffect,
)
from sake.agent.tools.guard import FileObservationGuard, RepeatToolGuard
from sake.agent.tools.policy import PolicyDecision
from sake.provider.types import ChatCompletionMessageToolCall


class PipelineHooks(Protocol):
    """Bus and policy surface the pipeline drives around one call."""

    async def emit_update(
        self,
        tool_call: ChatCompletionMessageToolCall,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> None: ...

    async def before_tool_call(
        self,
        tool_call: ChatCompletionMessageToolCall,
        definition: ToolDefinition,
        arguments: Any,
    ) -> tuple[Any, PolicyDecision | None]: ...

    async def policy_decision(
        self,
        tool_call: ChatCompletionMessageToolCall,
        definition: ToolDefinition,
        arguments: Any,
    ) -> PolicyDecision: ...


@dataclass(frozen=True)
class FrozenToolStep:
    """Tool table copied before a batch, so mid-step registry drift is inert."""

    tools: ToolRegistry

    @classmethod
    def capture(cls, tools: ToolRegistry) -> "FrozenToolStep":
        return cls(ToolRegistry(tools.definitions()))


@dataclass(frozen=True)
class AdmittedCall:
    definition: ToolDefinition
    arguments: Any


class ToolExecutionPipeline:
    """Validate and authorize a call, run it, then normalize its result."""

    def __init__(
        self, hooks: PipelineHooks, config: RuntimeConfig, tools: ToolRegistry
    ) -> None:
        self.hooks = hooks
        self.config = config
        self.tools = tools
        self.step = FrozenToolStep.capture(tools)
        self.spill = SpillStore(
            SpillPolicy(max_inline_bytes=config.max_tool_output_bytes)
        )
        self.repeats = RepeatToolGuard(config.repeat_reminder_thresholds)
        self.files = FileObservationGuard()
        self._semaphore = asyncio.Semaphore(config.max_tool_concurrency)
        self._semaphore_loop: asyncio.AbstractEventLoop | None = None

    def freeze(self) -> FrozenToolStep:
        self.step = FrozenToolStep.capture(self.tools)
        return self.step

    def reset_turn(self) -> None:
        self.repeats.reset()

    async def pre_execute(
        self, tool_call: ChatCompletionMessageToolCall, started: float
    ) -> ToolResult | AdmittedCall:
        call = resolve_call(self.step.tools, tool_call, started)
        if isinstance(call, ToolResult):
            return call
        definition, arguments = call

        # Confined before the policy gate so a user is never asked to approve an
        # already-invalid request; the hook may rewrite arguments, so re-check.
        escape = first_escape(definition, arguments, self.config.workspace)
        if escape is not None:
            return escaped_result(tool_call, escape, started)
        arguments, before_decision = await self.hooks.before_tool_call(
            tool_call, definition, arguments
        )
        escape = first_escape(definition, arguments, self.config.workspace)
        if escape is not None:
            return escaped_result(tool_call, escape, started)

        stale = self._stale_file(definition, arguments)
        if stale is not None:
            return denied_result(tool_call, stale, started)
        decision = before_decision or await self.hooks.policy_decision(
            tool_call, definition, arguments
        )
        if not decision.allowed:
            return denied_result(tool_call, decision, started)
        return AdmittedCall(definition, arguments)

    async def execute(
        self,
        tool_call: ChatCompletionMessageToolCall,
        definition: ToolDefinition,
        arguments: Any,
        started: float,
    ) -> ToolOutput | ToolResult:
        loop = asyncio.get_running_loop()
        if self._semaphore_loop is not loop:
            self._semaphore = asyncio.Semaphore(self.config.max_tool_concurrency)
            self._semaphore_loop = loop
        async with self._semaphore:
            timeout = timeout_for(
                definition, arguments, self.config.tool_timeout_seconds
            )
            cancel_event = asyncio.Event()
            context = ToolContext(
                tool_call_id=tool_call.id,
                on_update=lambda content, metadata=None: self.hooks.emit_update(
                    tool_call, content, metadata
                ),
                cancel_event=cancel_event,
                timeout_seconds=timeout,
            )
            task = asyncio.create_task(
                call_handler(definition.handler, arguments, context)
            )
            try:
                done, _pending = await asyncio.wait({task}, timeout=timeout)
                if not done:
                    raise TimeoutError
                return task.result()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                return failure_result(tool_call, exc, started)
            finally:
                cancel_event.set()
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    async def post_execute(
        self,
        tool_call: ChatCompletionMessageToolCall,
        definition: ToolDefinition,
        arguments: Any,
        outcome: ToolOutput | ToolResult,
        started: float,
    ) -> ToolResult:
        if isinstance(outcome, ToolResult):
            return outcome
        workspace = self.config.workspace or Path.cwd()
        max_bytes = definition.max_output_bytes or self.spill.policy.max_inline_bytes
        content, ref = await self.spill.spill(
            workspace, tool_call.id, outcome.content, max_bytes=max_bytes
        )
        for path in absolute_paths(definition, arguments, self.config.workspace):
            if definition.side_effect is ToolSideEffect.READ:
                self.files.record_read(path)
            else:
                self.files.record_write(path)
        return spilled_result(tool_call, outcome, content, ref, max_bytes, started)

    def _stale_file(
        self, definition: ToolDefinition, arguments: Any
    ) -> PolicyDecision | None:
        if not self.config.enable_fs_observation_guard:
            return None
        if definition.side_effect is not ToolSideEffect.WRITE:
            return None
        for path in absolute_paths(definition, arguments, self.config.workspace):
            decision = self.files.check_write(
                path, allow_create=definition.name == "write"
            )
            if decision is not None:
                return decision
        return None

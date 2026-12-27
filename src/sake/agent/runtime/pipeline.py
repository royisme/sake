"""Three-stage tool call pipeline: pre-execute, execute, post-execute."""

import asyncio
from contextlib import AsyncExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from sake.agent.runtime import executor_support as es
from sake.agent.runtime.nested import is_nested_call
from sake.agent.runtime.roots import AccessRoots
from sake.agent.runtime.spill import SpillPolicy, SpillStore
from sake.agent.runtime.types import RuntimeConfig
from sake.agent.tools import (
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
        self._config = config
        self.tools = tools
        self.step = FrozenToolStep.capture(tools)
        self.spill = SpillStore(
            SpillPolicy(max_inline_bytes=config.max_tool_output_bytes)
        )
        self.repeats = RepeatToolGuard(config.repeat_reminder_thresholds)
        self.files = FileObservationGuard()
        self._semaphore_limit = config.max_tool_concurrency
        self._semaphore = asyncio.Semaphore(self._semaphore_limit)
        self._semaphore_loop: asyncio.AbstractEventLoop | None = None

    @property
    def config(self) -> RuntimeConfig:
        return self._config

    @config.setter
    def config(self, config: RuntimeConfig) -> None:
        prev, self._config = self._config, config
        if config.max_tool_output_bytes != prev.max_tool_output_bytes:
            self.spill.policy = self.spill.policy.model_copy(
                update={"max_inline_bytes": config.max_tool_output_bytes}
            )
        if config.repeat_reminder_thresholds != prev.repeat_reminder_thresholds:
            self.repeats.thresholds = tuple(sorted(config.repeat_reminder_thresholds))
        if config.max_tool_concurrency != self._semaphore_limit:
            self._semaphore_limit = config.max_tool_concurrency
            self._semaphore = asyncio.Semaphore(self._semaphore_limit)
            self._semaphore_loop = None

    def freeze(self) -> FrozenToolStep:
        self.step = FrozenToolStep.capture(self.tools)
        return self.step

    def reset_turn(self) -> None:
        self.repeats.reset()

    async def pre_execute(
        self,
        tool_call: ChatCompletionMessageToolCall,
        started: float,
        *,
        tools: ToolRegistry | None = None,
    ) -> ToolResult | AdmittedCall:
        call = es.resolve_call(tools or self.step.tools, tool_call, started)
        if isinstance(call, ToolResult):
            return call
        definition, arguments = call

        allow_read = definition.name == "read" and not is_nested_call(tool_call.id)
        roots = self._roots_for(allow_read)

        def escape(args: Any) -> ToolResult | None:
            if (
                allow_read
                and not self.config.confine_reads
                and getattr(args, "mode", None) != "directory"
            ):
                return None
            return es.escape_denied(
                tool_call,
                definition,
                args,
                roots,
                started,
                allow_read_grant=allow_read,
                can_add_read_dir=self.config.can_add_read_dir,
            )

        if denied := escape(arguments):
            return denied
        try:
            arguments, before_decision = await self.hooks.before_tool_call(
                tool_call, definition, arguments
            )
        except es.HookRewriteInvalid as exc:
            return es.validation_error_result(
                tool_call.id,
                tool_call.function.name,
                exc.definition or definition,
                exc.validation_error,
                source="hook_rewrite",
            )
        if denied := escape(arguments):
            return denied

        stale = self._stale_file(definition, arguments)
        if stale is not None:
            return es.denied_result(tool_call, stale, started)
        if before_decision is not None and not before_decision.allowed:
            return es.denied_result(tool_call, before_decision, started)
        decision = await self.hooks.policy_decision(tool_call, definition, arguments)
        if not decision.allowed:
            return es.denied_result(tool_call, decision, started)
        return AdmittedCall(definition, arguments)

    def _roots_for(self, allow: bool) -> AccessRoots:
        roots = self.config.roots or AccessRoots(primary=self.config.workspace)
        return roots if allow else roots.model_copy(update={"read_grants": ()})

    async def execute(
        self,
        tool_call: ChatCompletionMessageToolCall,
        definition: ToolDefinition,
        arguments: Any,
        started: float,
        *,
        gated: bool = True,
        allow_spill: bool = True,
        max_result_bytes: int | None = None,
    ) -> ToolOutput | ToolResult:
        async with AsyncExitStack() as stack:
            if gated:
                loop = asyncio.get_running_loop()
                if self._semaphore_loop is not loop:
                    self._semaphore = asyncio.Semaphore(self._semaphore_limit)
                    self._semaphore_loop = loop
                await stack.enter_async_context(self._semaphore)
            ws = self.config.workspace or Path.cwd()
            return await es.run_guarded_handler(
                self.spill,
                ws,
                tool_call,
                definition,
                arguments,
                started,
                default_timeout_seconds=self.config.tool_timeout_seconds,
                on_update=lambda c, m=None: self.hooks.emit_update(tool_call, c, m),
                allow_spill=allow_spill,
                max_result_bytes=max_result_bytes,
            )

    def observe(self, definition: ToolDefinition, arguments: Any) -> None:
        """Record file read/write observations for the CAS staleness guard."""
        for path in es.absolute_paths(definition, arguments, self.config.workspace):
            if (
                definition.side_effect is ToolSideEffect.READ
                and definition.name == "read"
            ):
                self.files.record_read(path)
            elif definition.side_effect is ToolSideEffect.WRITE:
                self.files.record_write(path)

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
        ws = self.config.workspace or Path.cwd()
        cap = es.effective_max_output_bytes(
            definition, arguments, self.spill.policy.max_inline_bytes
        )
        content, ref = await self.spill.spill(
            ws, tool_call.id, outcome.content, max_bytes=cap
        )
        self.observe(definition, arguments)
        return es.spilled_result(tool_call, outcome, content, ref, cap, started)

    def _stale_file(
        self, definition: ToolDefinition, arguments: Any
    ) -> PolicyDecision | None:
        if (
            not self.config.enable_fs_observation_guard
            or definition.side_effect is not ToolSideEffect.WRITE
        ):
            return None
        allow_create = definition.name == "write"
        for path in es.absolute_paths(definition, arguments, self.config.workspace):
            if decision := self.files.check_write(path, allow_create=allow_create):
                return decision
        return None

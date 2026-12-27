"""Tool execution orchestration for runtime sessions."""

import asyncio
import inspect
import time
from typing import Any, Literal
from uuid import uuid4

from pydantic import ValidationError

from sake.agent.loop import ToolExecutionBatch
from sake.agent.runtime.events import (
    AfterToolCall,
    ApprovalOption,
    ApprovalRequest,
    BeforeToolCall,
    EventBus,
)
from sake.agent.runtime.executor_results import (
    merge_timeout_partial,
    partial_outcome_scope,
)
from sake.agent.runtime.executor_support import (
    HookRewriteInvalid,
    arguments_summary,
    batch_has_side_effects,
    batch_is_concurrent,
    decode_arguments,
    error_result,
    interrupted_result,
    run_tool_batch,
    validation_error_result,
)
from sake.agent.runtime.pipeline import ToolExecutionPipeline
from sake.agent.runtime.tape import InMemoryTape
from sake.agent.runtime.tool_events import ToolEvent, ToolUpdate
from sake.agent.runtime.types import (
    RuntimeConfig,
    ToolExecutionStatus,
    ToolPolicyCallback,
    ToolPolicyRequest,
)
from sake.agent.tools import ToolRegistry, ToolResult
from sake.agent.tools.policy import PolicyDecision
from sake.provider.types import ChatCompletionMessageToolCall

_NO_APPROVAL_HANDLER = "approval required but no approval handler is registered"


class ToolExecutor:
    """Validate, authorize, execute, and record provider tool calls."""

    def __init__(
        self,
        config: RuntimeConfig,
        tools: ToolRegistry,
        tape: InMemoryTape,
        policy: ToolPolicyCallback | None = None,
        bus: EventBus | None = None,
    ) -> None:
        self.config = config
        self.tools = tools
        self.tape = tape
        self.policy = policy
        self.bus = bus
        self.pipeline = ToolExecutionPipeline(self, config, tools)
        self.pipeline.spill.session_id_getter = self._session_id

    def _session_id(self) -> str | None:
        meta = getattr(self.tape, "meta", None)
        sid = getattr(meta, "id", None)
        return sid if isinstance(sid, str) and sid else None

    async def execute(
        self,
        tool_calls: list[ChatCompletionMessageToolCall],
    ) -> ToolExecutionBatch:
        """Execute a batch, taping each result as soon as it is known.

        A batch runs concurrently only when every call is read-class; a batch
        that mixes in a write/git call runs serially in the model's requested
        order, so ``[write a, read a]`` reads what the write just produced.
        Results stay in the requested order, and a cancelled batch still tapes
        one result per call id so the provider-facing history stays valid.
        """
        step = self.pipeline.freeze()
        if batch_has_side_effects(step.tools, tool_calls):
            try:
                await self.tape.flush()
            except BaseException:
                self._record_interrupted(tool_calls)
                raise
        with partial_outcome_scope():
            results = await run_tool_batch(
                tool_calls,
                self._execute_one,
                self.tape.append_tool_result,
                concurrent=batch_is_concurrent(step.tools, tool_calls),
            )
        return ToolExecutionBatch(results=results)

    def _record_interrupted(
        self, tool_calls: list[ChatCompletionMessageToolCall]
    ) -> None:
        recorded: set[str] = set()
        for tool_call in tool_calls:
            if tool_call.id in recorded:
                continue
            self.tape.append_tool_result(interrupted_result(tool_call))
            recorded.add(tool_call.id)

    def reset_turn_guards(self) -> None:
        """Clear per-turn tool guards; call at the start of a new user turn."""
        self.pipeline.reset_turn()

    async def dispatch_nested(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        parent_call_id: str,
        seq: int,
        parent_name: str = "run_code",
        max_result_bytes: int = 8 * 1024 * 1024,
    ) -> ToolResult:
        """Execute one audited nested tool call without writing to main tape."""
        from sake.agent.runtime.nested import dispatch_nested as _dispatch_nested

        return await _dispatch_nested(
            self,
            name,
            arguments,
            parent_call_id=parent_call_id,
            seq=seq,
            parent_name=parent_name,
            max_result_bytes=max_result_bytes,
        )

    async def _execute_one(
        self,
        tool_call: ChatCompletionMessageToolCall,
    ) -> ToolResult:
        started = time.monotonic()
        raw_arguments = decode_arguments(tool_call.function.arguments)
        repeats = self.pipeline.repeats
        repeat_count = repeats.observe(
            tool_call.function.name, raw_arguments or tool_call.function.arguments
        )
        await self.emit_event("start", tool_call, arguments=raw_arguments)
        try:
            admitted = await self.pipeline.pre_execute(tool_call, started)
        except HookRewriteInvalid as exc:
            if exc.definition is not None:
                admitted = validation_error_result(
                    tool_call.id,
                    tool_call.function.name,
                    exc.definition,
                    exc.validation_error,
                    source="hook_rewrite",
                )
            else:
                admitted = error_result(
                    tool_call,
                    ToolExecutionStatus.INVALID_ARGUMENTS,
                    {
                        "error": "validation_error",
                        "message": "invalid arguments",
                        "source": "hook_rewrite",
                    },
                    metadata={"source": "hook_rewrite"},
                    started=started,
                )
        if isinstance(admitted, ToolResult):
            result = admitted
        else:
            outcome = await self.pipeline.execute(
                tool_call, admitted.definition, admitted.arguments, started
            )
            result = await self.pipeline.post_execute(
                tool_call, admitted.definition, admitted.arguments, outcome, started
            )
            result = merge_timeout_partial(result)
        # Interceptors verify envelope hashes; the reminder is appended after
        # they ran so it cannot invalidate an otherwise intact envelope.
        result = await self.after_tool_call(tool_call, result)
        result = repeats.apply(result, repeat_count)
        await self.emit_event("finish", tool_call, result=result)
        return result

    async def before_tool_call(
        self,
        tool_call: ChatCompletionMessageToolCall,
        definition: Any,
        arguments: Any,
    ) -> tuple[Any, PolicyDecision | None]:
        """Run before-tool reducers that may rewrite args or decide policy."""
        if self.bus is None:
            return arguments, None
        event = BeforeToolCall(
            tool_call_id=tool_call.id,
            tool_name=definition.name,
            arguments=arguments,
        )
        emitted = await self.bus.emit(event)
        if not isinstance(emitted, BeforeToolCall):
            return arguments, None
        rewritten = emitted.arguments
        if not isinstance(rewritten, definition.input_model):
            try:
                rewritten = definition.input_model.model_validate(rewritten)
            except ValidationError as exc:
                raise HookRewriteInvalid(exc, definition) from exc
        return rewritten, emitted.decision

    async def after_tool_call(
        self,
        tool_call: ChatCompletionMessageToolCall,
        result: ToolResult,
    ) -> ToolResult:
        """Run after-tool reducers before a result is taped."""
        if self.bus is None:
            return result
        event = AfterToolCall(
            tool_call_id=tool_call.id,
            tool_name=tool_call.function.name,
            result=result,
        )
        emitted = await self.bus.emit(event)
        if isinstance(emitted, AfterToolCall):
            return emitted.result
        return result

    async def emit_event(
        self,
        phase: Literal["start", "update", "finish"],
        tool_call: ChatCompletionMessageToolCall,
        *,
        arguments: dict | None = None,
        result: ToolResult | None = None,
    ) -> None:
        """Emit a tool event onto the bus; no-op if no bus is wired."""
        if self.bus is None:
            return
        event = ToolEvent(
            phase=phase,
            tool_call_id=tool_call.id,
            tool_name=tool_call.function.name,
            arguments=arguments,
            result=result,
        )
        await self.bus.emit(event)

    async def emit_update(
        self,
        tool_call: ChatCompletionMessageToolCall,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if self.bus is None:
            return
        event = ToolEvent(
            phase="update",
            tool_call_id=tool_call.id,
            tool_name=tool_call.function.name,
            update=ToolUpdate(content=content, metadata=metadata),
        )
        await self.bus.emit(event)

    async def policy_decision(
        self,
        tool_call: ChatCompletionMessageToolCall,
        definition: Any,
        arguments: Any,
    ) -> PolicyDecision:
        if self.policy is None:
            return PolicyDecision(allowed=True, reason="allowed")
        request = ToolPolicyRequest(
            tool_call_id=tool_call.id,
            tool_name=definition.name,
            permission=definition.permission,
            side_effect=definition.side_effect,
            arguments=arguments,
            workspace=self.config.workspace,
        )
        decision = self.policy(request)
        if inspect.isawaitable(decision):
            decision = await decision
        if decision.allowed and decision.metadata.get("approval_required") is True:
            allow_always = decision.metadata.get("allow_always", True) is not False
            approved = await self._approval_decision(
                tool_call, definition, arguments, allow_always=allow_always
            )
            if not approved.allowed:
                return approved
            # The mode or trust may have changed while the prompt was open.
            recheck = self.policy(request)
            if inspect.isawaitable(recheck):
                recheck = await recheck
            return approved if recheck.allowed and not recheck.fatal else recheck
        return decision

    async def _approval_decision(
        self,
        tool_call: ChatCompletionMessageToolCall,
        definition: Any,
        arguments: Any,
        *,
        allow_always: bool = True,
    ) -> PolicyDecision:
        """Ask the active front-end to approve a side-effecting tool call.

        One end-to-end deadline covers emit + wait: a missing or raising
        resolver denies immediately instead of blocking for the full timeout.
        """
        if self.bus is None:
            return PolicyDecision(allowed=False, reason=_NO_APPROVAL_HANDLER)
        options = [ApprovalOption("once", "Allow once", "allow_once")]
        if allow_always:
            options.append(ApprovalOption("always", "Allow always", "allow_always"))
        options.append(ApprovalOption("deny", "Deny", "reject_once"))
        request = ApprovalRequest(
            request_id=f"approval-{uuid4().hex}",
            tool_name=definition.name,
            tool_call_id=tool_call.id,
            side_effect=definition.side_effect.value,
            permission=definition.permission.value,
            arguments_summary=arguments_summary(arguments),
            timeout_seconds=self.config.approval_timeout_seconds,
            options=options,
        ).bind()
        approval = request
        try:
            async with asyncio.timeout(self.config.approval_timeout_seconds):
                emitted, handled = await self.bus.emit_tracked(request)
                if isinstance(emitted, ApprovalRequest):
                    approval = emitted
                if not handled:
                    approval.cancel()
                    return PolicyDecision(allowed=False, reason=_NO_APPROVAL_HANDLER)
                answer = await approval.wait()
        except TimeoutError:
            approval.cancel()
            return PolicyDecision(allowed=False, reason="approval timed out")
        except asyncio.CancelledError:
            approval.cancel()
            raise
        accepted = ("once", "always") if allow_always else ("once",)
        if answer in accepted:
            return PolicyDecision(allowed=True, reason=f"tool approved: {answer}")
        return PolicyDecision(allowed=False, reason="user denied tool call")

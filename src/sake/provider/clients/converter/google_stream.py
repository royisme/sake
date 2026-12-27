"""Google GenAI stream accumulation."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Callable
from types import SimpleNamespace
from typing import Any

from google.genai import types as gtypes

from sake.provider.clients.converter.stream_partial import StreamPartial
from sake.provider.exceptions import APIConnectionError, ErrorClass
from sake.provider.streaming import is_real_reason
from sake.provider.types.completion_response import CompletionResponse
from sake.provider.types.stream import StreamEvent


class GoogleStreamAccumulator:
    """Accumulate Google stream chunks into normalized stream events."""

    def __init__(self, convert_response: Callable[[Any], CompletionResponse]) -> None:
        self._convert_response = convert_response

    async def convert(self, vendor_stream: Any) -> AsyncIterator[StreamEvent]:
        """Yield normalized stream events for a Google async stream."""
        partial_state = StreamPartial()
        tool_call_acc = partial_state.tool_call_acc
        finish_reason: Any = None
        served_model: str | None = None
        usage_metadata: Any = None
        text_open = False
        text_content_index: int | None = None
        thinking_open = False
        thinking_content_index: int | None = None
        next_content_index = 0

        yield StreamEvent(type="stream_start", partial=partial_state.snapshot())

        async for chunk in vendor_stream:
            if served_model is None:
                served_model = getattr(chunk, "model_version", None) or None
            chunk_usage = getattr(chunk, "usage_metadata", None)
            if chunk_usage is not None:
                usage_metadata = chunk_usage
            if finish_reason is not None:
                continue
            feedback = getattr(chunk, "prompt_feedback", None)
            if is_real_reason(getattr(feedback, "block_reason", None)):
                finish_reason = gtypes.FinishReason.SAFETY
                continue
            candidates = getattr(chunk, "candidates", None) or []
            if not candidates:
                continue
            candidate = candidates[0]
            if is_real_reason(getattr(candidate, "finish_reason", None)):
                finish_reason = candidate.finish_reason

            parts = getattr(getattr(candidate, "content", None), "parts", None) or []
            for part in parts:
                text = getattr(part, "text", None)
                if text and getattr(part, "thought", False):
                    if text_open:
                        yield StreamEvent(
                            type="text_end",
                            partial=partial_state.snapshot(),
                            content_index=text_content_index,
                        )
                        text_open = False
                        text_content_index = None
                    async for event in self._on_thinking_part(
                        text,
                        partial_state,
                        thinking_open=thinking_open,
                        thinking_content_index=thinking_content_index,
                        next_content_index=next_content_index,
                    ):
                        yield event
                    if not thinking_open:
                        thinking_content_index = next_content_index
                        next_content_index += 1
                    thinking_open = True
                elif text:
                    if thinking_open:
                        yield StreamEvent(
                            type="thinking_end",
                            partial=partial_state.snapshot(),
                            content_index=thinking_content_index,
                        )
                        thinking_open = False
                        thinking_content_index = None
                    async for event in self._on_text_part(
                        text,
                        partial_state,
                        text_open=text_open,
                        text_content_index=text_content_index,
                        next_content_index=next_content_index,
                    ):
                        yield event
                    if not text_open:
                        text_content_index = next_content_index
                        next_content_index += 1
                    text_open = True

                function_call = getattr(part, "function_call", None)
                if function_call:
                    if text_open:
                        yield StreamEvent(
                            type="text_end",
                            partial=partial_state.snapshot(),
                            content_index=text_content_index,
                        )
                        text_open = False
                        text_content_index = None
                    if thinking_open:
                        yield StreamEvent(
                            type="thinking_end",
                            partial=partial_state.snapshot(),
                            content_index=thinking_content_index,
                        )
                        thinking_open = False
                        thinking_content_index = None

                    idx = len(tool_call_acc)
                    content_index = next_content_index
                    next_content_index += 1
                    async for event in self._on_function_call_part(
                        function_call,
                        idx,
                        content_index,
                        partial_state,
                    ):
                        yield event

        if finish_reason is None:
            raise APIConnectionError(
                "Google stream ended without finish_reason",
                error_class=ErrorClass.TRANSIENT,
            )

        final_partial = partial_state.snapshot()
        if text_open:
            yield StreamEvent(
                type="text_end",
                partial=final_partial,
                content_index=text_content_index,
            )
        if thinking_open:
            yield StreamEvent(
                type="thinking_end",
                partial=final_partial,
                content_index=thinking_content_index,
            )

        response = self._convert_response(
            SimpleNamespace(
                candidates=[
                    SimpleNamespace(
                        content=SimpleNamespace(
                            parts=self._stream_response_parts(partial_state)
                        ),
                        finish_reason=finish_reason,
                    )
                ],
                usage_metadata=usage_metadata,
                model_version=served_model,
            )
        )
        yield StreamEvent(
            type="done",
            response=response,
            partial=response.choices[0].message,
        )

    async def _on_text_part(
        self,
        text: str,
        partial_state: StreamPartial,
        *,
        text_open: bool,
        text_content_index: int | None,
        next_content_index: int,
    ) -> AsyncIterator[StreamEvent]:
        partial_state.append_text(text)
        partial = partial_state.snapshot()
        content_index = text_content_index if text_open else next_content_index
        if not text_open:
            yield StreamEvent(
                type="text_start",
                partial=partial,
                content_index=content_index,
            )
        yield StreamEvent(
            type="text_delta",
            delta=text,
            partial=partial,
            content_index=content_index,
        )
        yield StreamEvent(
            type="text",
            delta=text,
            partial=partial,
            content_index=content_index,
        )

    async def _on_thinking_part(
        self,
        text: str,
        partial_state: StreamPartial,
        *,
        thinking_open: bool,
        thinking_content_index: int | None,
        next_content_index: int,
    ) -> AsyncIterator[StreamEvent]:
        partial_state.append_reasoning(text)
        partial = partial_state.snapshot()
        content_index = thinking_content_index if thinking_open else next_content_index
        if not thinking_open:
            yield StreamEvent(
                type="thinking_start",
                partial=partial,
                content_index=content_index,
            )
        yield StreamEvent(
            type="thinking_delta",
            delta=text,
            partial=partial,
            content_index=content_index,
        )
        yield StreamEvent(
            type="reasoning",
            delta=text,
            partial=partial,
            content_index=content_index,
        )

    async def _on_function_call_part(
        self,
        function_call: Any,
        idx: int,
        content_index: int,
        partial_state: StreamPartial,
    ) -> AsyncIterator[StreamEvent]:
        args = dict(function_call.args) if function_call.args else {}
        arguments = json.dumps(args)
        tool_call_id = f"call_{function_call.name}_{idx}"
        partial_state.append_tool_call(idx, id=tool_call_id, name=function_call.name)
        partial_state.append_tool_call_args(idx, arguments)
        partial = partial_state.snapshot()
        yield StreamEvent(
            type="tool_call_start",
            partial=partial,
            content_index=content_index,
            tool_call_id=tool_call_id,
            tool_call_index=idx,
            tool_name=function_call.name,
        )
        yield StreamEvent(
            type="tool_call_delta",
            delta=arguments,
            partial=partial,
            content_index=content_index,
            tool_call_id=tool_call_id,
            tool_call_index=idx,
            tool_name=function_call.name,
        )
        yield StreamEvent(
            type="tool_call_end",
            partial=partial,
            content_index=content_index,
            tool_call_id=tool_call_id,
            tool_call_index=idx,
            tool_name=function_call.name,
        )

    @staticmethod
    def _stream_response_parts(partial_state: StreamPartial) -> list[Any]:
        parts: list[Any] = []
        if partial_state.reasoning_parts:
            parts.append(
                SimpleNamespace(
                    text="".join(partial_state.reasoning_parts),
                    thought=True,
                    function_call=None,
                )
            )
        if partial_state.text_parts:
            parts.append(
                SimpleNamespace(
                    text="".join(partial_state.text_parts),
                    thought=False,
                    function_call=None,
                )
            )
        for idx in sorted(partial_state.tool_call_acc):
            acc = partial_state.tool_call_acc[idx]
            parts.append(
                SimpleNamespace(
                    text=None,
                    function_call=SimpleNamespace(
                        id=acc["id"],
                        name=acc["name"],
                        args=json.loads(acc["args"]) if acc["args"] else {},
                    ),
                )
            )
        return parts

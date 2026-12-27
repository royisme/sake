"""Anthropic SSE stream accumulation."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Callable
from types import SimpleNamespace
from typing import Any, Literal, cast

from sake.provider.clients.converter.anthropic_blocks import (
    AnthropicBlock,
    AnthropicStopReason,
)
from sake.provider.clients.converter.stream_partial import (
    assistant_snapshot,
    tool_calls_from_acc,
)
from sake.provider.exceptions import APIConnectionError, ErrorClass
from sake.provider.types.completion_response import CompletionResponse
from sake.provider.types.message import Message, ReasoningBlock
from sake.provider.types.stream import StreamEvent

_DELTA_BLOCK_TYPES: dict[str, AnthropicBlock] = {
    "text_delta": AnthropicBlock.TEXT,
    "thinking_delta": AnthropicBlock.THINKING,
    "signature_delta": AnthropicBlock.THINKING,
}


def _new_block(block_type: str) -> dict[str, Any]:
    """Accumulator for one SSE content block, keyed by its index."""
    return {
        "type": block_type,
        "text": "",
        "thinking": "",
        "signature": None,
        "data": "",
        "id": "",
        "name": "",
        "args": "",
    }


class AnthropicStreamAccumulator:
    """Accumulate Anthropic SSE chunks into normalized stream events."""

    def __init__(
        self,
        convert_response: Callable[[Any], CompletionResponse],
        *,
        tool_type_function: str,
    ) -> None:
        self._convert_response = convert_response
        self._tool_type_function: Literal["function"] = cast(
            Literal["function"],
            tool_type_function,
        )

    async def convert(self, vendor_stream: Any) -> AsyncIterator[StreamEvent]:
        """Yield normalized stream events for an Anthropic raw SSE stream."""
        block_meta: dict[int, dict[str, Any]] = {}
        stop_reason: str | None = None
        saw_message_stop = False
        served_model: str | None = None
        output_tokens: int | None = None
        input_tokens: int | None = None
        cached_tokens: int | None = None
        write_tokens: int | None = None

        yield StreamEvent(type="stream_start", partial=self._snapshot(block_meta))

        async for event in vendor_stream:
            event_type = event.type
            terminal = saw_message_stop or bool(stop_reason)
            if terminal and event_type != "message_delta":
                continue

            if event_type == "message_start":
                if served_model is None and hasattr(event, "message"):
                    served_model = getattr(event.message, "model", None) or None
                if hasattr(event, "message") and hasattr(event.message, "usage"):
                    start_usage = event.message.usage
                    input_tokens = getattr(start_usage, "input_tokens", None)
                    cached_tokens = getattr(
                        start_usage, "cache_read_input_tokens", None
                    )
                    write_tokens = getattr(
                        start_usage, "cache_creation_input_tokens", None
                    )

            elif event_type == "content_block_start":
                async for stream_event in self._on_content_block_start(
                    event, block_meta
                ):
                    yield stream_event

            elif event_type == "content_block_delta":
                async for stream_event in self._on_content_block_delta(
                    event, block_meta
                ):
                    yield stream_event

            elif event_type == "content_block_stop":
                async for stream_event in self._on_content_block_stop(
                    event, block_meta
                ):
                    yield stream_event

            elif event_type == "message_delta":
                if not terminal:
                    stop_reason = getattr(event.delta, "stop_reason", None)
                delta_usage = getattr(event, "usage", None)
                if delta_usage is not None:
                    # Refresh cumulative counters only when the delta
                    # actually carries them; message_start values stand.
                    if getattr(delta_usage, "output_tokens", None) is not None:
                        output_tokens = delta_usage.output_tokens
                    if getattr(delta_usage, "input_tokens", None) is not None:
                        input_tokens = delta_usage.input_tokens
                    if (
                        getattr(delta_usage, "cache_read_input_tokens", None)
                        is not None
                    ):
                        cached_tokens = delta_usage.cache_read_input_tokens
                    if (
                        getattr(delta_usage, "cache_creation_input_tokens", None)
                        is not None
                    ):
                        write_tokens = delta_usage.cache_creation_input_tokens

            elif event_type == "message_stop":
                saw_message_stop = True

        if not saw_message_stop and not stop_reason:
            raise APIConnectionError(
                "Anthropic stream ended without terminal stop marker",
                error_class=ErrorClass.TRANSIENT,
            )

        response = self._convert_response(
            self._assembled_response(
                block_meta=block_meta,
                stop_reason=stop_reason,
                output_tokens=output_tokens,
                input_tokens=input_tokens,
                cached_tokens=cached_tokens,
                write_tokens=write_tokens,
                served_model=served_model,
            )
        )
        yield StreamEvent(
            type="done",
            response=response,
            partial=response.choices[0].message,
        )

    async def _on_content_block_start(
        self,
        event: Any,
        block_meta: dict[int, dict[str, Any]],
    ) -> AsyncIterator[StreamEvent]:
        idx = event.index
        block = event.content_block
        block_type = block.type
        meta = block_meta[idx] = _new_block(block_type)

        if block_type == AnthropicBlock.TOOL_USE:
            meta["id"] = getattr(block, "id", "")
            meta["name"] = getattr(block, "name", "")
            yield StreamEvent(
                type="tool_call_start",
                partial=self._snapshot(block_meta),
                content_index=idx,
                tool_call_id=meta["id"] or None,
                tool_call_index=idx,
                tool_name=meta["name"] or None,
            )
            return

        if block_type == AnthropicBlock.REDACTED_THINKING:
            data = getattr(block, "data", None)
            if data:
                meta["data"] += data
            return

        partial = self._snapshot(block_meta)
        if block_type == AnthropicBlock.TEXT:
            yield StreamEvent(type="text_start", partial=partial, content_index=idx)
        elif block_type == AnthropicBlock.THINKING:
            yield StreamEvent(type="thinking_start", partial=partial, content_index=idx)

    async def _on_content_block_delta(
        self,
        event: Any,
        block_meta: dict[int, dict[str, Any]],
    ) -> AsyncIterator[StreamEvent]:
        idx = event.index
        delta = event.delta
        delta_type = delta.type

        meta = block_meta.get(idx)
        if meta is None:
            block_type = _DELTA_BLOCK_TYPES.get(delta_type)
            if block_type is None:
                return
            meta = block_meta[idx] = _new_block(block_type)

        if delta_type == "text_delta":
            meta["text"] += delta.text
            partial = self._snapshot(block_meta)
            yield StreamEvent(
                type="text_delta",
                delta=delta.text,
                partial=partial,
                content_index=idx,
            )
            yield StreamEvent(
                type="text",
                delta=delta.text,
                partial=partial,
                content_index=idx,
            )

        elif delta_type == "thinking_delta":
            meta["thinking"] += delta.thinking
            partial = self._snapshot(block_meta)
            yield StreamEvent(
                type="thinking_delta",
                delta=delta.thinking,
                partial=partial,
                content_index=idx,
            )
            yield StreamEvent(
                type="reasoning",
                delta=delta.thinking,
                partial=partial,
                content_index=idx,
            )

        elif delta_type == "input_json_delta":
            meta["args"] += delta.partial_json
            yield StreamEvent(
                type="tool_call_delta",
                delta=delta.partial_json,
                partial=self._snapshot(block_meta),
                content_index=idx,
                tool_call_id=meta["id"] or None,
                tool_call_index=idx,
                tool_name=meta["name"] or None,
            )

        elif delta_type == "signature_delta":
            meta["signature"] = delta.signature

    async def _on_content_block_stop(
        self,
        event: Any,
        block_meta: dict[int, dict[str, Any]],
    ) -> AsyncIterator[StreamEvent]:
        idx = event.index
        meta = block_meta.get(idx)
        if meta is None:
            return
        partial = self._snapshot(block_meta)
        block_type = meta["type"]
        if block_type == AnthropicBlock.TEXT:
            yield StreamEvent(type="text_end", partial=partial, content_index=idx)
        elif block_type == AnthropicBlock.THINKING:
            yield StreamEvent(type="thinking_end", partial=partial, content_index=idx)
        elif block_type == AnthropicBlock.TOOL_USE:
            yield StreamEvent(
                type="tool_call_end",
                partial=partial,
                content_index=idx,
                tool_call_id=meta["id"] or None,
                tool_call_index=idx,
                tool_name=meta["name"] or None,
            )

    def _snapshot(self, block_meta: dict[int, dict[str, Any]]) -> Message:
        """Assistant message for the blocks accumulated so far, in SSE order.

        Each thinking block keeps its own text and signature; the flat
        ``reasoning_*`` fields stay populated for consumers that read them.
        """
        ordered = [block_meta[i] for i in sorted(block_meta)]
        reasoning_blocks: list[ReasoningBlock] = []
        for meta in ordered:
            if meta["type"] == AnthropicBlock.THINKING and (
                meta["thinking"] or meta["signature"]
            ):
                reasoning_blocks.append(
                    ReasoningBlock(
                        thinking=meta["thinking"],
                        signature=meta["signature"],
                    )
                )
            elif meta["type"] == AnthropicBlock.REDACTED_THINKING and meta["data"]:
                reasoning_blocks.append(ReasoningBlock(redacted_data=meta["data"]))

        signatures = [block.signature for block in reasoning_blocks if block.signature]
        tool_acc = {
            idx: block_meta[idx]
            for idx in sorted(block_meta)
            if block_meta[idx]["type"] == AnthropicBlock.TOOL_USE
        }
        return assistant_snapshot(
            text="".join(
                meta["text"] for meta in ordered if meta["type"] == AnthropicBlock.TEXT
            )
            or None,
            tool_calls=(
                tool_calls_from_acc(tool_acc, tool_type=self._tool_type_function)
                if tool_acc
                else None
            ),
            reasoning_content="".join(
                block.thinking or "" for block in reasoning_blocks
            )
            or None,
            reasoning_signature=signatures[-1] if signatures else None,
            redacted_reasoning="".join(
                block.redacted_data or "" for block in reasoning_blocks
            )
            or None,
            reasoning_blocks=reasoning_blocks or None,
        )

    def _assembled_response(
        self,
        *,
        block_meta: dict[int, dict[str, Any]],
        stop_reason: str | None,
        output_tokens: int | None,
        input_tokens: int | None,
        cached_tokens: int | None,
        write_tokens: int | None = None,
        served_model: str | None = None,
    ) -> Any:
        content_blocks: list[Any] = []
        for idx in sorted(block_meta):
            meta = block_meta[idx]
            block_type = meta["type"]
            if block_type == AnthropicBlock.TEXT:
                if meta["text"]:
                    content_blocks.append(
                        SimpleNamespace(type=block_type, text=meta["text"])
                    )
            elif block_type == AnthropicBlock.THINKING:
                if meta["thinking"] or meta["signature"]:
                    content_blocks.append(
                        SimpleNamespace(
                            type=block_type,
                            thinking=meta["thinking"],
                            signature=meta["signature"],
                        )
                    )
            elif block_type == AnthropicBlock.REDACTED_THINKING:
                if meta["data"]:
                    content_blocks.append(
                        SimpleNamespace(type=block_type, data=meta["data"])
                    )
            elif block_type == AnthropicBlock.TOOL_USE:
                try:
                    parsed_input: Any = json.loads(meta["args"]) if meta["args"] else {}
                except json.JSONDecodeError:
                    parsed_input = meta["args"]
                content_blocks.append(
                    SimpleNamespace(
                        type=block_type,
                        id=meta["id"],
                        name=meta["name"],
                        input=parsed_input,
                    )
                )

        return SimpleNamespace(
            model=served_model,
            stop_reason=stop_reason or AnthropicStopReason.END_TURN,
            content=content_blocks,
            usage=SimpleNamespace(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cache_read_input_tokens=cached_tokens,
                cache_creation_input_tokens=write_tokens,
            ),
        )

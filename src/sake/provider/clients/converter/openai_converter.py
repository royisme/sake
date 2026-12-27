"""Base message converter for OpenAI-compliant providers."""

from collections.abc import AsyncIterator, Mapping
from typing import Any, ClassVar

from sake.provider.clients.converter.base import BaseMessageConverter
from sake.provider.clients.converter.media_parts import openai_chat_content
from sake.provider.clients.converter.stream_partial import StreamPartial
from sake.provider.clients.converter.transform import (
    TransformPolicy,
    has_meaningful_text,
    transform_messages,
)
from sake.provider.exceptions import APIConnectionError, ErrorClass
from sake.provider.types.completion_response import (
    Choice,
    CompletionResponse,
    FinishReason,
)
from sake.provider.types.enums import Role
from sake.provider.types.message import (
    ChatCompletionMessageToolCall,
    CompletionUsage,
    Function,
    Message,
    MessageInput,
)
from sake.provider.types.stream import StreamEvent


class OpenAICompliantMessageConverter(BaseMessageConverter):
    """Converter for providers that already speak the OpenAI message format.

    Since the framework's own message shape *is* OpenAI's, request conversion is
    almost a pass-through — it normalizes ``MessageInput`` to typed ``Message``
    objects and then serializes each to the plain dict the SDK accepts.
    """

    def convert_request(self, messages: list[MessageInput]) -> list[dict[str, Any]]:
        """Convert messages to OpenAI-compatible dicts without mutating the input."""
        transformed = transform_messages(
            self._normalize(messages),
            TransformPolicy(
                protocol="openai_chat",
                repair_tool_pairing=True,
            ),
        )
        serialized: list[dict[str, Any]] = []
        pending_tool_images = []
        for msg in transformed:
            if msg.role != Role.TOOL and pending_tool_images:
                # Emit tool images after the contiguous tool-result block so
                # assistant(tool_calls) -> tool... adjacency stays valid.
                serialized.append(
                    {
                        "role": Role.USER.value,
                        "content": openai_chat_content(
                            "Attached image(s) from tool result:",
                            pending_tool_images,
                        ),
                    }
                )
                pending_tool_images = []
            wire = _serialize_openai_message(msg)
            if wire is not None:
                serialized.append(wire)
            if msg.role == Role.TOOL and msg.images:
                pending_tool_images.extend(msg.images)
        if pending_tool_images:
            serialized.append(
                {
                    "role": Role.USER.value,
                    "content": openai_chat_content(
                        "Attached image(s) from tool result:",
                        pending_tool_images,
                    ),
                }
            )
        return serialized

    def convert_response(self, response: Any) -> CompletionResponse:
        """Normalize an OpenAI-style response dict to the framework format."""
        choice = response["choices"][0]
        message = choice["message"]

        usage_data = response.get("usage")
        served_model = response.get("model") if isinstance(response, dict) else None
        return CompletionResponse(
            choices=[
                Choice(
                    finish_reason=self._get_finish_reason(choice.get("finish_reason")),
                    message=self._build_message(message),
                )
            ],
            usage=self.get_completion_usage(usage_data) if usage_data else None,
            served_model=served_model or None,
        )

    def _build_message(self, message: dict[str, Any]) -> Message:
        tool_calls = None
        if message.get("tool_calls"):
            tool_calls = [
                ChatCompletionMessageToolCall(
                    id=tool_call.get("id"),
                    type=self.TOOL_TYPE_FUNCTION,
                    function=Function(**tool_call["function"]),
                )
                for tool_call in message["tool_calls"]
            ]

        return Message(
            role=message.get("role", Role.ASSISTANT),
            content=message.get("content"),
            reasoning_content=_extract_reasoning_text(message),
            refusal=message.get("refusal"),
            tool_calls=tool_calls,
        )

    def _get_finish_reason(self, finish_reason: str | None) -> FinishReason | None:
        """Map OpenAI finish reasons explicitly."""
        if finish_reason is None:
            return None
        return self.FINISH_REASON_MAPPING.get(finish_reason, FinishReason.ERROR)

    def get_completion_usage(self, usage_data: dict[str, Any]) -> CompletionUsage:
        """Get the usage statistics from a usage data dictionary."""
        return CompletionUsage(
            completion_tokens=usage_data.get("completion_tokens"),
            prompt_tokens=usage_data.get("prompt_tokens"),
            total_tokens=usage_data.get("total_tokens"),
            prompt_tokens_details=usage_data.get("prompt_tokens_details"),
            completion_tokens_details=usage_data.get("completion_tokens_details"),
        )

    async def convert_stream(self, vendor_stream: Any) -> AsyncIterator[StreamEvent]:
        """Accumulate an OpenAI async chunk stream into normalized StreamEvents.

        Yields ``text`` / ``reasoning`` delta events as they arrive, then a
        single terminal ``done`` event with the fully assembled
        :class:`~sake.provider.types.completion_response.CompletionResponse`.
        Tool-call argument fragments are accumulated per ``index`` so the
        ``done`` response always carries complete, valid JSON arguments.

        Args:
            vendor_stream: An ``AsyncStream[ChatCompletionChunk]`` (or any
                async-iterable of OpenAI-style chunk objects).

        Yields:
            :class:`StreamEvent` objects in arrival order, ending with one
            ``done`` event.
        """
        # Accumulator — the text/reasoning/tool-call state + snapshot rebuild
        # live in StreamPartial (shared across the OpenAI-shaped converters).
        partial_state = StreamPartial()
        tool_call_acc = partial_state.tool_call_acc
        started_tool_calls: set[int] = set()
        finish_reason: str | None = None
        served_model: str | None = None
        usage_data: dict[str, Any] | None = None
        text_open = False
        reasoning_open = False
        next_content_index = 0
        text_content_index: int | None = None
        reasoning_content_index: int | None = None
        tool_call_content_indexes: dict[int, int] = {}

        yield StreamEvent(
            type="stream_start",
            partial=partial_state.snapshot(),
        )

        async for chunk in vendor_stream:
            if served_model is None:
                served_model = getattr(chunk, "model", None) or None
            # Each chunk may carry usage (stream_options={"include_usage": True})
            if hasattr(chunk, "usage") and chunk.usage is not None:
                usage_data = (
                    chunk.usage.model_dump(mode="json")
                    if hasattr(chunk.usage, "model_dump")
                    else chunk.usage
                )

            if finish_reason or not chunk.choices:
                continue

            choice = chunk.choices[0]

            if choice.finish_reason:
                finish_reason = choice.finish_reason

            delta = choice.delta

            # Text delta
            if delta.content:
                partial_state.append_text(delta.content)
                partial = partial_state.snapshot()
                if not text_open:
                    text_open = True
                    text_content_index = next_content_index
                    next_content_index += 1
                    yield StreamEvent(
                        type="text_start",
                        partial=partial,
                        content_index=text_content_index,
                    )
                yield StreamEvent(
                    type="text_delta",
                    delta=delta.content,
                    partial=partial,
                    content_index=text_content_index,
                )
                yield StreamEvent(
                    type="text",
                    delta=delta.content,
                    partial=partial,
                    content_index=text_content_index,
                )

            reasoning_delta = _extract_reasoning_text(delta)
            if reasoning_delta:
                partial_state.append_reasoning(reasoning_delta)
                partial = partial_state.snapshot()
                if not reasoning_open:
                    reasoning_open = True
                    reasoning_content_index = next_content_index
                    next_content_index += 1
                    yield StreamEvent(
                        type="thinking_start",
                        partial=partial,
                        content_index=reasoning_content_index,
                    )
                yield StreamEvent(
                    type="thinking_delta",
                    delta=reasoning_delta,
                    partial=partial,
                    content_index=reasoning_content_index,
                )
                yield StreamEvent(
                    type="reasoning",
                    delta=reasoning_delta,
                    partial=partial,
                    content_index=reasoning_content_index,
                )

            # Tool-call deltas — accumulate per index
            if delta.tool_calls:
                for tc_delta in delta.tool_calls:
                    # Some gateways omit ``index`` for a single tool call. Default
                    # it so the accumulator's key set stays homogeneous: mixed
                    # int/None keys would make ``sorted`` raise downstream.
                    idx = getattr(tc_delta, "index", None)
                    if idx is None:
                        idx = 0
                    is_new = idx not in tool_call_acc
                    if is_new:
                        tool_call_acc[idx] = {"id": "", "name": "", "args": ""}
                    acc = tool_call_acc[idx]
                    # id/name identify the call, they do not stream in fragments:
                    # a gateway that repeats them on every chunk must not turn
                    # "read" into "readread". Only ``arguments`` accumulates.
                    id_delta = getattr(tc_delta, "id", None)
                    if id_delta:
                        acc["id"] = id_delta
                    args_delta: str | None = None
                    function = getattr(tc_delta, "function", None)
                    if function is not None:
                        name_delta = getattr(function, "name", None)
                        if name_delta:
                            acc["name"] = name_delta
                        args_delta = getattr(function, "arguments", None)
                        if args_delta:
                            acc["args"] += args_delta
                    partial = partial_state.snapshot()
                    if is_new:
                        started_tool_calls.add(idx)
                        tool_call_content_indexes[idx] = next_content_index
                        next_content_index += 1
                        yield StreamEvent(
                            type="tool_call_start",
                            partial=partial,
                            content_index=tool_call_content_indexes[idx],
                            tool_call_id=acc["id"] or None,
                            tool_call_index=idx,
                            tool_name=acc["name"] or None,
                        )
                    if args_delta:
                        yield StreamEvent(
                            type="tool_call_delta",
                            delta=args_delta,
                            partial=partial,
                            content_index=tool_call_content_indexes[idx],
                            tool_call_id=acc["id"] or None,
                            tool_call_index=idx,
                            tool_name=acc["name"] or None,
                        )

        if finish_reason is None:
            raise APIConnectionError(
                "OpenAI stream ended without finish_reason",
                error_class=ErrorClass.TRANSIENT,
            )

        final_partial = partial_state.snapshot()
        if text_open:
            yield StreamEvent(
                type="text_end",
                partial=final_partial,
                content_index=text_content_index,
            )
        if reasoning_open:
            yield StreamEvent(
                type="thinking_end",
                partial=final_partial,
                content_index=reasoning_content_index,
            )
        for idx in sorted(started_tool_calls):
            acc = tool_call_acc[idx]
            yield StreamEvent(
                type="tool_call_end",
                partial=final_partial,
                content_index=tool_call_content_indexes[idx],
                tool_call_id=acc["id"] or None,
                tool_call_index=idx,
                tool_name=acc["name"] or None,
            )

        # Assemble the final response via the existing non-streaming path (DRY).
        tool_calls_list: list[dict[str, Any]] | None = None
        if tool_call_acc:
            tool_calls_list = [
                {
                    "id": acc["id"],
                    "type": self.TOOL_TYPE_FUNCTION,
                    "function": {"name": acc["name"], "arguments": acc["args"]},
                }
                for acc in (tool_call_acc[i] for i in sorted(tool_call_acc))
            ]

        assembled_response: dict[str, Any] = {
            "choices": [
                {
                    "finish_reason": finish_reason,
                    "message": {
                        "role": Role.ASSISTANT,
                        "content": (
                            "".join(partial_state.text_parts)
                            if partial_state.text_parts
                            else None
                        ),
                        "reasoning_content": (
                            "".join(partial_state.reasoning_parts)
                            if partial_state.reasoning_parts
                            else None
                        ),
                        "tool_calls": tool_calls_list,
                    },
                }
            ],
        }
        if served_model:
            assembled_response["model"] = served_model
        if usage_data is not None:
            assembled_response["usage"] = usage_data

        response = self.convert_response(assembled_response)
        yield StreamEvent(
            type="done",
            response=response,
            partial=response.choices[0].message,
        )

    FINISH_REASON_MAPPING: ClassVar[dict[str, FinishReason]] = {
        "stop": FinishReason.STOP,
        "tool_calls": FinishReason.TOOL_CALLS,
        "length": FinishReason.LENGTH,
        "content_filter": FinishReason.CONTENT_FILTER,
    }


_REASONING_FIELDS: tuple[str, ...] = (
    "reasoning_content",
    "reasoning",
    "reasoning_text",
)


def _extract_reasoning_text(obj: Any) -> str | None:
    if obj is None:
        return None
    is_mapping = isinstance(obj, Mapping)
    model_extra = None if is_mapping else getattr(obj, "model_extra", None)
    extra_map = model_extra if isinstance(model_extra, Mapping) else None
    for field in _REASONING_FIELDS:
        value = obj.get(field) if is_mapping else getattr(obj, field, None)
        if isinstance(value, str) and value != "":
            return value
        if extra_map is not None:
            extra_value = extra_map.get(field)
            if isinstance(extra_value, str) and extra_value != "":
                return extra_value
    return None


def _serialize_openai_message(msg: Message) -> dict[str, Any] | None:
    if msg.role == Role.SYSTEM:
        if not has_meaningful_text(msg.content):
            return None
        return {"role": Role.SYSTEM.value, "content": msg.content}

    if msg.role == Role.USER:
        if msg.images:
            return {
                "role": Role.USER.value,
                "content": openai_chat_content(msg.content, msg.images),
            }
        if msg.content is None:
            return None
        return {"role": Role.USER.value, "content": msg.content}

    if msg.role == Role.TOOL:
        payload: dict[str, Any] = {
            "role": Role.TOOL.value,
            "content": msg.content if msg.content is not None else "",
        }
        if msg.tool_call_id is not None:
            payload["tool_call_id"] = msg.tool_call_id
        return payload

    if msg.role == Role.ASSISTANT:
        payload = {"role": Role.ASSISTANT.value}
        if msg.content is not None:
            payload["content"] = msg.content
        if msg.reasoning_content is not None:
            payload["reasoning_content"] = msg.reasoning_content
        if msg.refusal is not None:
            payload["refusal"] = msg.refusal
        if msg.tool_calls is not None:
            payload["tool_calls"] = [
                tc.model_dump(mode="json", exclude_none=True) for tc in msg.tool_calls
            ]
        return payload

    return None

"""Streaming conversion for OpenAI Responses."""

from collections.abc import AsyncIterator, Callable
from typing import Any

from sake.provider.clients.converter.openai_responses_items import (
    ToolCallAccumulator,
    completion_response_from_stream_parts,
    get_response_field,
    incomplete_finish,
    stream_partial_message,
)
from sake.provider.exceptions import (
    APIConnectionError,
    APIStatusError,
    ErrorClass,
    classify_vendor_error,
)
from sake.provider.types.completion_response import CompletionResponse
from sake.provider.types.stream import StreamEvent


class OpenAIResponsesStreamAccumulator:
    """Accumulate Responses stream item deltas into normalized events."""

    def __init__(
        self,
        convert_response: Callable[[Any], CompletionResponse],
        *,
        tool_type_function: str,
    ) -> None:
        self._convert_response = convert_response
        self._tool_type_function = tool_type_function

    async def convert(self, vendor_stream: Any) -> AsyncIterator[StreamEvent]:
        """Convert Responses streaming events to normalized StreamEvents."""
        text_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_call_acc: ToolCallAccumulator = {}
        content_indexes: dict[int, int] = {}
        next_content_index = 0
        served_model: str | None = None

        yield StreamEvent(
            type="stream_start",
            partial=self._partial(text_parts, reasoning_parts, tool_call_acc),
        )

        async for event in vendor_stream:
            if served_model is None:
                served_model = (
                    get_response_field(get_response_field(event, "response"), "model")
                    or None
                )
            event_type = get_response_field(event, "type")
            output_index = get_response_field(event, "output_index")

            if event_type == "response.output_item.added":
                if output_index is None:
                    continue
                content_indexes[output_index] = next_content_index
                next_content_index += 1
                item = get_response_field(event, "item")
                item_type = get_response_field(item, "type")
                partial = self._partial(text_parts, reasoning_parts, tool_call_acc)
                if item_type == "message":
                    yield StreamEvent(
                        type="text_start",
                        partial=partial,
                        content_index=content_indexes[output_index],
                    )
                elif item_type == "reasoning":
                    yield StreamEvent(
                        type="thinking_start",
                        partial=partial,
                        content_index=content_indexes[output_index],
                    )
                elif item_type == "function_call":
                    tool_call_acc[output_index] = {
                        "id": get_response_field(item, "call_id")
                        or get_response_field(item, "id")
                        or "",
                        "name": get_response_field(item, "name", "") or "",
                        "args": get_response_field(item, "arguments", "") or "",
                    }
                    yield StreamEvent(
                        type="tool_call_start",
                        partial=self._partial(
                            text_parts,
                            reasoning_parts,
                            tool_call_acc,
                        ),
                        content_index=content_indexes[output_index],
                        tool_call_id=tool_call_acc[output_index]["id"] or None,
                        tool_call_index=output_index,
                        tool_name=tool_call_acc[output_index]["name"] or None,
                    )

            elif event_type == "response.output_text.delta":
                if output_index is None:
                    continue
                delta = get_response_field(event, "delta", "") or ""
                text_parts.append(delta)
                partial = self._partial(text_parts, reasoning_parts, tool_call_acc)
                yield StreamEvent(
                    type="text_delta",
                    delta=delta,
                    partial=partial,
                    content_index=content_indexes.get(output_index),
                )
                yield StreamEvent(
                    type="text",
                    delta=delta,
                    partial=partial,
                    content_index=content_indexes.get(output_index),
                )

            elif event_type == "response.reasoning_summary_text.delta":
                if output_index is None:
                    continue
                delta = get_response_field(event, "delta", "") or ""
                reasoning_parts.append(delta)
                partial = self._partial(text_parts, reasoning_parts, tool_call_acc)
                yield StreamEvent(
                    type="thinking_delta",
                    delta=delta,
                    partial=partial,
                    content_index=content_indexes.get(output_index),
                )
                yield StreamEvent(
                    type="reasoning",
                    delta=delta,
                    partial=partial,
                    content_index=content_indexes.get(output_index),
                )

            elif event_type == "response.function_call_arguments.delta":
                if output_index is None:
                    continue
                acc = tool_call_acc.setdefault(
                    output_index,
                    {"id": "", "name": "", "args": ""},
                )
                delta = get_response_field(event, "delta", "") or ""
                acc["args"] += delta
                yield StreamEvent(
                    type="tool_call_delta",
                    delta=delta,
                    partial=self._partial(text_parts, reasoning_parts, tool_call_acc),
                    content_index=content_indexes.get(output_index),
                    tool_call_id=acc["id"] or None,
                    tool_call_index=output_index,
                    tool_name=acc["name"] or None,
                )

            elif event_type == "response.output_item.done":
                if output_index is None:
                    continue
                item = get_response_field(event, "item")
                item_type = get_response_field(item, "type")
                partial = self._partial(text_parts, reasoning_parts, tool_call_acc)
                if item_type == "message":
                    yield StreamEvent(
                        type="text_end",
                        partial=partial,
                        content_index=content_indexes.get(output_index),
                    )
                elif item_type == "reasoning":
                    yield StreamEvent(
                        type="thinking_end",
                        partial=partial,
                        content_index=content_indexes.get(output_index),
                    )
                elif item_type == "function_call":
                    acc = tool_call_acc.setdefault(
                        output_index,
                        {"id": "", "name": "", "args": ""},
                    )
                    acc["id"] = (
                        get_response_field(item, "call_id")
                        or get_response_field(item, "id")
                        or acc["id"]
                    )
                    acc["name"] = get_response_field(item, "name", "") or acc["name"]
                    acc["args"] = (
                        get_response_field(item, "arguments", "") or acc["args"]
                    )
                    yield StreamEvent(
                        type="tool_call_end",
                        partial=self._partial(
                            text_parts,
                            reasoning_parts,
                            tool_call_acc,
                        ),
                        content_index=content_indexes.get(output_index),
                        tool_call_id=acc["id"] or None,
                        tool_call_index=output_index,
                        tool_name=acc["name"] or None,
                    )

            elif event_type in {"response.failed", "error"}:
                # Terminal failure: a normalized error reaches the caller as an
                # ``error`` stream event instead of a fabricated successful done.
                message = _failure_message(event)
                raise APIStatusError(
                    message,
                    error_class=classify_vendor_error(message, *_failure_codes(event)),
                )

            elif event_type == "response.incomplete":
                response = get_response_field(event, "response")
                if response is not None:
                    done_response = self._convert_response(response)
                    if done_response.served_model is None and served_model:
                        done_response.served_model = served_model
                else:
                    done_response = completion_response_from_stream_parts(
                        text_parts,
                        reasoning_parts,
                        tool_call_acc,
                        tool_type_function=self._tool_type_function,
                        served_model=served_model,
                    )
                choice = done_response.choices[0]
                choice.finish_reason, choice.finish_reason_detail = incomplete_finish(
                    response
                )
                yield StreamEvent(
                    type="done",
                    response=done_response,
                    partial=done_response.choices[0].message,
                )
                return

            elif event_type == "response.completed":
                done_response = self._convert_response(
                    get_response_field(event, "response")
                )
                if done_response.served_model is None and served_model:
                    done_response.served_model = served_model
                yield StreamEvent(
                    type="done",
                    response=done_response,
                    partial=done_response.choices[0].message,
                )
                return

        raise APIConnectionError(
            "OpenAI Responses stream ended without terminal response event",
            error_class=ErrorClass.TRANSIENT,
        )

    def _partial(
        self,
        text_parts: list[str],
        reasoning_parts: list[str],
        tool_call_acc: ToolCallAccumulator,
    ):
        return stream_partial_message(
            text_parts,
            reasoning_parts,
            tool_call_acc,
            tool_type_function=self._tool_type_function,
        )


def _failure_error(event: Any) -> Any:
    response = get_response_field(event, "response")
    error = get_response_field(response, "error") if response is not None else None
    if error is None:
        error = get_response_field(event, "error")
    return error


def _failure_message(event: Any) -> str:
    """Extract a human-readable reason from a failed Responses stream event."""
    error = _failure_error(event)
    source = error if error is not None else event
    message = get_response_field(source, "message")
    code = get_response_field(source, "code")
    if code and message:
        return f"{code}: {message}"
    return message or code or "provider stream failed"


def _failure_codes(event: Any) -> list[str]:
    error = _failure_error(event)
    candidates = [
        get_response_field(error, "code") if error is not None else None,
        get_response_field(error, "type") if error is not None else None,
        get_response_field(event, "code"),
        get_response_field(event, "type"),
    ]
    return [code for code in candidates if isinstance(code, str)]

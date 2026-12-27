"""Item-level conversion helpers for OpenAI Responses."""

from typing import Any, Literal, cast

from sake.provider.clients.converter.media_parts import openai_responses_content
from sake.provider.clients.converter.transform import extract_system_prompt
from sake.provider.types.completion_response import (
    Choice,
    CompletionResponse,
    FinishReason,
)
from sake.provider.types.enums import Role
from sake.provider.types.message import (
    ChatCompletionMessageToolCall,
    CompletionTokensDetails,
    CompletionUsage,
    Function,
    Message,
    PromptTokensDetails,
)

ToolCallAccumulator = dict[int, dict[str, str]]


def responses_request_from_messages(
    messages: list[Message],
) -> tuple[str | None, list[dict[str, Any]]]:
    """Convert normalized messages into Responses instructions and input items."""
    instructions = extract_system_prompt(messages)
    input_items: list[dict[str, Any]] = []
    pending_tool_images = []

    def _flush_tool_images() -> None:
        nonlocal pending_tool_images
        if not pending_tool_images:
            return
        input_items.append(
            {
                "role": "user",
                "content": openai_responses_content(
                    "Attached image(s) from tool result:",
                    pending_tool_images,
                ),
            }
        )
        pending_tool_images = []

    for msg in messages:
        if msg.role == Role.SYSTEM:
            continue

        if msg.role != Role.TOOL:
            _flush_tool_images()

        if msg.role == Role.USER:
            if msg.images:
                input_items.append(
                    {
                        "role": "user",
                        "content": openai_responses_content(msg.content, msg.images),
                    }
                )
            else:
                input_items.append({"role": "user", "content": msg.content or ""})
            continue

        if msg.role == Role.TOOL:
            input_items.append(
                {
                    "type": "function_call_output",
                    "call_id": msg.tool_call_id or "",
                    "output": msg.content or "",
                }
            )
            if msg.images:
                pending_tool_images.extend(msg.images)
            continue

        if msg.role == Role.ASSISTANT:
            if msg.content:
                input_items.append(
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [
                            {"type": "output_text", "text": msg.content},
                        ],
                    }
                )
            for tool_call in msg.tool_calls or []:
                input_items.append(
                    {
                        "type": "function_call",
                        "call_id": tool_call.id,
                        "name": tool_call.function.name,
                        "arguments": tool_call.function.arguments,
                    }
                )

    _flush_tool_images()
    return instructions, input_items


def completion_response_from_responses(
    response: Any,
    *,
    tool_type_function: str,
) -> CompletionResponse:
    """Normalize a Responses API response object."""
    text_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls: list[ChatCompletionMessageToolCall] = []
    refusal: str | None = None

    for item in get_response_field(response, "output", []) or []:
        item_type = get_response_field(item, "type")
        if item_type == "message":
            for part in get_response_field(item, "content", []) or []:
                part_type = get_response_field(part, "type")
                if part_type == "output_text":
                    text_parts.append(get_response_field(part, "text", "") or "")
                elif part_type == "refusal":
                    refusal = (refusal or "") + (
                        get_response_field(part, "refusal", "") or ""
                    )
        elif item_type == "function_call":
            call_id = get_response_field(item, "call_id") or get_response_field(
                item, "id"
            )
            tool_calls.append(
                ChatCompletionMessageToolCall(
                    id=call_id or "",
                    type=cast(Literal["function"], tool_type_function),
                    function=Function(
                        name=get_response_field(item, "name", "") or "",
                        arguments=get_response_field(item, "arguments", "") or "",
                    ),
                )
            )
        elif item_type == "reasoning":
            reasoning_parts.extend(_reasoning_texts(item))

    finish_reason = FinishReason.TOOL_CALLS if tool_calls else FinishReason.STOP
    status = get_response_field(response, "status")
    finish_reason_detail = None
    if status == "incomplete":
        finish_reason, finish_reason_detail = incomplete_finish(response)
    elif status in {"failed", "cancelled"}:
        finish_reason = FinishReason.ERROR

    message = Message(
        role=Role.ASSISTANT,
        content="".join(text_parts) if text_parts else None,
        reasoning_content="".join(reasoning_parts) if reasoning_parts else None,
        refusal=refusal,
        tool_calls=tool_calls or None,
    )
    return CompletionResponse(
        choices=[
            Choice(
                finish_reason=finish_reason,
                finish_reason_detail=finish_reason_detail,
                message=message,
            )
        ],
        usage=_completion_usage(get_response_field(response, "usage")),
        served_model=get_response_field(response, "model") or None,
    )


def incomplete_finish(response: Any) -> tuple[FinishReason, str]:
    """Normalize an incomplete finish and retain its provider reason."""
    detail = get_response_field(
        get_response_field(response, "incomplete_details"), "reason"
    )
    if detail == "max_output_tokens":
        return FinishReason.LENGTH, detail
    if detail == "content_filter":
        return FinishReason.CONTENT_FILTER, detail
    return FinishReason.ERROR, detail or "incomplete"


def stream_partial_message(
    text_parts: list[str],
    reasoning_parts: list[str],
    tool_call_acc: ToolCallAccumulator,
    *,
    tool_type_function: str,
) -> Message:
    """Build a partial assistant message from accumulated stream parts."""
    tool_calls = [
        ChatCompletionMessageToolCall(
            id=acc["id"],
            type=cast(Literal["function"], tool_type_function),
            function=Function(name=acc["name"], arguments=acc["args"]),
        )
        for acc in (tool_call_acc[i] for i in sorted(tool_call_acc))
    ]
    return Message(
        role=Role.ASSISTANT,
        content="".join(text_parts) if text_parts else None,
        reasoning_content="".join(reasoning_parts) if reasoning_parts else None,
        tool_calls=tool_calls or None,
    )


def completion_response_from_stream_parts(
    text_parts: list[str],
    reasoning_parts: list[str],
    tool_call_acc: ToolCallAccumulator,
    *,
    tool_type_function: str,
    served_model: str | None = None,
) -> CompletionResponse:
    """Build a final response when a stream closes without response.completed."""
    message = stream_partial_message(
        text_parts,
        reasoning_parts,
        tool_call_acc,
        tool_type_function=tool_type_function,
    )
    finish_reason = FinishReason.TOOL_CALLS if message.tool_calls else FinishReason.STOP
    return CompletionResponse(
        choices=[Choice(finish_reason=finish_reason, message=message)],
        served_model=served_model or None,
    )


def get_response_field(obj: Any, name: str, default: Any = None) -> Any:
    """Read a field from OpenAI SDK objects or fake dict fixtures."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _completion_usage(usage: Any) -> CompletionUsage | None:
    if usage is None:
        return None
    input_details = get_response_field(usage, "input_tokens_details")
    output_details = get_response_field(usage, "output_tokens_details")
    return CompletionUsage(
        prompt_tokens=get_response_field(usage, "input_tokens"),
        completion_tokens=get_response_field(usage, "output_tokens"),
        total_tokens=get_response_field(usage, "total_tokens"),
        prompt_tokens_details=(
            PromptTokensDetails(
                cached_tokens=get_response_field(input_details, "cached_tokens"),
                cache_write_tokens=get_response_field(
                    input_details, "cache_write_tokens"
                ),
            )
            if input_details is not None
            else None
        ),
        completion_tokens_details=(
            CompletionTokensDetails(
                reasoning_tokens=get_response_field(
                    output_details,
                    "reasoning_tokens",
                ),
            )
            if output_details is not None
            else None
        ),
    )


def _reasoning_texts(item: Any) -> list[str]:
    texts: list[str] = []
    for summary in get_response_field(item, "summary", []) or []:
        text = get_response_field(summary, "text")
        if text:
            texts.append(text)
    for content in get_response_field(item, "content", []) or []:
        text = get_response_field(content, "text")
        if text:
            texts.append(text)
    return texts

"""Message converter for the Google GenAI (Gemini / Vertex AI) provider.

Google's chat shape differs from OpenAI's in three ways the converter has to
reconcile:

* Roles are ``user`` / ``model`` (assistant) / ``function`` (tool) — there is no
  first-class ``system`` role, so the system message is extracted and returned
  separately, mirroring how :class:`AnthropicConverter` handles it.
* Tool calls and tool results travel as ``Part`` payloads (``function_call`` /
  ``function_response``) inside a ``Content``, not as top-level message fields.
* A tool *result* must name the function it answers, but the framework's
  ``Message`` only carries ``tool_call_id``. The converter therefore tracks the
  ``tool_call_id -> name`` mapping from preceding assistant tool calls so the
  matching function name can be attached to each ``function_response``.
"""

import json
from collections.abc import AsyncIterator
from typing import Any, ClassVar

from google.genai import types as gtypes

from sake.provider.clients.converter.base import BaseMessageConverter
from sake.provider.clients.converter.google_stream import GoogleStreamAccumulator
from sake.provider.clients.converter.media_parts import google_image_parts
from sake.provider.clients.converter.transform import (
    TransformPolicy,
    extract_system_prompt,
    has_meaningful_text,
    transform_messages,
)
from sake.provider.types.completion_response import (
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
    MessageInput,
    PromptTokensDetails,
)
from sake.provider.types.stream import StreamEvent
from sake.provider.types.tool import ToolInput, normalize_tool_specs

#: Google role names. StrEnum members compare equal to their string values, so
#: ``Role.USER == "user"`` holds and we can pass them straight through.
GOOGLE_USER_ROLE = "user"
GOOGLE_MODEL_ROLE = "model"
GOOGLE_FUNCTION_ROLE = "user"  # tool results are sent as user-turned parts


class GoogleConverter(BaseMessageConverter):
    """Translate between the framework's OpenAI-shaped messages and Google's."""

    #: Google ``FinishReason`` (an enum whose values are upper-case strings) ->
    #: framework finish reason.
    FINISH_REASON_MAPPING: ClassVar[dict[str, FinishReason]] = {
        gtypes.FinishReason.STOP.value: FinishReason.STOP,
        gtypes.FinishReason.MAX_TOKENS.value: FinishReason.LENGTH,
        gtypes.FinishReason.MALFORMED_FUNCTION_CALL.value: FinishReason.TOOL_CALLS,
        gtypes.FinishReason.SAFETY.value: FinishReason.CONTENT_FILTER,
        gtypes.FinishReason.BLOCKLIST.value: FinishReason.CONTENT_FILTER,
        gtypes.FinishReason.PROHIBITED_CONTENT.value: FinishReason.CONTENT_FILTER,
        gtypes.FinishReason.SPII.value: FinishReason.CONTENT_FILTER,
        gtypes.FinishReason.IMAGE_SAFETY.value: FinishReason.CONTENT_FILTER,
        gtypes.FinishReason.IMAGE_PROHIBITED_CONTENT.value: FinishReason.CONTENT_FILTER,
    }

    def convert_request(
        self, messages: list[MessageInput]
    ) -> tuple[str | None, list[gtypes.Content]]:
        """Convert framework messages to Google ``Content`` objects.

        Returns ``(system_message, contents)``: the system prompt (or ``None``)
        is returned out-of-band because Google has no system role in history.
        """
        normalized = self._normalize(messages)
        transformed = transform_messages(
            normalized,
            TransformPolicy(
                protocol="google",
                repair_tool_pairing=True,
            ),
        )
        system_message = extract_system_prompt(transformed)

        tool_name_by_id: dict[str, str] = {}

        converted: list[gtypes.Content] = []
        for msg in transformed:
            if msg.role == Role.SYSTEM:
                continue
            if msg.role == Role.TOOL:
                content = self._convert_tool_message(msg, tool_name_by_id)
            elif msg.role == Role.ASSISTANT:
                content = self._convert_assistant_message(msg, tool_name_by_id)
            else:
                content = self._convert_user_message(msg)
            if content is not None:
                _append_or_merge_content(converted, content)

        return system_message, converted

    def convert_response(self, response: Any) -> CompletionResponse:
        """Normalize a Google ``GenerateContentResponse`` to the framework format."""
        candidate = response.candidates[0]
        message = self._build_message(candidate)
        finish_reason = self._get_finish_reason(candidate)

        normalized = CompletionResponse()
        normalized.served_model = (
            getattr(response, "model_version", None)
            or (response.get("model_version") if isinstance(response, dict) else None)
            or None
        )
        normalized.choices[0].message = message
        normalized.choices[0].finish_reason = finish_reason
        normalized.usage = self._get_completion_usage(response)
        return normalized

    async def convert_stream(self, vendor_stream: Any) -> AsyncIterator[StreamEvent]:
        """Accumulate a Google async stream into normalized StreamEvents."""
        accumulator = GoogleStreamAccumulator(self.convert_response)
        async for event in accumulator.convert(vendor_stream):
            yield event

    def convert_tool_spec(self, openai_tools: list[ToolInput]) -> list[gtypes.Tool]:
        """Convert OpenAI tool specifications to Google ``Tool`` objects.

        A single ``Tool`` bundles every function declaration, matching how the
        Google SDK expects ``GenerateContentConfig(tools=[Tool(...)])``.
        """
        declarations: list[gtypes.FunctionDeclaration] = []
        for tool in normalize_tool_specs(openai_tools):
            if tool.get("type") != self.TOOL_TYPE_FUNCTION:
                continue

            function = tool["function"]
            parameters = function.get("parameters", {})
            declarations.append(
                gtypes.FunctionDeclaration(
                    name=function["name"],
                    description=function.get("description"),
                    # Google speaks JSON Schema directly for parameter shapes.
                    parameters_json_schema=parameters or None,
                )
            )

        if not declarations:
            return []
        return [gtypes.Tool(function_declarations=declarations)]

    def _extract_system_message(self, messages: list[Message]) -> str | None:
        return extract_system_prompt(messages)

    def _convert_user_message(self, msg: Message) -> gtypes.Content | None:
        parts: list[gtypes.Part] = []
        if has_meaningful_text(msg.content) and msg.content is not None:
            parts.append(gtypes.Part.from_text(text=msg.content))
        if msg.images:
            parts.extend(google_image_parts(msg.images, gtypes))
        if not parts:
            return None
        return gtypes.Content(role=GOOGLE_USER_ROLE, parts=parts)

    def _convert_assistant_message(
        self,
        msg: Message,
        tool_name_by_id: dict[str, str],
    ) -> gtypes.Content | None:
        parts: list[gtypes.Part] = []

        if has_meaningful_text(msg.content) and msg.content is not None:
            parts.append(gtypes.Part.from_text(text=msg.content))

        for tool_call in msg.tool_calls or []:
            tool_name_by_id[tool_call.id] = tool_call.function.name
            args = _parse_arguments(tool_call.function.arguments)
            parts.append(
                gtypes.Part.from_function_call(
                    name=tool_call.function.name,
                    args=args,
                )
            )

        if not parts:
            return None
        return gtypes.Content(role=GOOGLE_MODEL_ROLE, parts=parts)

    def _convert_tool_message(
        self,
        msg: Message,
        tool_name_by_id: dict[str, str],
    ) -> gtypes.Content | None:
        """Convert a tool-result message into a ``function_response`` part.

        Google requires the function name; we look it up by ``tool_call_id``
        from the assistant tool call that initiated it. If no matching call is
        found (e.g. truncated history), the message cannot be represented and is
        dropped rather than sent with a wrong name.
        """
        name = tool_name_by_id.get(msg.tool_call_id or "")
        if name is None:
            return None

        response = _parse_content(msg.content)
        parts: list[gtypes.Part] = [
            gtypes.Part.from_function_response(name=name, response=response)
        ]
        if msg.images:
            parts.extend(google_image_parts(msg.images, gtypes))
        return gtypes.Content(role=GOOGLE_FUNCTION_ROLE, parts=parts)

    # ----------------------------------------------------------------- response

    def _get_finish_reason(self, candidate: Any) -> FinishReason:
        raw = getattr(candidate, "finish_reason", None)
        if raw is None:
            return FinishReason.STOP
        # Google's FinishReason is an enum; normalize to its string value.
        value = raw.value if hasattr(raw, "value") else str(raw)
        return self.FINISH_REASON_MAPPING.get(value, FinishReason.ERROR)

    def _build_message(self, candidate: Any) -> Message:
        """Build a framework message from a Google candidate's content parts.

        Walks *every* part (text + function_call), so a response that interleaves
        prose with tool calls is preserved — the single-part shortcut the old
        code used silently dropped everything after the first part.
        """
        text_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_calls: list[ChatCompletionMessageToolCall] = []

        parts = getattr(candidate.content, "parts", None) or []
        for index, part in enumerate(parts):
            if getattr(part, "text", None):
                if getattr(part, "thought", False):
                    reasoning_parts.append(part.text)
                else:
                    text_parts.append(part.text)
            elif getattr(part, "function_call", None):
                fc = part.function_call
                args = dict(fc.args) if fc.args else {}
                tool_calls.append(
                    ChatCompletionMessageToolCall(
                        id=getattr(fc, "id", None) or f"call_{fc.name}_{index}",
                        type=self.TOOL_TYPE_FUNCTION,
                        function=Function(
                            name=fc.name,
                            arguments=json.dumps(args),
                        ),
                    )
                )

        return Message(
            content="".join(text_parts) if text_parts else None,
            reasoning_content="".join(reasoning_parts) if reasoning_parts else None,
            tool_calls=tool_calls or None,
            role=Role.ASSISTANT,
        )

    def _get_completion_usage(self, response: Any) -> CompletionUsage:
        """Map Google's usage metadata to the framework usage shape."""
        usage = getattr(response, "usage_metadata", None)
        prompt_tokens = getattr(usage, "prompt_token_count", None)
        candidates_tokens = getattr(usage, "candidates_token_count", None)
        thoughts_tokens = getattr(usage, "thoughts_token_count", None)
        if candidates_tokens is not None or thoughts_tokens is not None:
            completion_tokens: int | None = (candidates_tokens or 0) + (
                thoughts_tokens or 0
            )
        else:
            completion_tokens = None
        cached_tokens = getattr(usage, "cached_content_token_count", None)
        total_tokens = getattr(usage, "total_token_count", None)
        if (
            total_tokens is None
            and prompt_tokens is not None
            and completion_tokens is not None
        ):
            total_tokens = prompt_tokens + completion_tokens
        return CompletionUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            completion_tokens_details=CompletionTokensDetails(
                reasoning_tokens=thoughts_tokens
            )
            if thoughts_tokens is not None
            else None,
            prompt_tokens_details=PromptTokensDetails(cached_tokens=cached_tokens)
            if cached_tokens is not None
            else None,
        )


def _parse_arguments(arguments: str | dict[str, Any]) -> dict[str, Any]:
    """Coerce a tool-call ``arguments`` payload to the dict Google expects.

    Replayed history may carry raw partial JSON (a tool call cut off by
    ``max_tokens``); such a call must not break request conversion, so it
    degrades to an empty argument map.
    """
    if not isinstance(arguments, str):
        return arguments or {}
    if not arguments:
        return {}
    try:
        parsed = json.loads(arguments)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _parse_content(content: str | None) -> dict[str, Any]:
    """Parse a tool-result ``content`` string into the dict Google expects.

    Tool results are raw tool output, not necessarily JSON, while Google's
    ``function_response`` must be a map: text that is not a JSON object is
    carried under a ``result`` key instead of being rejected.
    """
    if not content:
        return {}
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        return {"result": content}
    if not isinstance(parsed, dict):
        # Google's function_response is a map; wrap scalars under a result key.
        return {"result": parsed}
    return parsed


def _append_or_merge_content(
    contents: list[gtypes.Content],
    item: gtypes.Content,
) -> None:
    if contents and contents[-1].role == item.role:
        merged_parts = [*(contents[-1].parts or []), *(item.parts or [])]
        contents[-1] = gtypes.Content(role=item.role, parts=merged_parts)
    else:
        contents.append(item)


__all__ = ["GoogleConverter"]

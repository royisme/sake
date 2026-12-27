import json
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import anthropic
import httpx
import openai
import pytest
from google.genai import types as google_types
from pydantic import ValidationError

from sake.agent.runtime import InMemoryTape
from sake.agent.runtime.aux_metering import emit_aux_llm_call
from sake.eval.stats import collect_usage
from sake.provider import (
    APIConnectionError,
    APIStatusError,
    AuthError,
    BadRequestError,
    ContextLengthError,
    LlmError,
    ProviderClientFactory,
    ProviderError,
    RateLimitError,
    ReasoningLevel,
    Settings,
    TimeoutError,
    ToolFunction,
    ToolSpec,
    create_client,
    normalize_api_error,
)
from sake.provider.client import ProviderClient
from sake.provider.clients.converter.anthropic_converter import AnthropicConverter
from sake.provider.clients.converter.google_converter import GoogleConverter
from sake.provider.clients.converter.openai_converter import (
    OpenAICompliantMessageConverter,
)
from sake.provider.clients.converter.openai_responses_converter import (
    OpenAIResponsesConverter,
)
from sake.provider.types.completion_response import CompletionResponse, FinishReason
from sake.provider.types.message import (
    ChatCompletionMessageToolCall,
    Function,
    Message,
    MessageInput,
)
from sake.provider.types.stream import StreamEvent

# ---------------------------------------------------------------------------
# Helpers for constructing minimal vendor SDK errors in tests
# ---------------------------------------------------------------------------

_OPENAI_REQ = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
_ANTHROPIC_REQ = httpx.Request("POST", "https://api.anthropic.com/v1/messages")


def _openai_status(
    status_code: int,
    message: str = "error",
    *,
    headers: dict[str, str] | None = None,
) -> openai.APIStatusError:
    resp = httpx.Response(
        status_code,
        request=_OPENAI_REQ,
        text=message,
        headers=headers,
    )
    return openai.APIStatusError(message, response=resp, body=None)


def _anthropic_status(
    status_code: int, message: str = "error"
) -> anthropic.APIStatusError:
    resp = httpx.Response(status_code, request=_ANTHROPIC_REQ, text=message)
    return anthropic.APIStatusError(message, response=resp, body=None)


def test_factory_requires_provider_name() -> None:
    factory = ProviderClientFactory({"api_key": "test-key"})

    with pytest.raises(ProviderError, match="Provider name is required"):
        factory.create_client()


def test_factory_rejects_unknown_provider() -> None:
    factory = ProviderClientFactory({"provider": "unknown"})

    with pytest.raises(ProviderError, match="Unsupported provider"):
        factory.create_client()


@pytest.mark.parametrize(
    ("provider", "class_name"),
    [
        ("anthropic", "AnthropicProvider"),
        ("google", "GoogleProvider"),
        ("openai", "OpenAIProvider"),
    ],
)
def test_factory_creates_registered_providers(provider: str, class_name: str) -> None:
    factory = ProviderClientFactory(
        {"provider": provider, "api_key": "test-key"},
    )

    client = factory.create_client()

    assert client.__class__.__name__ == class_name
    assert client.config.provider == provider


class DummyProvider(ProviderClient):
    """Minimal concrete provider for exercising base-class behavior."""

    async def create_chat_completion(self, messages, model=None, **kwargs):
        raise NotImplementedError

    async def stream_chat_completion(self, messages, model=None, **kwargs):
        raise NotImplementedError
        yield  # make it an async generator


class SimpleProvider(DummyProvider):
    """Fake provider for base simple helper tests."""

    def __init__(self) -> None:
        super().__init__({"provider": "openai", "model": "model-a"})
        self.calls: list[dict[str, object]] = []

    async def create_chat_completion(
        self,
        messages: list[MessageInput],
        model=None,
        **kwargs,
    ) -> CompletionResponse:
        self.calls.append({"messages": messages, "model": model, "kwargs": kwargs})
        response = CompletionResponse()
        response.choices[0].message = Message(role="assistant", content="done")
        return response

    async def stream_chat_completion(
        self,
        messages: list[MessageInput],
        model=None,
        **kwargs,
    ) -> AsyncIterator[StreamEvent]:
        self.calls.append({"messages": messages, "model": model, "kwargs": kwargs})
        response = CompletionResponse()
        response.choices[0].message = Message(role="assistant", content="done")
        yield StreamEvent(
            type="done", response=response, partial=response.choices[0].message
        )

    def _reasoning_kwargs(self, reasoning: ReasoningLevel) -> dict[str, object]:
        if reasoning == ReasoningLevel.NONE:
            return {}
        return {"reasoning": reasoning.value}


def test_resolve_model_prefers_explicit_argument() -> None:
    provider = DummyProvider({"provider": "anthropic", "model": "config-model"})

    assert provider.resolve_model("call-model") == "call-model"


def test_resolve_model_falls_back_to_config() -> None:
    provider = DummyProvider({"provider": "anthropic", "model": "config-model"})

    assert provider.resolve_model() == "config-model"


def test_resolve_model_raises_when_missing() -> None:
    provider = DummyProvider({"provider": "anthropic"})

    with pytest.raises(ProviderError, match="Model is required"):
        provider.resolve_model()


async def test_simple_provider_helpers_build_single_user_prompt() -> None:
    provider = SimpleProvider()

    text = await provider.complete_simple(
        "hello",
        model="model-b",
        reasoning=ReasoningLevel.LOW,
    )
    events = [
        event
        async for event in provider.stream_simple(
            "stream",
            reasoning=ReasoningLevel.MEDIUM,
        )
    ]

    assert text == "done"
    assert events[-1].type == "done"
    assert provider.calls[0]["messages"] == [{"role": "user", "content": "hello"}]
    assert provider.calls[0]["model"] == "model-b"
    assert provider.calls[0]["kwargs"] == {"reasoning": "low"}
    assert provider.calls[1]["messages"] == [{"role": "user", "content": "stream"}]
    assert provider.calls[1]["kwargs"] == {"reasoning": "medium"}


def test_anthropic_converter_extracts_system_message() -> None:
    converter = AnthropicConverter()
    messages = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Hello"},
    ]

    system_message, converted_messages = converter.convert_request(messages)

    assert system_message == "You are helpful."
    assert len(converted_messages) == 1
    assert converted_messages[0] == {"role": "user", "content": "Hello"}


def test_anthropic_converter_converts_tool_messages() -> None:
    converter = AnthropicConverter()
    messages = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": json.dumps({"city": "Paris"}),
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
    ]

    _, converted_messages = converter.convert_request(messages)

    assert converted_messages[0]["role"] == "assistant"
    assert converted_messages[0]["content"][0]["type"] == "tool_use"
    assert converted_messages[1]["content"][0]["type"] == "tool_result"


def test_anthropic_converter_tolerates_truncated_replayed_tool_arguments() -> None:
    """A max_tokens-truncated tool call must not break the next request."""
    converter = AnthropicConverter()
    messages = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": '{"path": "a'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "ok"},
    ]

    _, converted_messages = converter.convert_request(messages)

    tool_use = converted_messages[0]["content"][0]
    assert tool_use["type"] == "tool_use"
    assert tool_use["input"] == {}


def test_anthropic_converter_maps_finish_reason() -> None:
    converter = AnthropicConverter()

    class FakeResponse:
        stop_reason = "tool_use"

    assert converter._get_finish_reason(FakeResponse()) == FinishReason.TOOL_CALLS


def test_anthropic_converter_maps_content_filter_and_unknown_finish_reason() -> None:
    converter = AnthropicConverter()

    class RefusalResponse:
        stop_reason = "refusal"

    class UnknownResponse:
        stop_reason = "surprise"

    assert (
        converter._get_finish_reason(RefusalResponse()) == FinishReason.CONTENT_FILTER
    )
    assert converter._get_finish_reason(UnknownResponse()) == FinishReason.ERROR


def test_anthropic_converter_normalizes_text_response() -> None:
    converter = AnthropicConverter()
    response = SimpleNamespace(
        stop_reason="end_turn",
        usage=SimpleNamespace(
            input_tokens=10,
            output_tokens=5,
            cache_read_input_tokens=2,
            cache_creation_input_tokens=3,
        ),
        content=[SimpleNamespace(type="text", text="Hello there")],
    )

    completion = converter.convert_response(response)

    assert completion.choices[0].finish_reason == FinishReason.STOP
    assert completion.choices[0].message.content == "Hello there"
    assert completion.usage is not None
    assert completion.usage.prompt_tokens == 15
    assert completion.usage.total_tokens == 20
    assert completion.usage.prompt_tokens_details is not None
    assert completion.usage.prompt_tokens_details.cached_tokens == 2
    assert completion.usage.prompt_tokens_details.cache_write_tokens == 3


def test_openai_converter_serializes_message_models() -> None:
    converter = OpenAICompliantMessageConverter()
    messages = [
        Message(role="user", content="Hi"),
        {"role": "assistant", "content": "Hello"},
    ]

    converted = converter.convert_request(messages)

    assert converted[0]["role"] == "user"
    assert converted[0]["content"] == "Hi"
    assert converted[1] == {"role": "assistant", "content": "Hello"}


def test_openai_converter_normalizes_response() -> None:
    converter = OpenAICompliantMessageConverter()
    response_data = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "Done",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "search",
                                "arguments": "{}",
                            },
                        }
                    ],
                }
            }
        ],
        "usage": {
            "prompt_tokens": 3,
            "completion_tokens": 4,
            "total_tokens": 7,
        },
    }

    completion = converter.convert_response(response_data)

    assert completion.choices[0].message.content == "Done"
    assert completion.choices[0].message.tool_calls is not None
    assert completion.usage is not None
    assert completion.usage.total_tokens == 7
    assert completion.usage.cost is None


def test_openai_converter_coerces_prompt_token_details_cache_fields() -> None:
    converter = OpenAICompliantMessageConverter()

    usage = converter.get_completion_usage(
        {
            "prompt_tokens": 100,
            "completion_tokens": 5,
            "total_tokens": 105,
            "prompt_tokens_details": {"cached_tokens": 60, "cache_write_tokens": 25},
        }
    )

    assert usage.prompt_tokens_details is not None
    assert usage.prompt_tokens_details.cached_tokens == 60
    assert usage.prompt_tokens_details.cache_write_tokens == 25


def test_openai_converter_maps_content_filter_and_unknown_finish_reason() -> None:
    converter = OpenAICompliantMessageConverter()

    assert converter._get_finish_reason("content_filter") == FinishReason.CONTENT_FILTER
    assert converter._get_finish_reason("unexpected") == FinishReason.ERROR


def test_google_provider_is_registered(monkeypatch) -> None:
    # Avoid constructing a real network-backed SDK client in tests.
    monkeypatch.setattr("sake.provider.clients.google.genai.Client", lambda **_: None)
    factory = ProviderClientFactory(
        {"provider": "google", "api_key": "test-key"},
    )

    client = factory.create_client()

    assert client.__class__.__name__ == "GoogleProvider"
    assert client.config.provider == "google"


def test_openai_responses_provider_is_registered() -> None:
    client = create_client("openai-responses@gpt-5.5", api_key="test-key")

    assert client.__class__.__name__ == "OpenAIResponsesProvider"
    assert client.config.provider == "openai-responses"


async def test_google_provider_streams_normalized_events(monkeypatch) -> None:
    models = SimpleNamespace()

    async def generate_content_stream(**kwargs):
        models.kwargs = kwargs
        return _aiter(
            [
                SimpleNamespace(
                    candidates=[
                        SimpleNamespace(
                            content=SimpleNamespace(
                                parts=[google_types.Part.from_text(text="Hi ")]
                            ),
                            finish_reason=None,
                        )
                    ],
                    usage_metadata=SimpleNamespace(prompt_token_count=3),
                ),
                SimpleNamespace(
                    candidates=[
                        SimpleNamespace(
                            content=SimpleNamespace(
                                parts=[google_types.Part.from_text(text="there")]
                            ),
                            finish_reason=google_types.FinishReason.STOP,
                        )
                    ],
                    usage_metadata=SimpleNamespace(
                        prompt_token_count=3,
                        candidates_token_count=2,
                        total_token_count=5,
                    ),
                ),
            ]
        )

    models.generate_content_stream = generate_content_stream
    fake_client = SimpleNamespace(aio=SimpleNamespace(models=models))
    monkeypatch.setattr(
        "sake.provider.clients.google.genai.Client",
        lambda **_: fake_client,
    )
    client = create_client("google@gemini-2.5-flash", api_key="test-key")

    events = [
        event
        async for event in client.stream_chat_completion(
            [{"role": "user", "content": "hi"}]
        )
    ]

    assert models.kwargs["model"] == "gemini-2.5-flash"
    assert [event.type for event in events] == [
        "stream_start",
        "text_start",
        "text_delta",
        "text",
        "text_delta",
        "text",
        "text_end",
        "done",
    ]
    assert [event.delta for event in events if event.type == "text"] == [
        "Hi ",
        "there",
    ]
    done = next(event for event in events if event.type == "done")
    assert done.response is not None
    assert done.response.choices[0].message.content == "Hi there"
    assert done.partial == done.response.choices[0].message


async def test_google_converter_stream_yields_text_boundaries() -> None:
    """Google text streams expose the same text_start/text_end contract as others."""
    converter = GoogleConverter()
    chunks = [
        SimpleNamespace(
            candidates=[
                SimpleNamespace(
                    content=SimpleNamespace(
                        parts=[google_types.Part.from_text(text="Hi ")]
                    ),
                    finish_reason=None,
                )
            ],
            usage_metadata=SimpleNamespace(prompt_token_count=3),
        ),
        SimpleNamespace(
            candidates=[
                SimpleNamespace(
                    content=SimpleNamespace(
                        parts=[google_types.Part.from_text(text="there")]
                    ),
                    finish_reason=google_types.FinishReason.STOP,
                )
            ],
            usage_metadata=SimpleNamespace(
                prompt_token_count=3,
                candidates_token_count=2,
                total_token_count=5,
            ),
        ),
    ]

    events = [event async for event in converter.convert_stream(_aiter(chunks))]

    assert [event.type for event in events] == [
        "stream_start",
        "text_start",
        "text_delta",
        "text",
        "text_delta",
        "text",
        "text_end",
        "done",
    ]
    assert [
        event.content_index
        for event in events
        if event.type in {"text_start", "text_delta", "text", "text_end"}
    ] == [0, 0, 0, 0, 0, 0]


async def test_google_converter_tool_only_stream_does_not_emit_text_start() -> None:
    """A tool-only Google stream must not open an empty text block."""
    converter = GoogleConverter()
    chunks = [
        SimpleNamespace(
            candidates=[
                SimpleNamespace(
                    content=SimpleNamespace(
                        parts=[
                            google_types.Part.from_function_call(
                                name="get_weather",
                                args={"city": "SF"},
                            )
                        ]
                    ),
                    finish_reason=google_types.FinishReason.STOP,
                )
            ],
            usage_metadata=SimpleNamespace(),
        )
    ]

    events = [event async for event in converter.convert_stream(_aiter(chunks))]

    assert "text_start" not in [event.type for event in events]
    assert "text_end" not in [event.type for event in events]
    tool_events = [event for event in events if event.type.startswith("tool_call_")]
    assert [event.type for event in tool_events] == [
        "tool_call_start",
        "tool_call_delta",
        "tool_call_end",
    ]
    assert [event.content_index for event in tool_events] == [0, 0, 0]


async def test_google_converter_same_response_text_tool_text_blocks() -> None:
    """Google same-response text -> function_call -> text keeps block order."""
    converter = GoogleConverter()
    chunks = [
        SimpleNamespace(
            candidates=[
                SimpleNamespace(
                    content=SimpleNamespace(
                        parts=[
                            google_types.Part.from_text(text="Before "),
                            google_types.Part.from_function_call(
                                name="get_weather",
                                args={"city": "SF"},
                            ),
                            google_types.Part.from_text(text="after."),
                        ]
                    ),
                    finish_reason=google_types.FinishReason.STOP,
                )
            ],
            usage_metadata=SimpleNamespace(),
        )
    ]

    events = [event async for event in converter.convert_stream(_aiter(chunks))]

    assert [
        (event.type, event.content_index)
        for event in events
        if event.type
        in {
            "text_start",
            "text_delta",
            "text",
            "text_end",
            "tool_call_start",
            "tool_call_delta",
            "tool_call_end",
        }
    ] == [
        ("text_start", 0),
        ("text_delta", 0),
        ("text", 0),
        ("text_end", 0),
        ("tool_call_start", 1),
        ("tool_call_delta", 1),
        ("tool_call_end", 1),
        ("text_start", 2),
        ("text_delta", 2),
        ("text", 2),
        ("text_end", 2),
    ]
    assert [event.delta for event in events if event.type == "text"] == [
        "Before ",
        "after.",
    ]
    done = next(event for event in events if event.type == "done")
    assert done.response is not None
    assert done.response.choices[0].message.content == "Before after."


def test_google_converter_extracts_system_message() -> None:
    converter = GoogleConverter()
    messages = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Hello"},
    ]

    system_message, contents = converter.convert_request(messages)

    assert system_message == "You are helpful."
    assert len(contents) == 1  # system is returned out-of-band, not in history
    assert contents[0].role == "user"
    assert contents[0].parts[0].text == "Hello"


def test_google_converter_converts_tool_messages() -> None:
    converter = GoogleConverter()
    messages = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": json.dumps({"city": "Paris"}),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "content": json.dumps({"result": "sunny"}),
        },
    ]

    _, contents = converter.convert_request(messages)

    # Assistant tool call -> model role with a function_call part whose args survive.
    assert contents[0].role == "model"
    fc = contents[0].parts[0].function_call
    assert fc.name == "get_weather"
    assert dict(fc.args) == {"city": "Paris"}
    # Tool result is named via the preceding tool_call_id lookup.
    fr = contents[1].parts[0].function_response
    assert fr.name == "get_weather"
    assert dict(fr.response) == {"result": "sunny"}


def test_google_converter_wraps_plain_text_tool_result() -> None:
    """Tool results are raw text; conversion must not demand JSON."""
    converter = GoogleConverter()
    messages = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "arguments": json.dumps({"path": "a.txt"}),
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "hello\nworld"},
    ]

    _, contents = converter.convert_request(messages)

    fr = contents[1].parts[0].function_response
    assert fr.name == "read_file"
    assert dict(fr.response) == {"result": "hello\nworld"}


def test_google_converter_tolerates_truncated_tool_call_arguments() -> None:
    """Replayed raw partial JSON must not crash request conversion."""
    converter = GoogleConverter()
    messages = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": '{"path": "a'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "ok"},
    ]

    _, contents = converter.convert_request(messages)

    fc = contents[0].parts[0].function_call
    assert fc.name == "read_file"
    assert dict(fc.args or {}) == {}


def test_google_converter_maps_finish_reason() -> None:
    converter = GoogleConverter()

    class FakeCandidate:
        finish_reason = google_types.FinishReason.MAX_TOKENS

    assert converter._get_finish_reason(FakeCandidate()) == FinishReason.LENGTH


def test_google_converter_maps_content_filter_and_unknown_finish_reason() -> None:
    converter = GoogleConverter()

    class SafetyCandidate:
        finish_reason = google_types.FinishReason.SAFETY

    class UnknownCandidate:
        finish_reason = "SURPRISE"

    assert (
        converter._get_finish_reason(SafetyCandidate()) == FinishReason.CONTENT_FILTER
    )
    assert converter._get_finish_reason(UnknownCandidate()) == FinishReason.ERROR


def test_google_converter_normalizes_text_response() -> None:
    converter = GoogleConverter()
    candidate = SimpleNamespace(
        content=SimpleNamespace(
            parts=[google_types.Part.from_text(text="Hello there")]
        ),
        finish_reason=google_types.FinishReason.STOP,
    )
    response = SimpleNamespace(
        candidates=[candidate],
        usage_metadata=SimpleNamespace(
            prompt_token_count=10,
            candidates_token_count=5,
            total_token_count=15,
            cached_content_token_count=4,
        ),
    )

    completion = converter.convert_response(response)

    assert completion.choices[0].finish_reason == FinishReason.STOP
    assert completion.choices[0].message.content == "Hello there"
    assert completion.usage is not None
    assert completion.usage.prompt_tokens == 10
    assert completion.usage.total_tokens == 15
    assert completion.usage.prompt_tokens_details is not None
    assert completion.usage.prompt_tokens_details.cached_tokens == 4


def test_google_converter_preserves_multi_part_response() -> None:
    """Text and function_call may coexist in one candidate — both must survive."""
    converter = GoogleConverter()
    candidate = SimpleNamespace(
        content=SimpleNamespace(
            parts=[
                google_types.Part.from_text(text="Let me check: "),
                google_types.Part.from_function_call(
                    name="get_weather", args={"city": "SF"}
                ),
            ]
        ),
        finish_reason=google_types.FinishReason.STOP,
    )
    response = SimpleNamespace(
        candidates=[candidate],
        usage_metadata=SimpleNamespace(),
    )

    completion = converter.convert_response(response)

    assert completion.choices[0].message.content == "Let me check: "
    tool_calls = completion.choices[0].message.tool_calls
    assert tool_calls is not None
    assert tool_calls[0].function.name == "get_weather"
    assert json.loads(tool_calls[0].function.arguments) == {"city": "SF"}


def test_google_converter_converts_tool_spec() -> None:
    converter = GoogleConverter()
    tool = ToolSpec(
        function=ToolFunction(
            name="get_weather",
            description="Get the weather",
            parameters={
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        )
    )

    converted = converter.convert_tool_spec([tool])

    assert len(converted) == 1
    declarations = converted[0].function_declarations
    assert declarations[0].name == "get_weather"
    assert declarations[0].description == "Get the weather"


def test_typed_provider_tool_spec_serializes_to_openai_shape() -> None:
    spec = ToolSpec(
        function=ToolFunction(
            name="read",
            description="Read a file",
            parameters={"type": "object"},
        )
    )

    assert spec.to_openai_dict() == {
        "type": "function",
        "function": {
            "name": "read",
            "description": "Read a file",
            "parameters": {"type": "object"},
        },
    }


def test_anthropic_converter_converts_tool_spec() -> None:
    converter = AnthropicConverter()
    tools = [
        {
            "type": "function",
            "function": {
                "name": "search",
                "description": "Search the web",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            },
        }
    ]

    converted = converter.convert_tool_spec(tools)

    assert converted == [
        {
            "name": "search",
            "description": "Search the web",
            "input_schema": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        }
    ]


def test_anthropic_converter_preserves_parallel_tool_calls() -> None:
    converter = AnthropicConverter()
    response = SimpleNamespace(
        stop_reason="tool_use",
        usage=SimpleNamespace(
            input_tokens=10,
            output_tokens=5,
            cache_read_input_tokens=None,
        ),
        content=[
            SimpleNamespace(type="text", text="Looking it up"),
            SimpleNamespace(
                type="tool_use", id="call_1", name="get_weather", input={"city": "NYC"}
            ),
            SimpleNamespace(
                type="tool_use", id="call_2", name="get_time", input={"tz": "UTC"}
            ),
        ],
    )

    completion = converter.convert_response(response)
    message = completion.choices[0].message

    assert message.content == "Looking it up"
    assert message.tool_calls is not None
    assert [tc.function.name for tc in message.tool_calls] == [
        "get_weather",
        "get_time",
    ]


def test_anthropic_converter_maps_thinking_to_reasoning_content() -> None:
    converter = AnthropicConverter()
    response = SimpleNamespace(
        stop_reason="end_turn",
        usage=SimpleNamespace(input_tokens=1, output_tokens=1),
        content=[
            SimpleNamespace(
                type="thinking", thinking="step by step", signature="sig_abc"
            ),
            SimpleNamespace(type="text", text="answer"),
        ],
    )

    completion = converter.convert_response(response)

    assert completion.choices[0].message.reasoning_content == "step by step"
    assert completion.choices[0].message.reasoning_signature == "sig_abc"
    assert completion.choices[0].message.content == "answer"


def test_anthropic_converter_rebuilds_signed_thinking_before_tool_use() -> None:
    converter = AnthropicConverter()
    tool_call = ChatCompletionMessageToolCall(
        id="call_1",
        type="function",
        function=Function(name="search", arguments=json.dumps({"query": "cache"})),
    )
    message = Message(
        role="assistant",
        content="I will search.",
        reasoning_content="Need a lookup.",
        reasoning_signature="sig_abc",
        tool_calls=[tool_call],
    )

    _, without_thinking = converter.convert_request([message])
    _, with_thinking = converter.convert_request([message], include_thinking=True)

    assert without_thinking[0]["content"][0]["type"] == "text"
    content = with_thinking[0]["content"]
    assert content[0] == {
        "type": "thinking",
        "thinking": "Need a lookup.",
        "signature": "sig_abc",
    }
    assert content[1] == {"type": "text", "text": "I will search."}
    assert content[2]["type"] == "tool_use"
    assert content[2]["id"] == "call_1"


def test_anthropic_converter_preserves_redacted_thinking() -> None:
    converter = AnthropicConverter()
    response = SimpleNamespace(
        stop_reason="end_turn",
        usage=SimpleNamespace(input_tokens=1, output_tokens=1),
        content=[
            SimpleNamespace(type="redacted_thinking", data="opaque-data"),
            SimpleNamespace(type="text", text="answer"),
        ],
    )

    completion = converter.convert_response(response)
    message = completion.choices[0].message

    assert message.redacted_reasoning == "opaque-data"
    _, rebuilt = converter.convert_request([message], include_thinking=True)
    assert rebuilt[0]["content"][0] == {
        "type": "redacted_thinking",
        "data": "opaque-data",
    }


def test_from_spec_parses_provider_and_model(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "env-key")

    client = create_client("openai@gpt-5.5")

    assert client.config.provider == "openai"
    assert client.config.model == "gpt-5.5"
    assert client.config.api_key == "env-key"
    assert client.resolve_model() == "gpt-5.5"


def test_from_spec_explicit_override_beats_environment(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "env-key")

    client = create_client("openai@gpt-5.5", api_key="explicit-key")

    assert client.config.api_key == "explicit-key"


def test_from_spec_requires_a_provider() -> None:
    with pytest.raises(ProviderError, match="Invalid provider spec"):
        create_client("@gpt-5.5")


CONFIG_TOML = """
default = "openai"

[providers.openai]
model = "gpt-5.5"

[providers.anthropic-prod]
provider = "anthropic"
model = "claude-opus-4-8"
api_key = "file-key"
"""


def test_settings_loads_profiles_and_infers_provider(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "env-key")
    config_file = tmp_path / "sake.toml"
    config_file.write_text(CONFIG_TOML)

    settings = Settings.load(config_file)

    # Profile name "openai" is inferred as the provider; default points at it.
    assert settings.default == "openai"
    assert settings.providers["openai"].provider == "openai"

    client = settings.client()  # uses the default profile
    assert client.config.provider == "openai"
    assert client.config.model == "gpt-5.5"
    assert client.config.api_key == "env-key"  # resolved from metadata + env


def test_settings_named_profile_with_explicit_provider(tmp_path) -> None:
    config_file = tmp_path / "sake.toml"
    config_file.write_text(CONFIG_TOML)

    settings = Settings.load(config_file)
    client = settings.client("anthropic-prod")

    assert client.__class__.__name__ == "AnthropicProvider"
    assert client.config.api_key == "file-key"
    assert client.resolve_model() == "claude-opus-4-8"


def test_settings_falls_back_to_spec_for_unknown_name(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "env-key")
    settings = Settings(default="openai@gpt-5.5")

    client = settings.client()

    assert client.config.provider == "openai"
    assert client.config.model == "gpt-5.5"


def test_settings_rejects_unknown_config_keys(tmp_path) -> None:
    config_file = tmp_path / "sake.toml"
    config_file.write_text('[providers.openai]\nmdoel = "typo"\n')

    with pytest.raises(ValidationError):
        Settings.load(config_file)


# ---------------------------------------------------------------------------
# Error normalization — normalize_api_error unit tests
# ---------------------------------------------------------------------------


def test_normalize_api_error_401_returns_auth_error() -> None:
    exc = _openai_status(401, "Invalid API key")
    result = normalize_api_error(exc)
    assert isinstance(result, AuthError)
    assert result.status_code == 401


def test_normalize_api_error_403_returns_auth_error() -> None:
    exc = _anthropic_status(403, "Forbidden")
    result = normalize_api_error(exc)
    assert isinstance(result, AuthError)
    assert result.status_code == 403


def test_normalize_api_error_429_returns_rate_limit_error() -> None:
    exc = _openai_status(
        429,
        "Rate limit exceeded",
        headers={"Retry-After": "2.5"},
    )
    result = normalize_api_error(exc)
    assert isinstance(result, RateLimitError)
    assert result.status_code == 429
    assert result.retry_after_seconds == 2.5


def test_normalize_api_error_413_returns_context_length_error() -> None:
    exc = _anthropic_status(413, "Request too large")
    result = normalize_api_error(exc)
    assert isinstance(result, ContextLengthError)
    assert result.status_code == 413


def test_normalize_api_error_400_context_message_returns_context_length_error() -> None:
    exc = _openai_status(400, "This model's maximum context length is 8192 tokens")
    result = normalize_api_error(exc)
    assert isinstance(result, ContextLengthError)
    assert result.status_code == 400


def test_normalize_api_error_400_context_code_returns_context_length_error() -> None:
    resp = httpx.Response(400, request=_OPENAI_REQ, text="bad request")
    exc = openai.APIStatusError(
        "bad request",
        response=resp,
        body={"error": {"code": "context_length_exceeded"}},
    )

    result = normalize_api_error(exc)

    assert isinstance(result, ContextLengthError)
    assert result.status_code == 400


def test_normalize_api_error_400_other_returns_bad_request() -> None:
    exc = _openai_status(400, "Invalid request format")
    result = normalize_api_error(exc)
    assert isinstance(result, BadRequestError)
    assert result.status_code == 400


def test_normalize_api_error_400_param_validation_is_not_context_length() -> None:
    # Regression: "max_tokens" / "too long" in a 400 param-validation message must
    # NOT be misread as a context-window overflow (markers were too broad before).
    for message in (
        "max_tokens must be at most 4096",
        "parameter 'name' value is too long",
    ):
        result = normalize_api_error(_openai_status(400, message))
        assert isinstance(result, BadRequestError), message
        assert not isinstance(result, ContextLengthError), message


def test_normalize_api_error_500_returns_api_status_error() -> None:
    exc = _openai_status(500, "Internal server error")
    result = normalize_api_error(exc)
    assert isinstance(result, APIStatusError)
    assert result.status_code == 500


def test_normalize_api_error_timeout_openai() -> None:
    exc = openai.APITimeoutError(request=_OPENAI_REQ)
    result = normalize_api_error(exc)
    assert isinstance(result, TimeoutError)
    assert result.status_code is None


def test_normalize_api_error_timeout_anthropic() -> None:
    exc = anthropic.APITimeoutError(request=_ANTHROPIC_REQ)
    result = normalize_api_error(exc)
    assert isinstance(result, TimeoutError)
    assert result.status_code is None


def test_normalize_api_error_connection_openai() -> None:
    exc = openai.APIConnectionError(request=_OPENAI_REQ)
    result = normalize_api_error(exc)
    assert isinstance(result, APIConnectionError)
    assert result.status_code is None


def test_normalize_api_error_connection_anthropic() -> None:
    exc = anthropic.APIConnectionError(request=_ANTHROPIC_REQ)
    result = normalize_api_error(exc)
    assert isinstance(result, APIConnectionError)
    assert result.status_code is None


def test_normalize_api_error_all_subclass_llm_error() -> None:
    """Every normalized error is a subclass of LlmError."""
    errors = [
        normalize_api_error(_openai_status(401)),
        normalize_api_error(_openai_status(403)),
        normalize_api_error(_openai_status(429)),
        normalize_api_error(_anthropic_status(413)),
        normalize_api_error(_openai_status(400, "context length exceeded")),
        normalize_api_error(_openai_status(400, "bad format")),
        normalize_api_error(_openai_status(500)),
        normalize_api_error(openai.APITimeoutError(request=_OPENAI_REQ)),
        normalize_api_error(openai.APIConnectionError(request=_OPENAI_REQ)),
    ]
    for err in errors:
        assert isinstance(err, LlmError), f"{type(err)} is not a subclass of LlmError"


# ---------------------------------------------------------------------------
# Client-level error normalization — monkeypatch integration tests
# ---------------------------------------------------------------------------


async def test_openai_client_normalizes_vendor_error(monkeypatch) -> None:
    """The OpenAI client converts a vendor exception into our LlmError hierarchy."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    client = create_client("openai@gpt-5.5")

    vendor_exc = _openai_status(429, "rate limited")

    class _FakeCompletions:
        create = AsyncMock(side_effect=vendor_exc)

    class _FakeChat:
        completions = _FakeCompletions()

    class _FakeSDKClient:
        chat = _FakeChat()

    monkeypatch.setattr(client, "client", _FakeSDKClient())

    with pytest.raises(RateLimitError) as exc_info:
        await client.create_chat_completion([{"role": "user", "content": "hi"}])

    assert exc_info.value.status_code == 429
    assert exc_info.value.__cause__ is vendor_exc


async def test_anthropic_client_normalizes_vendor_error(monkeypatch) -> None:
    """The Anthropic client converts a vendor exception into our LlmError hierarchy."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    client = create_client("anthropic@claude-opus-4-8")

    vendor_exc = _anthropic_status(401, "invalid key")

    class _FakeMessages:
        create = AsyncMock(side_effect=vendor_exc)

    class _FakeSDKClient:
        messages = _FakeMessages()

    monkeypatch.setattr(client, "client", _FakeSDKClient())

    with pytest.raises(AuthError) as exc_info:
        await client.create_chat_completion([{"role": "user", "content": "hi"}])

    assert exc_info.value.status_code == 401
    assert exc_info.value.__cause__ is vendor_exc


async def test_anthropic_client_marks_static_prefix_for_prompt_cache(
    monkeypatch,
) -> None:
    """System + tools are sent in Anthropic's cacheable block form."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    client = create_client("anthropic@claude-opus-4-8")
    captured: dict[str, object] = {}

    class _FakeMessages:
        async def create(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                stop_reason="end_turn",
                usage=SimpleNamespace(
                    input_tokens=10,
                    output_tokens=2,
                    cache_read_input_tokens=None,
                ),
                content=[SimpleNamespace(type="text", text="ok")],
            )

    class _FakeSDKClient:
        messages = _FakeMessages()

    monkeypatch.setattr(client, "client", _FakeSDKClient())
    tool = {
        "type": "function",
        "function": {
            "name": "search",
            "description": "Search",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    }

    await client.create_chat_completion(
        [
            {"role": "system", "content": "Be precise."},
            {"role": "user", "content": "hi"},
        ],
        tools=[tool],
    )

    assert captured["system"] == [
        {
            "type": "text",
            "text": "Be precise.",
            "cache_control": {"type": "ephemeral"},
        }
    ]
    tools = captured["tools"]
    assert isinstance(tools, list)
    assert tools[-1]["cache_control"] == {"type": "ephemeral"}
    messages = captured["messages"]
    assert isinstance(messages, list)
    assert messages[-1]["content"] == [
        {
            "type": "text",
            "text": "hi",
            "cache_control": {"type": "ephemeral"},
        }
    ]


# ---------------------------------------------------------------------------
# Wall #2: Streaming — converter and client tests
# ---------------------------------------------------------------------------


def _make_openai_chunk(
    content: str | None = None,
    reasoning_content: str | None = None,
    tool_calls: list[SimpleNamespace] | None = None,
    finish_reason: str | None = None,
    usage: Any = None,
) -> SimpleNamespace:
    """Build a minimal fake OpenAI ChatCompletionChunk."""
    delta = SimpleNamespace(
        content=content,
        reasoning_content=reasoning_content,
        tool_calls=tool_calls,
    )
    choice = SimpleNamespace(delta=delta, finish_reason=finish_reason)
    return SimpleNamespace(choices=[choice], usage=usage)


async def _aiter(items):
    """Convert a plain list into an async iterable for tests."""
    for item in items:
        yield item


async def test_openai_converter_stream_yields_text_deltas() -> None:
    """Text deltas arrive in order as StreamEvent(type='text')."""
    converter = OpenAICompliantMessageConverter()
    chunks = [
        _make_openai_chunk(content="Hello"),
        _make_openai_chunk(content=" world"),
        _make_openai_chunk(finish_reason="stop"),
    ]

    events = []
    async for event in converter.convert_stream(_aiter(chunks)):
        events.append(event)

    text_events = [e for e in events if e.type == "text"]
    assert [e.delta for e in text_events] == ["Hello", " world"]
    assert [e.partial.content for e in text_events if e.partial] == [
        "Hello",
        "Hello world",
    ]
    assert [e.type for e in events if e.type in {"text_start", "text_end"}] == [
        "text_start",
        "text_end",
    ]
    assert [
        e.content_index
        for e in events
        if e.type in {"text_start", "text_delta", "text", "text_end"}
    ] == [0, 0, 0, 0, 0, 0]

    done_events = [e for e in events if e.type == "done"]
    assert len(done_events) == 1
    assert done_events[0].response is not None
    assert done_events[0].response.choices[0].message.content == "Hello world"
    assert done_events[0].partial == done_events[0].response.choices[0].message


async def test_openai_converter_tool_only_stream_does_not_emit_text_start() -> None:
    """A tool-only OpenAI stream must not open an empty text block."""
    converter = OpenAICompliantMessageConverter()
    tc0 = SimpleNamespace(
        index=0,
        id="call_abc",
        function=SimpleNamespace(name="get_weather", arguments='{"city":"Paris"}'),
    )
    chunks = [_make_openai_chunk(tool_calls=[tc0], finish_reason="tool_calls")]

    events = [event async for event in converter.convert_stream(_aiter(chunks))]

    assert "text_start" not in [event.type for event in events]
    assert "text_end" not in [event.type for event in events]
    tool_events = [event for event in events if event.type.startswith("tool_call_")]
    assert [event.type for event in tool_events] == [
        "tool_call_start",
        "tool_call_delta",
        "tool_call_end",
    ]
    assert [event.content_index for event in tool_events] == [0, 0, 0]


async def test_openai_converter_stream_assembles_split_tool_calls() -> None:
    """Tool-call JSON arriving in fragments is reassembled into a complete call."""
    converter = OpenAICompliantMessageConverter()

    # Simulate a tool call split across 3 chunks (id in chunk 0, name in chunk 1,
    # arguments split across chunks 1 and 2).
    tc0 = SimpleNamespace(
        index=0,
        id="call_abc",
        function=SimpleNamespace(name="get_weather", arguments=""),
    )
    tc1 = SimpleNamespace(
        index=0,
        id=None,
        function=SimpleNamespace(name=None, arguments='{"city":'),
    )
    tc2 = SimpleNamespace(
        index=0,
        id=None,
        function=SimpleNamespace(name=None, arguments='"Paris"}'),
    )

    chunks = [
        _make_openai_chunk(content="Sure! ", tool_calls=[tc0]),
        _make_openai_chunk(tool_calls=[tc1]),
        _make_openai_chunk(tool_calls=[tc2], finish_reason="tool_calls"),
    ]

    events = []
    async for event in converter.convert_stream(_aiter(chunks)):
        events.append(event)

    done = next(e for e in events if e.type == "done")
    assert done.response is not None
    tool_calls = done.response.choices[0].message.tool_calls
    assert tool_calls is not None
    assert len(tool_calls) == 1
    assert tool_calls[0].function.name == "get_weather"
    # Arguments must be valid complete JSON.
    parsed = json.loads(tool_calls[0].function.arguments)
    assert parsed == {"city": "Paris"}

    # Text deltas should also arrive.
    text_events = [e for e in events if e.type == "text"]
    assert text_events[0].delta == "Sure! "
    assert text_events[0].partial is not None
    assert text_events[0].partial.content == "Sure! "

    tool_delta = next(e for e in events if e.type == "tool_call_delta")
    assert tool_delta.partial is not None
    assert tool_delta.tool_call_id == "call_abc"
    assert tool_delta.tool_name == "get_weather"
    assert tool_delta.partial.tool_calls is not None
    assert tool_delta.partial.tool_calls[0].function.arguments == '{"city":'
    tool_events = [event for event in events if event.type.startswith("tool_call_")]
    assert [event.content_index for event in tool_events] == [1, 1, 1, 1]

    # done.response content matches accumulated text.
    assert done.response.choices[0].message.content == "Sure! "
    assert done.partial == done.response.choices[0].message


async def test_openai_converter_stream_done_response_matches_non_streaming() -> None:
    """The assembled done.response matches convert_response output for the same data."""
    converter = OpenAICompliantMessageConverter()
    chunks = [
        _make_openai_chunk(content="Done"),
        _make_openai_chunk(finish_reason="stop"),
    ]

    events = []
    async for event in converter.convert_stream(_aiter(chunks)):
        events.append(event)

    done = next(e for e in events if e.type == "done")
    assert done.response is not None
    assert done.response.choices[0].message.content == "Done"
    assert isinstance(done.response, CompletionResponse)


async def test_openai_converter_stream_repeated_tool_id_and_name_not_duplicated() -> (
    None
):
    """Gateways that repeat id/name on every chunk must not concatenate them."""
    converter = OpenAICompliantMessageConverter()
    # Some OpenAI-compatible gateways repeat the identifier on each delta.
    chunks = [
        _make_openai_chunk(
            tool_calls=[
                SimpleNamespace(
                    index=0,
                    id="call_read_1",
                    function=SimpleNamespace(name="read", arguments='{"path":'),
                )
            ]
        ),
        _make_openai_chunk(
            tool_calls=[
                SimpleNamespace(
                    index=0,
                    id="call_read_1",
                    function=SimpleNamespace(name="read", arguments='"a.py"}'),
                )
            ]
        ),
        _make_openai_chunk(finish_reason="tool_calls"),
    ]

    events = [event async for event in converter.convert_stream(_aiter(chunks))]

    done = next(e for e in events if e.type == "done")
    assert done.response is not None
    tool_calls = done.response.choices[0].message.tool_calls
    assert tool_calls is not None
    assert tool_calls[0].id == "call_read_1"
    assert tool_calls[0].function.name == "read"
    assert json.loads(tool_calls[0].function.arguments) == {"path": "a.py"}
    # The start event is not the only place the name shows up intact.
    tool_end = next(e for e in events if e.type == "tool_call_end")
    assert tool_end.tool_name == "read"


async def test_openai_converter_stream_tool_call_without_index() -> None:
    """A gateway that omits ``index`` must not crash the ordered assembly."""
    converter = OpenAICompliantMessageConverter()
    chunks = [
        # No ``index`` attribute at all on the first delta.
        _make_openai_chunk(
            tool_calls=[
                SimpleNamespace(
                    id="call_1",
                    function=SimpleNamespace(name="read", arguments='{"path":'),
                )
            ]
        ),
        _make_openai_chunk(
            tool_calls=[
                SimpleNamespace(
                    index=None,
                    id=None,
                    function=SimpleNamespace(name=None, arguments='"b.py"}'),
                )
            ]
        ),
        _make_openai_chunk(finish_reason="tool_calls"),
    ]

    events = [event async for event in converter.convert_stream(_aiter(chunks))]

    done = next(e for e in events if e.type == "done")
    assert done.response is not None
    tool_calls = done.response.choices[0].message.tool_calls
    assert tool_calls is not None
    assert tool_calls[0].function.name == "read"
    assert json.loads(tool_calls[0].function.arguments) == {"path": "b.py"}


async def test_openai_converter_stream_parses_usage_chunk() -> None:
    """A terminal usage chunk populates ``done.response.usage``."""
    converter = OpenAICompliantMessageConverter()

    usage = SimpleNamespace(
        model_dump=lambda **_kwargs: {
            "prompt_tokens": 11,
            "completion_tokens": 5,
            "total_tokens": 16,
        }
    )
    chunks = [
        _make_openai_chunk(content="Hi"),
        _make_openai_chunk(finish_reason="stop"),
        _make_openai_chunk(usage=usage),
    ]

    events = [event async for event in converter.convert_stream(_aiter(chunks))]

    done = next(e for e in events if e.type == "done")
    assert done.response is not None
    assert done.response.usage is not None
    assert done.response.usage.prompt_tokens == 11
    assert done.response.usage.completion_tokens == 5
    assert done.response.usage.total_tokens == 16


def test_openai_responses_converter_request_and_tool_shape() -> None:
    """Responses uses instructions, input items, and flat function tools."""
    converter = OpenAIResponsesConverter()
    messages = [
        {"role": "system", "content": "You are terse."},
        {"role": "user", "content": "Hello"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"city":"SF"}',
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": '{"ok":true}'},
    ]
    tool = ToolSpec(
        function=ToolFunction(
            name="get_weather",
            description="Get weather",
            parameters={"type": "object", "properties": {}},
        )
    )

    instructions, input_items = converter.convert_request(messages)
    tools = converter.convert_tool_spec([tool])

    assert instructions == "You are terse."
    assert input_items == [
        {"role": "user", "content": "Hello"},
        {
            "type": "function_call",
            "call_id": "call_1",
            "name": "get_weather",
            "arguments": '{"city":"SF"}',
        },
        {
            "type": "function_call_output",
            "call_id": "call_1",
            "output": '{"ok":true}',
        },
    ]
    assert tools == [
        {
            "type": "function",
            "name": "get_weather",
            "description": "Get weather",
            "parameters": {"type": "object", "properties": {}},
            "strict": None,
        }
    ]


async def test_openai_responses_converter_streams_text_and_tool_items() -> None:
    """Responses output items map to ordered content_index stream blocks."""
    converter = OpenAIResponsesConverter()
    stream_events = [
        SimpleNamespace(
            type="response.output_item.added",
            output_index=0,
            item=SimpleNamespace(type="message"),
        ),
        SimpleNamespace(
            type="response.output_text.delta",
            output_index=0,
            delta="Let me check.",
        ),
        SimpleNamespace(
            type="response.output_item.done",
            output_index=0,
            item=SimpleNamespace(
                type="message",
                content=[
                    SimpleNamespace(type="output_text", text="Let me check."),
                ],
            ),
        ),
        SimpleNamespace(
            type="response.output_item.added",
            output_index=1,
            item=SimpleNamespace(
                type="function_call",
                call_id="call_1",
                name="get_weather",
                arguments="",
            ),
        ),
        SimpleNamespace(
            type="response.function_call_arguments.delta",
            output_index=1,
            delta='{"city":',
        ),
        SimpleNamespace(
            type="response.function_call_arguments.delta",
            output_index=1,
            delta='"SF"}',
        ),
        SimpleNamespace(
            type="response.output_item.done",
            output_index=1,
            item=SimpleNamespace(
                type="function_call",
                call_id="call_1",
                name="get_weather",
                arguments='{"city":"SF"}',
            ),
        ),
        SimpleNamespace(
            type="response.completed",
            response=SimpleNamespace(
                status="completed",
                output=[
                    SimpleNamespace(
                        type="message",
                        content=[
                            SimpleNamespace(
                                type="output_text",
                                text="Let me check.",
                            ),
                        ],
                    ),
                    SimpleNamespace(
                        type="function_call",
                        call_id="call_1",
                        name="get_weather",
                        arguments='{"city":"SF"}',
                    ),
                ],
                usage=SimpleNamespace(
                    input_tokens=7,
                    output_tokens=5,
                    total_tokens=12,
                    input_tokens_details=SimpleNamespace(cached_tokens=2),
                    output_tokens_details=SimpleNamespace(reasoning_tokens=1),
                ),
            ),
        ),
    ]

    events = [event async for event in converter.convert_stream(_aiter(stream_events))]

    assert [
        (event.type, event.content_index)
        for event in events
        if event.type
        in {
            "text_start",
            "text_delta",
            "text",
            "text_end",
            "tool_call_start",
            "tool_call_delta",
            "tool_call_end",
        }
    ] == [
        ("text_start", 0),
        ("text_delta", 0),
        ("text", 0),
        ("text_end", 0),
        ("tool_call_start", 1),
        ("tool_call_delta", 1),
        ("tool_call_delta", 1),
        ("tool_call_end", 1),
    ]
    done = next(event for event in events if event.type == "done")
    assert done.response is not None
    assert done.response.choices[0].message.content == "Let me check."
    assert done.response.choices[0].finish_reason == FinishReason.TOOL_CALLS
    tool_calls = done.response.choices[0].message.tool_calls
    assert tool_calls is not None
    assert tool_calls[0].id == "call_1"
    assert json.loads(tool_calls[0].function.arguments) == {"city": "SF"}
    assert done.response.usage is not None
    assert done.response.usage.prompt_tokens == 7
    assert done.response.usage.prompt_tokens_details is not None
    assert done.response.usage.prompt_tokens_details.cached_tokens == 2
    assert done.response.usage.completion_tokens_details is not None
    assert done.response.usage.completion_tokens_details.reasoning_tokens == 1


async def test_openai_responses_provider_streams_via_responses_api() -> None:
    """The Responses provider is independent from Chat Completions."""
    client = create_client("openai-responses@gpt-5.5", api_key="test-key")
    captured: dict[str, object] = {}
    stream_events = [
        SimpleNamespace(
            type="response.output_item.added",
            output_index=0,
            item=SimpleNamespace(type="message"),
        ),
        SimpleNamespace(
            type="response.output_text.delta",
            output_index=0,
            delta="Hi",
        ),
        SimpleNamespace(
            type="response.output_item.done",
            output_index=0,
            item=SimpleNamespace(
                type="message",
                content=[SimpleNamespace(type="output_text", text="Hi")],
            ),
        ),
        SimpleNamespace(
            type="response.completed",
            response=SimpleNamespace(
                status="completed",
                output=[
                    SimpleNamespace(
                        type="message",
                        content=[SimpleNamespace(type="output_text", text="Hi")],
                    )
                ],
                usage=SimpleNamespace(
                    input_tokens=1,
                    output_tokens=1,
                    total_tokens=2,
                    input_tokens_details=SimpleNamespace(cached_tokens=0),
                    output_tokens_details=SimpleNamespace(reasoning_tokens=0),
                ),
            ),
        ),
    ]

    class _FakeResponses:
        async def create(self, **kwargs):
            captured.update(kwargs)
            return _aiter(stream_events)

    client.client = SimpleNamespace(responses=_FakeResponses())

    events = [
        event
        async for event in client.stream_chat_completion(
            [
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": "Say hi"},
            ],
            tools=[
                ToolSpec(
                    function=ToolFunction(
                        name="noop",
                        description="No-op",
                        parameters={"type": "object", "properties": {}},
                    )
                )
            ],
        )
    ]

    assert captured["model"] == "gpt-5.5"
    assert captured["stream"] is True
    assert captured["instructions"] == "Be brief."
    assert captured["input"] == [{"role": "user", "content": "Say hi"}]
    assert captured["tools"] == [
        {
            "type": "function",
            "name": "noop",
            "description": "No-op",
            "parameters": {"type": "object", "properties": {}},
            "strict": None,
        }
    ]
    done = next(event for event in events if event.type == "done")
    assert done.response is not None
    assert done.response.choices[0].message.content == "Hi"


@pytest.mark.parametrize(
    "failure_event",
    [
        SimpleNamespace(
            type="response.failed",
            response=SimpleNamespace(
                status="failed",
                error=SimpleNamespace(code="server_error", message="boom"),
            ),
        ),
        SimpleNamespace(type="error", code="stream_error", message="boom"),
    ],
    ids=["response.failed", "error"],
)
async def test_openai_responses_provider_stream_failure_emits_error_not_done(
    failure_event,
) -> None:
    """A failed Responses stream must not be taped as a normal assistant turn."""
    client = create_client("openai-responses@gpt-5.5", api_key="test-key")
    stream_events = [
        SimpleNamespace(
            type="response.output_item.added",
            output_index=0,
            item=SimpleNamespace(type="message"),
        ),
        SimpleNamespace(
            type="response.output_text.delta",
            output_index=0,
            delta="partial",
        ),
        failure_event,
    ]

    class _FakeResponses:
        async def create(self, **_kwargs):
            return _aiter(stream_events)

    client.client = SimpleNamespace(responses=_FakeResponses())

    events = [
        event
        async for event in client.stream_chat_completion(
            [{"role": "user", "content": "hi"}]
        )
    ]

    assert "done" not in [event.type for event in events]
    assert events[-1].type == "error"
    error = events[-1].error
    assert error is not None
    assert "boom" in error.message


@pytest.mark.parametrize(
    ("reason", "expected"),
    [
        ("max_output_tokens", FinishReason.LENGTH),
        ("content_filter", FinishReason.CONTENT_FILTER),
        ("steered", FinishReason.ERROR),
        ("max_messages", FinishReason.ERROR),
        (None, FinishReason.ERROR),
    ],
)
async def test_openai_responses_incomplete_preserves_reason_in_both_modes(
    reason: str | None, expected: FinishReason
) -> None:
    converter = OpenAIResponsesConverter()
    header = [
        SimpleNamespace(
            type="response.output_item.added",
            output_index=0,
            item=SimpleNamespace(type="message"),
        ),
        SimpleNamespace(
            type="response.output_text.delta",
            output_index=0,
            delta="partial",
        ),
    ]
    response = SimpleNamespace(
        status="incomplete",
        incomplete_details=SimpleNamespace(reason=reason),
        output=[
            SimpleNamespace(
                type="message",
                content=[SimpleNamespace(type="output_text", text="partial")],
            )
        ],
    )
    terminal = SimpleNamespace(type="response.incomplete", response=response)
    events = [
        event async for event in converter.convert_stream(_aiter([*header, terminal]))
    ]
    done = events[-1]
    assert done.type == "done"
    assert done.response is not None
    assert done.response == converter.convert_response(response)
    choice = done.response.choices[0]
    assert choice.finish_reason == expected
    assert choice.finish_reason_detail == (reason or "incomplete")
    assert choice.message.content == "partial"

    if reason is None:
        terminal = SimpleNamespace(type="response.incomplete")
        events = [
            event
            async for event in converter.convert_stream(_aiter([*header, terminal]))
        ]
        assert events[-1].response == done.response


async def test_openai_responses_provider_creates_via_responses_api() -> None:
    """Non-streaming Responses calls normalize into CompletionResponse."""
    client = create_client("openai-responses@gpt-5.5", api_key="test-key")
    captured: dict[str, object] = {}

    class _FakeResponses:
        async def create(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                status="completed",
                output=[
                    SimpleNamespace(
                        type="message",
                        content=[SimpleNamespace(type="output_text", text="Done")],
                    )
                ],
                usage=SimpleNamespace(
                    input_tokens=2,
                    output_tokens=1,
                    total_tokens=3,
                    input_tokens_details=SimpleNamespace(cached_tokens=0),
                    output_tokens_details=SimpleNamespace(reasoning_tokens=0),
                ),
            )

    client.client = SimpleNamespace(responses=_FakeResponses())

    response = await client.create_chat_completion(
        [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Finish"},
        ]
    )

    assert captured["model"] == "gpt-5.5"
    assert "stream" not in captured
    assert captured["instructions"] == "Be brief."
    assert captured["input"] == [{"role": "user", "content": "Finish"}]
    assert response.choices[0].finish_reason == FinishReason.STOP
    assert response.choices[0].message.content == "Done"
    assert response.usage is not None
    assert response.usage.total_tokens == 3


def test_openai_responses_converter_response_refusal_and_reasoning() -> None:
    """convert_response captures refusal text and reasoning summary parts."""
    converter = OpenAIResponsesConverter()
    response = SimpleNamespace(
        status="completed",
        output=[
            SimpleNamespace(
                type="reasoning",
                summary=[SimpleNamespace(text="Thinking hard.")],
            ),
            SimpleNamespace(
                type="message",
                content=[SimpleNamespace(type="refusal", refusal="I can't help.")],
            ),
        ],
        usage=None,
    )

    normalized = converter.convert_response(response)

    message = normalized.choices[0].message
    assert message.content is None
    assert message.refusal == "I can't help."
    assert message.reasoning_content == "Thinking hard."
    assert normalized.usage is None


def test_openai_responses_converter_status_maps_finish_reason() -> None:
    """Failed and cancelled statuses map to an error finish reason."""
    converter = OpenAIResponsesConverter()

    def _response(status: str) -> SimpleNamespace:
        return SimpleNamespace(
            status=status,
            output=[
                SimpleNamespace(
                    type="message",
                    content=[SimpleNamespace(type="output_text", text="partial")],
                )
            ],
            usage=None,
        )

    assert (
        converter.convert_response(_response("failed")).choices[0].finish_reason
        == FinishReason.ERROR
    )
    assert (
        converter.convert_response(_response("cancelled")).choices[0].finish_reason
        == FinishReason.ERROR
    )


async def test_openai_responses_converter_streams_reasoning_summary() -> None:
    """Reasoning items stream thinking_start/delta/end with a reasoning alias."""
    converter = OpenAIResponsesConverter()
    stream_events = [
        SimpleNamespace(
            type="response.output_item.added",
            output_index=0,
            item=SimpleNamespace(type="reasoning"),
        ),
        SimpleNamespace(
            type="response.reasoning_summary_text.delta",
            output_index=0,
            delta="Plan: ",
        ),
        SimpleNamespace(
            type="response.reasoning_summary_text.delta",
            output_index=0,
            delta="do it.",
        ),
        SimpleNamespace(
            type="response.output_item.done",
            output_index=0,
            item=SimpleNamespace(type="reasoning"),
        ),
        SimpleNamespace(
            type="response.completed",
            response=SimpleNamespace(
                status="completed",
                output=[
                    SimpleNamespace(
                        type="reasoning",
                        summary=[SimpleNamespace(text="Plan: do it.")],
                    )
                ],
                usage=None,
            ),
        ),
    ]

    events = [event async for event in converter.convert_stream(_aiter(stream_events))]

    assert [
        (event.type, event.content_index)
        for event in events
        if event.type
        in {"thinking_start", "thinking_delta", "reasoning", "thinking_end"}
    ] == [
        ("thinking_start", 0),
        ("thinking_delta", 0),
        ("reasoning", 0),
        ("thinking_delta", 0),
        ("reasoning", 0),
        ("thinking_end", 0),
    ]
    done = next(event for event in events if event.type == "done")
    assert done.response is not None
    assert done.response.choices[0].message.reasoning_content == "Plan: do it."
    assert done.response.choices[0].finish_reason == FinishReason.STOP


async def test_anthropic_converter_stream_yields_text_and_assembles_tool_call() -> None:
    """Anthropic SSE events produce ordered text deltas and complete tool-call JSON."""

    async def _anthropic_events():
        yield SimpleNamespace(
            type="message_start",
            message=SimpleNamespace(usage=SimpleNamespace(input_tokens=10)),
        )
        # Text block
        yield SimpleNamespace(
            type="content_block_start",
            index=0,
            content_block=SimpleNamespace(type="text"),
        )
        yield SimpleNamespace(
            type="content_block_delta",
            index=0,
            delta=SimpleNamespace(type="text_delta", text="Let me check"),
        )
        yield SimpleNamespace(type="content_block_stop", index=0)
        # Tool-use block
        yield SimpleNamespace(
            type="content_block_start",
            index=1,
            content_block=SimpleNamespace(
                type="tool_use", id="call_xyz", name="get_weather"
            ),
        )
        yield SimpleNamespace(
            type="content_block_delta",
            index=1,
            delta=SimpleNamespace(type="input_json_delta", partial_json='{"city":'),
        )
        yield SimpleNamespace(
            type="content_block_delta",
            index=1,
            delta=SimpleNamespace(type="input_json_delta", partial_json='"London"}'),
        )
        yield SimpleNamespace(type="content_block_stop", index=1)
        # message_delta (stop_reason + usage)
        yield SimpleNamespace(
            type="message_delta",
            delta=SimpleNamespace(stop_reason="tool_use"),
            usage=SimpleNamespace(output_tokens=20, cache_read_input_tokens=None),
        )
        yield SimpleNamespace(type="message_stop")

    converter = AnthropicConverter()
    events = []
    async for event in converter.convert_stream(_anthropic_events()):
        events.append(event)

    text_events = [e for e in events if e.type == "text"]
    assert len(text_events) == 1
    assert text_events[0].delta == "Let me check"
    assert text_events[0].partial is not None
    assert text_events[0].partial.content == "Let me check"
    assert [e.type for e in events if e.type in {"text_start", "text_end"}] == [
        "text_start",
        "text_end",
    ]
    assert [
        e.content_index
        for e in events
        if e.type in {"text_start", "text_delta", "text", "text_end"}
    ] == [0, 0, 0, 0]

    done_events = [e for e in events if e.type == "done"]
    assert len(done_events) == 1
    done = done_events[0]
    assert done.response is not None
    assert done.response.choices[0].message.content == "Let me check"
    assert done.partial == done.response.choices[0].message

    tool_calls = done.response.choices[0].message.tool_calls
    assert tool_calls is not None
    assert len(tool_calls) == 1
    assert tool_calls[0].function.name == "get_weather"
    parsed = json.loads(tool_calls[0].function.arguments)
    assert parsed == {"city": "London"}

    tool_delta = next(e for e in events if e.type == "tool_call_delta")
    assert tool_delta.partial is not None
    assert tool_delta.partial.tool_calls is not None
    assert tool_delta.partial.tool_calls[0].function.arguments == '{"city":'
    tool_events = [event for event in events if event.type.startswith("tool_call_")]
    assert [event.content_index for event in tool_events] == [1, 1, 1, 1]

    assert done.response.usage is not None
    assert done.response.usage.prompt_tokens == 10
    assert done.response.usage.completion_tokens == 20


async def test_anthropic_converter_stream_captures_thinking_signature() -> None:
    """Anthropic signature_delta is preserved on the assembled assistant message."""

    async def _anthropic_events():
        yield SimpleNamespace(
            type="message_start",
            message=SimpleNamespace(usage=SimpleNamespace(input_tokens=10)),
        )
        yield SimpleNamespace(
            type="content_block_start",
            index=0,
            content_block=SimpleNamespace(type="thinking"),
        )
        yield SimpleNamespace(
            type="content_block_delta",
            index=0,
            delta=SimpleNamespace(type="thinking_delta", thinking="Need tool."),
        )
        yield SimpleNamespace(
            type="content_block_delta",
            index=0,
            delta=SimpleNamespace(type="signature_delta", signature="sig_stream"),
        )
        yield SimpleNamespace(type="content_block_stop", index=0)
        yield SimpleNamespace(
            type="content_block_start",
            index=1,
            content_block=SimpleNamespace(
                type="tool_use", id="call_xyz", name="search"
            ),
        )
        yield SimpleNamespace(
            type="content_block_delta",
            index=1,
            delta=SimpleNamespace(type="input_json_delta", partial_json='{"q":"x"}'),
        )
        yield SimpleNamespace(type="content_block_stop", index=1)
        yield SimpleNamespace(
            type="message_delta",
            delta=SimpleNamespace(stop_reason="tool_use"),
            usage=SimpleNamespace(output_tokens=20),
        )
        yield SimpleNamespace(type="message_stop")

    converter = AnthropicConverter()
    done = None
    async for event in converter.convert_stream(_anthropic_events()):
        if event.type == "done":
            done = event

    assert done is not None and done.response is not None
    message = done.response.choices[0].message
    assert message.reasoning_content == "Need tool."
    assert message.reasoning_signature == "sig_stream"
    assert message.tool_calls is not None
    _, rebuilt = converter.convert_request([message], include_thinking=True)
    assert rebuilt[0]["content"][0] == {
        "type": "thinking",
        "thinking": "Need tool.",
        "signature": "sig_stream",
    }
    assert rebuilt[0]["content"][1]["type"] == "tool_use"


async def test_anthropic_stream_captures_cache_tokens_from_message_start() -> None:
    """cache_read_input_tokens is reported in message_start, not message_delta."""

    async def _events():
        yield SimpleNamespace(
            type="message_start",
            message=SimpleNamespace(
                usage=SimpleNamespace(input_tokens=100, cache_read_input_tokens=80)
            ),
        )
        yield SimpleNamespace(
            type="content_block_start",
            index=0,
            content_block=SimpleNamespace(type="text"),
        )
        yield SimpleNamespace(
            type="content_block_delta",
            index=0,
            delta=SimpleNamespace(type="text_delta", text="hi"),
        )
        yield SimpleNamespace(type="content_block_stop", index=0)
        # message_delta carries only output_tokens — no cache field here.
        yield SimpleNamespace(
            type="message_delta",
            delta=SimpleNamespace(stop_reason="end_turn"),
            usage=SimpleNamespace(output_tokens=5),
        )
        yield SimpleNamespace(type="message_stop")

    converter = AnthropicConverter()
    done = None
    async for event in converter.convert_stream(_events()):
        if event.type == "done":
            done = event

    assert done is not None and done.response is not None
    usage = done.response.usage
    assert usage is not None
    assert usage.prompt_tokens == 180
    assert usage.completion_tokens == 5
    assert usage.prompt_tokens_details is not None
    assert usage.prompt_tokens_details.cached_tokens == 80


async def test_anthropic_stream_captures_cache_write_tokens_from_message_start() -> (
    None
):
    """cache_creation_input_tokens is read in message_start and folded into prompt."""

    async def _events():
        yield SimpleNamespace(
            type="message_start",
            message=SimpleNamespace(
                usage=SimpleNamespace(
                    input_tokens=10,
                    cache_read_input_tokens=70,
                    cache_creation_input_tokens=20,
                )
            ),
        )
        yield SimpleNamespace(
            type="message_delta",
            delta=SimpleNamespace(stop_reason="end_turn"),
            usage=SimpleNamespace(output_tokens=5),
        )
        yield SimpleNamespace(type="message_stop")

    converter = AnthropicConverter()
    done = None
    async for event in converter.convert_stream(_events()):
        if event.type == "done":
            done = event

    assert done is not None and done.response is not None
    usage = done.response.usage
    assert usage is not None
    assert usage.prompt_tokens == 100
    assert usage.total_tokens == 105
    assert usage.prompt_tokens_details is not None
    assert usage.prompt_tokens_details.cached_tokens == 70
    assert usage.prompt_tokens_details.cache_write_tokens == 20


async def test_anthropic_stream_second_delta_without_usage_keeps_output_tokens() -> (
    None
):
    """A trailing message_delta with usage=None must not zero output_tokens."""

    async def _events():
        yield SimpleNamespace(
            type="message_start",
            message=SimpleNamespace(
                usage=SimpleNamespace(input_tokens=10, cache_read_input_tokens=5)
            ),
        )
        yield SimpleNamespace(
            type="message_delta",
            delta=SimpleNamespace(stop_reason="end_turn"),
            usage=SimpleNamespace(output_tokens=7),
        )
        yield SimpleNamespace(
            type="message_delta",
            delta=SimpleNamespace(stop_reason="end_turn"),
            usage=None,
        )
        yield SimpleNamespace(type="message_stop")

    converter = AnthropicConverter()
    done = None
    async for event in converter.convert_stream(_events()):
        if event.type == "done":
            done = event

    assert done is not None and done.response is not None
    usage = done.response.usage
    assert usage is not None
    assert usage.completion_tokens == 7
    assert usage.prompt_tokens == 15


async def test_anthropic_stream_delta_with_none_output_tokens_keeps_count() -> None:
    """A delta carrying usage but output_tokens=None must not zero the count."""

    async def _events():
        yield SimpleNamespace(
            type="message_start",
            message=SimpleNamespace(usage=SimpleNamespace(input_tokens=10)),
        )
        yield SimpleNamespace(
            type="message_delta",
            delta=SimpleNamespace(stop_reason="end_turn"),
            usage=SimpleNamespace(output_tokens=7),
        )
        yield SimpleNamespace(
            type="message_delta",
            delta=SimpleNamespace(stop_reason="end_turn"),
            usage=SimpleNamespace(output_tokens=None),
        )
        yield SimpleNamespace(type="message_stop")

    converter = AnthropicConverter()
    done = None
    async for event in converter.convert_stream(_events()):
        if event.type == "done":
            done = event

    assert done is not None and done.response is not None
    assert done.response.usage is not None
    assert done.response.usage.completion_tokens == 7


async def test_anthropic_stream_preserves_truncated_tool_call_args() -> None:
    """A stream cut off mid-tool-call keeps the raw partial args, not a fake {}."""

    async def _events():
        yield SimpleNamespace(
            type="message_start",
            message=SimpleNamespace(usage=SimpleNamespace(input_tokens=5)),
        )
        yield SimpleNamespace(
            type="content_block_start",
            index=0,
            content_block=SimpleNamespace(type="tool_use", id="c1", name="search"),
        )
        # Only the first fragment arrives before the stream is cut (max_tokens).
        yield SimpleNamespace(
            type="content_block_delta",
            index=0,
            delta=SimpleNamespace(type="input_json_delta", partial_json='{"q": "ca'),
        )
        yield SimpleNamespace(
            type="message_delta",
            delta=SimpleNamespace(stop_reason="max_tokens"),
            usage=SimpleNamespace(output_tokens=4096),
        )

    converter = AnthropicConverter()
    done = None
    async for event in converter.convert_stream(_events()):
        if event.type == "done":
            done = event

    assert done is not None and done.response is not None
    tool_calls = done.response.choices[0].message.tool_calls
    assert tool_calls is not None
    # Raw partial JSON is preserved (not silently turned into "{}").
    assert tool_calls[0].function.arguments == '{"q": "ca'
    with pytest.raises(json.JSONDecodeError):
        json.loads(tool_calls[0].function.arguments)


async def test_anthropic_tool_only_stream_does_not_emit_text_start() -> None:
    """A tool-only Anthropic stream must not open an empty text block."""

    async def _events():
        yield SimpleNamespace(
            type="message_start",
            message=SimpleNamespace(usage=SimpleNamespace(input_tokens=5)),
        )
        yield SimpleNamespace(
            type="content_block_start",
            index=0,
            content_block=SimpleNamespace(type="tool_use", id="c1", name="search"),
        )
        yield SimpleNamespace(
            type="content_block_delta",
            index=0,
            delta=SimpleNamespace(type="input_json_delta", partial_json='{"q":"x"}'),
        )
        yield SimpleNamespace(type="content_block_stop", index=0)
        yield SimpleNamespace(
            type="message_delta",
            delta=SimpleNamespace(stop_reason="tool_use"),
            usage=SimpleNamespace(output_tokens=3),
        )

    converter = AnthropicConverter()
    events = [event async for event in converter.convert_stream(_events())]

    assert "text_start" not in [event.type for event in events]
    assert "text_end" not in [event.type for event in events]
    tool_events = [event for event in events if event.type.startswith("tool_call_")]
    assert [event.type for event in tool_events] == [
        "tool_call_start",
        "tool_call_delta",
        "tool_call_end",
    ]
    assert [event.content_index for event in tool_events] == [0, 0, 0]


async def test_openai_stream_client_normalizes_vendor_error_mid_stream(
    monkeypatch,
) -> None:
    """A vendor error raised mid-stream is normalized to an LlmError subtype."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    client = create_client("openai@gpt-5.5")

    vendor_exc = _openai_status(429, "rate limited")

    async def _bad_stream():
        yield _make_openai_chunk(content="Hi")
        raise vendor_exc

    # Patch the SDK create to return our bad stream directly (already awaited)
    class _FakeCompletions:
        async def create(self, **_kwargs):
            return _bad_stream()

    class _FakeChat:
        completions = _FakeCompletions()

    class _FakeSDKClient:
        chat = _FakeChat()

    monkeypatch.setattr(client, "client", _FakeSDKClient())

    events = [
        event
        async for event in client.stream_chat_completion(
            [{"role": "user", "content": "hi"}]
        )
    ]

    assert [event.type for event in events] == [
        "stream_start",
        "text_start",
        "text_delta",
        "text",
        "error",
    ]
    error = events[-1].error
    assert error is not None
    assert error.error_type == "RateLimitError"
    assert error.status_code == 429
    assert isinstance(error.to_exception(), RateLimitError)


async def test_openai_stream_client_requests_and_parses_usage(monkeypatch) -> None:
    """The chat stream requests ``stream_options`` and parses the usage chunk."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    client = create_client("openai@gpt-5.5")

    captured: dict[str, Any] = {}
    usage = SimpleNamespace(
        model_dump=lambda **_kwargs: {
            "prompt_tokens": 7,
            "completion_tokens": 3,
            "total_tokens": 10,
        }
    )

    class _FakeCompletions:
        async def create(self, **kwargs):
            captured.update(kwargs)

            async def _stream():
                yield _make_openai_chunk(content="Hi")
                yield _make_openai_chunk(finish_reason="stop")
                yield _make_openai_chunk(usage=usage)

            return _stream()

    class _FakeChat:
        completions = _FakeCompletions()

    class _FakeSDKClient:
        chat = _FakeChat()

    monkeypatch.setattr(client, "client", _FakeSDKClient())

    events = [
        event
        async for event in client.stream_chat_completion(
            [{"role": "user", "content": "hi"}]
        )
    ]

    assert captured["stream_options"] == {"include_usage": True}
    done = next(event for event in events if event.type == "done")
    assert done.response is not None
    assert done.response.usage is not None
    assert done.response.usage.total_tokens == 10


async def test_openai_stream_client_retries_without_rejected_stream_options(
    monkeypatch,
) -> None:
    """A gateway rejecting ``stream_options`` must not break the turn."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    client = create_client("openai@gpt-5.5")

    calls: list[dict[str, Any]] = []

    class _FakeCompletions:
        async def create(self, **kwargs):
            calls.append(dict(kwargs))
            if len(calls) == 1:
                raise _openai_status(400, "unsupported parameter: stream_options")

            async def _stream():
                yield _make_openai_chunk(content="Hi")
                yield _make_openai_chunk(finish_reason="stop")

            return _stream()

    class _FakeChat:
        completions = _FakeCompletions()

    class _FakeSDKClient:
        chat = _FakeChat()

    monkeypatch.setattr(client, "client", _FakeSDKClient())

    events = [
        event
        async for event in client.stream_chat_completion(
            [{"role": "user", "content": "hi"}]
        )
    ]

    # First attempt carried stream_options, the retry dropped it.
    assert calls[0]["stream_options"] == {"include_usage": True}
    assert "stream_options" not in calls[1]
    assert [event.type for event in events][-1] == "done"
    assert client._stream_usage is False

    # The client remembers the rejection: later streams skip the field.
    [
        event
        async for event in client.stream_chat_completion(
            [{"role": "user", "content": "again"}]
        )
    ]
    assert len(calls) == 3
    assert "stream_options" not in calls[2]


async def test_anthropic_stream_client_normalizes_vendor_error_mid_stream(
    monkeypatch,
) -> None:
    """A vendor error mid-stream from Anthropic is normalized to an LlmError subtype."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    client = create_client("anthropic@claude-opus-4-8")

    vendor_exc = _anthropic_status(401, "invalid key")

    async def _bad_stream():
        yield SimpleNamespace(
            type="message_start",
            message=SimpleNamespace(usage=SimpleNamespace(input_tokens=1)),
        )
        raise vendor_exc

    class _FakeMessages:
        async def create(self, **_kwargs):
            return _bad_stream()

    class _FakeSDKClient:
        messages = _FakeMessages()

    monkeypatch.setattr(client, "client", _FakeSDKClient())

    events = [
        event
        async for event in client.stream_chat_completion(
            [{"role": "user", "content": "hi"}]
        )
    ]

    assert [event.type for event in events] == ["stream_start", "error"]
    error = events[-1].error
    assert error is not None
    assert error.error_type == "AuthError"
    assert error.status_code == 401


async def test_anthropic_stream_marks_static_prefix_for_prompt_cache(
    monkeypatch,
) -> None:
    """Streaming requests use the same Anthropic prompt-cache markers."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    client = create_client("anthropic@claude-opus-4-8")
    captured: dict[str, object] = {}

    async def _events():
        yield SimpleNamespace(
            type="message_start",
            message=SimpleNamespace(
                usage=SimpleNamespace(input_tokens=10, cache_read_input_tokens=None)
            ),
        )
        yield SimpleNamespace(
            type="content_block_start",
            index=0,
            content_block=SimpleNamespace(type="text"),
        )
        yield SimpleNamespace(
            type="content_block_delta",
            index=0,
            delta=SimpleNamespace(type="text_delta", text="ok"),
        )
        yield SimpleNamespace(type="content_block_stop", index=0)
        yield SimpleNamespace(
            type="message_delta",
            delta=SimpleNamespace(stop_reason="end_turn"),
            usage=SimpleNamespace(output_tokens=2),
        )
        yield SimpleNamespace(type="message_stop")

    class _FakeMessages:
        async def create(self, **kwargs):
            captured.update(kwargs)
            return _events()

    class _FakeSDKClient:
        messages = _FakeMessages()

    monkeypatch.setattr(client, "client", _FakeSDKClient())
    tool = {
        "type": "function",
        "function": {
            "name": "search",
            "description": "Search",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    }

    events = [
        event
        async for event in client.stream_chat_completion(
            [
                {"role": "system", "content": "Be precise."},
                {"role": "user", "content": "hi"},
            ],
            tools=[tool],
        )
    ]

    assert events[-1].type == "done"
    assert captured["stream"] is True
    assert captured["system"] == [
        {
            "type": "text",
            "text": "Be precise.",
            "cache_control": {"type": "ephemeral"},
        }
    ]
    tools = captured["tools"]
    assert isinstance(tools, list)
    assert tools[-1]["cache_control"] == {"type": "ephemeral"}
    messages = captured["messages"]
    assert isinstance(messages, list)
    assert messages[-1]["content"] == [
        {
            "type": "text",
            "text": "hi",
            "cache_control": {"type": "ephemeral"},
        }
    ]


# ---------------------------------------------------------------------------
# ProviderConfig — reasoning + max_tokens fields
# ---------------------------------------------------------------------------


def test_provider_config_accepts_reasoning_and_max_tokens() -> None:
    from sake.provider.types.provider_config import ProviderConfig

    cfg = ProviderConfig(reasoning="medium", max_tokens=8000)

    assert cfg.reasoning == ReasoningLevel.MEDIUM
    assert cfg.max_tokens == 8000


def test_provider_config_rejects_unknown_key() -> None:
    from sake.provider.types.provider_config import ProviderConfig

    with pytest.raises(ValidationError):
        ProviderConfig(reasoning="medium", typo_key="oops")


def test_provider_config_rejects_invalid_reasoning_value() -> None:
    from sake.provider.types.provider_config import ProviderConfig

    with pytest.raises(ValidationError):
        ProviderConfig(reasoning="ultra")


# ---------------------------------------------------------------------------
# request_options — Anthropic and OpenAI translation
# ---------------------------------------------------------------------------


def test_anthropic_request_options_none_reasoning_disabled(monkeypatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    client = create_client("anthropic@claude-opus-4-8")

    opts = client.request_options(reasoning=ReasoningLevel.NONE)

    assert opts == {"thinking": {"type": "disabled"}}


def test_anthropic_request_options_high_reasoning_returns_thinking_block(
    monkeypatch,
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    client = create_client("anthropic@claude-opus-4-8")

    opts = client.request_options(reasoning=ReasoningLevel.HIGH)

    assert opts == {
        "thinking": {"type": "adaptive", "display": "summarized"},
        "output_config": {"effort": "high"},
    }


def test_anthropic_request_options_max_tokens_passes_through(monkeypatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    client = create_client("anthropic@claude-opus-4-8")

    opts = client.request_options(reasoning=ReasoningLevel.NONE, max_tokens=8000)

    assert opts == {"thinking": {"type": "disabled"}, "max_tokens": 8000}


@pytest.mark.asyncio
async def test_google_create_maps_max_tokens_to_max_output_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    class _FakeModels:
        async def generate_content(self, **kwargs: Any) -> Any:
            captured.update(kwargs)
            return SimpleNamespace(
                candidates=[
                    SimpleNamespace(
                        content=SimpleNamespace(
                            parts=[google_types.Part.from_text(text="hi")]
                        ),
                        finish_reason=google_types.FinishReason.STOP,
                    )
                ]
            )

    fake_client = SimpleNamespace(aio=SimpleNamespace(models=_FakeModels()))
    monkeypatch.setattr(
        "sake.provider.clients.google.genai.Client", lambda **_: fake_client
    )
    client = create_client("google@gemini-flash-latest", api_key="test-key")

    await client.create_chat_completion(
        [{"role": "user", "content": "hi"}],
        **client.request_options(max_tokens=123),
    )

    config = captured["config"]
    assert config.max_output_tokens == 123
    assert "max_tokens" not in config.model_dump()


@pytest.mark.asyncio
async def test_openai_responses_maps_max_tokens_to_clamped_max_output_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = create_client("openai-responses@gpt-5.5", api_key="test-key")
    calls: list[dict[str, Any]] = []

    class _FakeResponses:
        async def create(self, **kwargs: Any) -> Any:
            calls.append(dict(kwargs))
            if kwargs.get("stream"):

                async def _stream() -> Any:
                    yield SimpleNamespace(
                        type="response.completed",
                        response={
                            "status": "completed",
                            "output": [
                                {
                                    "type": "message",
                                    "content": [
                                        {"type": "output_text", "text": "streamed"}
                                    ],
                                }
                            ],
                        },
                    )

                return _stream()
            return {
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "content": [{"type": "output_text", "text": "done"}],
                    }
                ],
            }

    monkeypatch.setattr(client, "client", SimpleNamespace(responses=_FakeResponses()))

    await client.create_chat_completion(
        [{"role": "user", "content": "hi"}],
        **client.request_options(max_tokens=5),
    )
    [
        event
        async for event in client.stream_chat_completion(
            [{"role": "user", "content": "hi"}],
            **client.request_options(max_tokens=32),
        )
    ]

    assert calls[0]["max_output_tokens"] == 16
    assert calls[1]["max_output_tokens"] == 32
    assert all("max_tokens" not in call for call in calls)


@pytest.mark.parametrize(
    ("base_url", "expected_key"),
    [
        (None, "max_completion_tokens"),
        ("https://api.openai.com/v1", "max_completion_tokens"),
        ("https://gateway.example.com/v1", "max_tokens"),
    ],
    ids=["no-base-url", "official-base-url", "custom-base-url"],
)
@pytest.mark.asyncio
async def test_openai_chat_maps_max_tokens_by_base_url(
    monkeypatch: pytest.MonkeyPatch,
    base_url: str | None,
    expected_key: str,
) -> None:
    client = create_client("openai@gpt-5.5", api_key="test-key")
    client.config.base_url = base_url
    calls: list[dict[str, Any]] = []

    class _FakeCompletions:
        async def create(self, **kwargs: Any) -> Any:
            calls.append(dict(kwargs))
            if kwargs.get("stream"):
                return _aiter(
                    [
                        _make_openai_chunk(content="Hi"),
                        _make_openai_chunk(finish_reason="stop"),
                    ]
                )
            return SimpleNamespace(
                model_dump=lambda **_kwargs: {
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": "ok"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": None,
                    "model": "gpt-5.5",
                }
            )

    class _FakeChat:
        completions = _FakeCompletions()

    class _FakeSDKClient:
        chat = _FakeChat()

    monkeypatch.setattr(client, "client", _FakeSDKClient())

    await client.create_chat_completion(
        [{"role": "user", "content": "hi"}],
        **client.request_options(max_tokens=77),
    )
    [
        event
        async for event in client.stream_chat_completion(
            [{"role": "user", "content": "hi"}],
            **client.request_options(max_tokens=77),
        )
    ]

    other_key = (
        "max_tokens"
        if expected_key == "max_completion_tokens"
        else "max_completion_tokens"
    )
    assert calls[0][expected_key] == 77
    assert calls[1][expected_key] == 77
    assert all(other_key not in call for call in calls)


def test_model_registry_resolve_alias() -> None:
    """Shortcuts map to concrete ids; anything else passes through unchanged."""
    from sake.provider import model_registry

    assert model_registry.resolve_alias("opus") == "claude-opus-4-8"
    assert model_registry.resolve_alias("sonnet") == "claude-sonnet-4-6"
    # Concrete ids and profile-less unknowns are returned verbatim.
    assert model_registry.resolve_alias("gpt-4o-mini") == "gpt-4o-mini"
    assert model_registry.resolve_alias("claude-opus-4-8") == "claude-opus-4-8"


def test_anthropic_request_options_high_with_max_tokens(monkeypatch) -> None:
    """max_tokens must exceed the HIGH budget (4096); registry default is 16_000."""
    from sake.provider import model_registry

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    client = create_client("anthropic@claude-opus-4-8")
    registry_max = model_registry.lookup("claude-opus-4-8").max_tokens
    assert registry_max is not None
    assert registry_max > 4096, "registry max_tokens must exceed the HIGH budget"

    opts = client.request_options(
        reasoning=ReasoningLevel.HIGH, max_tokens=registry_max
    )

    assert opts["output_config"] == {"effort": "high"}
    assert opts["max_tokens"] == registry_max


@pytest.mark.parametrize(
    "token_kwargs", [{}, {"max_tokens": None}], ids=["omitted", "none"]
)
@pytest.mark.parametrize("reasoning", [ReasoningLevel.NONE, ReasoningLevel.HIGH])
async def test_anthropic_opus_nonstreaming_uses_safe_default(
    monkeypatch: pytest.MonkeyPatch,
    token_kwargs: dict[str, Any],
    reasoning: ReasoningLevel,
) -> None:
    provider = create_client("anthropic@claude-opus-4-20250514", api_key="test-key")
    post = AsyncMock(
        return_value=anthropic.types.Message(
            id="msg_1",
            type="message",
            role="assistant",
            model="claude-opus-4-20250514",
            content=[anthropic.types.TextBlock(type="text", text="ok")],
            stop_reason="end_turn",
            usage=anthropic.types.Usage(input_tokens=1, output_tokens=1),
        )
    )
    monkeypatch.setattr(provider.client.messages, "_post", post)

    response = await provider.create_chat_completion(
        [{"role": "user", "content": "hi"}],
        **provider.request_options(reasoning=reasoning),
        **token_kwargs,
    )

    assert response.choices[0].message.content == "ok"
    body = post.call_args.kwargs["body"]
    assert body["max_tokens"] == 4096
    if reasoning == ReasoningLevel.HIGH:
        assert body["thinking"]["budget_tokens"] == 3072
    else:
        assert body["thinking"] is anthropic.omit


async def test_anthropic_large_sonnet_nonstreaming_respects_general_sdk_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = create_client("anthropic@claude-sonnet-4-6", api_key="test-key")
    provider.config.max_tokens = 32_768
    post = AsyncMock(
        return_value=anthropic.types.Message(
            id="msg_1",
            type="message",
            role="assistant",
            model="claude-sonnet-4-6",
            content=[anthropic.types.TextBlock(type="text", text="ok")],
            stop_reason="end_turn",
            usage=anthropic.types.Usage(input_tokens=1, output_tokens=1),
        )
    )
    monkeypatch.setattr(provider.client.messages, "_post", post)

    response = await provider.create_chat_completion(
        [{"role": "user", "content": "hi"}],
        model="claude-sonnet-4-6",
    )

    assert response.choices[0].message.content == "ok"
    assert post.call_args.kwargs["body"]["max_tokens"] == 21_333


@pytest.mark.parametrize(
    ("model", "max_tokens", "expected_tokens", "expected_budget"),
    [
        ("claude-opus-4-20250514", 4097, 4097, 3073),
        ("claude-opus-4-5-20251101", 70000, 64000, 4096),
    ],
)
async def test_anthropic_thinking_respects_call_model_and_cap(
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    max_tokens: int,
    expected_tokens: int,
    expected_budget: int,
) -> None:
    provider = create_client("anthropic@claude-opus-4-8", api_key="test-key")
    create = AsyncMock(return_value=_aiter([]))
    monkeypatch.setattr(provider.client.messages, "create", create)
    options = provider.request_options(
        reasoning=ReasoningLevel.HIGH, max_tokens=max_tokens
    )
    async for _ in provider.stream_chat_completion(
        [{"role": "user", "content": "hi"}], model=model, **options
    ):
        pass

    sent = create.call_args.kwargs
    assert sent["model"] == model
    assert sent["max_tokens"] == expected_tokens
    assert sent["thinking"]["budget_tokens"] == expected_budget
    assert sent["thinking"]["display"] == "summarized"
    assert "output_config" not in sent
    assert options["output_config"] == {"effort": "high"}


async def test_anthropic_adaptive_model_sends_effort_not_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = create_client("anthropic@claude-opus-4-8", api_key="test-key")
    create = AsyncMock(return_value=_aiter([]))
    monkeypatch.setattr(provider.client.messages, "create", create)
    options = provider.request_options(reasoning=ReasoningLevel.HIGH)
    async for _ in provider.stream_chat_completion(
        [{"role": "user", "content": "hi"}], **options
    ):
        pass

    sent = create.call_args.kwargs
    assert sent["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert sent["output_config"] == {"effort": "high"}


@pytest.mark.parametrize(
    ("model", "expect_disabled"),
    [("claude-opus-4-8", True), ("claude-opus-4-20250514", False)],
    ids=["known-reasoning-model", "unknown-reasoning-model"],
)
async def test_anthropic_none_sends_disabled_only_for_reasoning_models(
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    expect_disabled: bool,
) -> None:
    provider = create_client(f"anthropic@{model}", api_key="test-key")
    create = AsyncMock(return_value=_aiter([]))
    monkeypatch.setattr(provider.client.messages, "create", create)
    options = provider.request_options(reasoning=ReasoningLevel.NONE)
    async for _ in provider.stream_chat_completion(
        [{"role": "user", "content": "hi"}], model=model, **options
    ):
        pass

    sent = create.call_args.kwargs
    if expect_disabled:
        assert sent["thinking"] == {"type": "disabled"}
    else:
        assert "thinking" not in sent


async def test_anthropic_xhigh_on_opus_4_6_sends_high(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = create_client("anthropic@claude-opus-4-6", api_key="test-key")
    create = AsyncMock(return_value=_aiter([]))
    monkeypatch.setattr(provider.client.messages, "create", create)
    options = provider.request_options(reasoning=ReasoningLevel.XHIGH)
    async for _ in provider.stream_chat_completion(
        [{"role": "user", "content": "hi"}], **options
    ):
        pass

    sent = create.call_args.kwargs
    assert sent["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert sent["output_config"] == {"effort": "high"}
    assert options["output_config"] == {"effort": "xhigh"}


async def test_openai_chat_max_unknown_model_sends_xhigh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = create_client("openai@totally-unknown-model", api_key="test-key")
    calls: list[dict[str, Any]] = []

    class _FakeCompletions:
        async def create(self, **kwargs: Any) -> Any:
            calls.append(dict(kwargs))
            return SimpleNamespace(
                model_dump=lambda **_kwargs: {
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": "ok"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": None,
                    "model": "totally-unknown-model",
                }
            )

    fake = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    monkeypatch.setattr(client, "client", fake)

    await client.create_chat_completion(
        [{"role": "user", "content": "hi"}],
        **client.request_options(reasoning=ReasoningLevel.MAX),
    )

    assert calls[0]["reasoning_effort"] == "xhigh"


@pytest.mark.parametrize(
    ("base_url", "model", "expect_effort"),
    [
        ("https://api.z.ai/api/paas/v4", "glm-5", False),
        ("https://api.openai.com/v1", "glm-5", True),
        ("https://gateway.example.com/v1", "gpt-5.5", True),
    ],
    ids=[
        "gateway-unknown-efforts-omitted",
        "official-unknown-efforts-kept",
        "gateway-known-efforts-kept",
    ],
)
async def test_openai_chat_reasoning_effort_gated_by_host_and_registry(
    monkeypatch: pytest.MonkeyPatch,
    base_url: str,
    model: str,
    expect_effort: bool,
) -> None:
    client = create_client(f"openai@{model}", api_key="test-key")
    client.config.base_url = base_url
    calls: list[dict[str, Any]] = []

    class _FakeCompletions:
        async def create(self, **kwargs: Any) -> Any:
            calls.append(dict(kwargs))
            return SimpleNamespace(
                model_dump=lambda **_kwargs: {
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": "ok"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": None,
                    "model": model,
                }
            )

    fake = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    monkeypatch.setattr(client, "client", fake)

    await client.create_chat_completion(
        [{"role": "user", "content": "hi"}],
        **client.request_options(reasoning=ReasoningLevel.LOW),
    )

    if expect_effort:
        assert calls[0]["reasoning_effort"] == "low"
    else:
        assert "reasoning_effort" not in calls[0]


@pytest.mark.parametrize(
    ("model", "expect_none_effort"),
    [("gpt-5.5", True), ("gpt-5", False)],
    ids=["registry-lists-none", "registry-unknown"],
)
async def test_openai_chat_none_sends_none_effort_only_when_registry_lists_it(
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    expect_none_effort: bool,
) -> None:
    client = create_client(f"openai@{model}", api_key="test-key")
    calls: list[dict[str, Any]] = []

    class _FakeCompletions:
        async def create(self, **kwargs: Any) -> Any:
            calls.append(dict(kwargs))
            return SimpleNamespace(
                model_dump=lambda **_kwargs: {
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": "ok"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": None,
                    "model": model,
                }
            )

    fake = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    monkeypatch.setattr(client, "client", fake)

    await client.create_chat_completion(
        [{"role": "user", "content": "hi"}],
        **client.request_options(reasoning=ReasoningLevel.NONE),
    )

    if expect_none_effort:
        assert calls[0]["reasoning_effort"] == "none"
    else:
        assert "reasoning_effort" not in calls[0]


async def test_openai_responses_max_unknown_model_sends_xhigh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = create_client("openai-responses@totally-unknown-model", api_key="test-key")
    calls: list[dict[str, Any]] = []

    class _FakeResponses:
        async def create(self, **kwargs: Any) -> Any:
            calls.append(dict(kwargs))
            return {
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "content": [{"type": "output_text", "text": "done"}],
                    }
                ],
            }

    monkeypatch.setattr(client, "client", SimpleNamespace(responses=_FakeResponses()))

    await client.create_chat_completion(
        [{"role": "user", "content": "hi"}],
        **client.request_options(reasoning=ReasoningLevel.MAX),
    )

    assert calls[0]["reasoning"] == {"effort": "xhigh", "summary": "auto"}


async def test_openai_responses_preserves_caller_reasoning_summary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = create_client("openai-responses@gpt-5.5", api_key="test-key")
    calls: list[dict[str, Any]] = []

    class _FakeResponses:
        async def create(self, **kwargs: Any) -> Any:
            calls.append(dict(kwargs))
            return {
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "content": [{"type": "output_text", "text": "done"}],
                    }
                ],
            }

    monkeypatch.setattr(client, "client", SimpleNamespace(responses=_FakeResponses()))

    await client.create_chat_completion(
        [{"role": "user", "content": "hi"}],
        reasoning={"effort": "low", "summary": "detailed"},
    )

    assert calls[0]["reasoning"] == {"effort": "low", "summary": "detailed"}


@pytest.mark.parametrize(
    ("model", "expected"),
    [("gpt-5.5", {"effort": "none"}), ("gpt-5", None)],
    ids=["registry-lists-none", "registry-unknown"],
)
async def test_openai_responses_none_sends_none_effort_only_when_registry_lists_it(
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    expected: dict[str, str] | None,
) -> None:
    client = create_client(f"openai-responses@{model}", api_key="test-key")
    calls: list[dict[str, Any]] = []

    class _FakeResponses:
        async def create(self, **kwargs: Any) -> Any:
            calls.append(dict(kwargs))
            return {
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "content": [{"type": "output_text", "text": "done"}],
                    }
                ],
            }

    monkeypatch.setattr(client, "client", SimpleNamespace(responses=_FakeResponses()))

    await client.create_chat_completion(
        [{"role": "user", "content": "hi"}],
        **client.request_options(reasoning=ReasoningLevel.NONE),
    )

    if expected is None:
        assert "reasoning" not in calls[0]
    else:
        assert calls[0]["reasoning"] == expected


@pytest.mark.parametrize(
    ("model", "reasoning", "level", "budget"),
    [
        (
            "gemini-3.1-pro-preview",
            ReasoningLevel.MEDIUM,
            google_types.ThinkingLevel.MEDIUM,
            None,
        ),
        ("gemini-2.5-pro", ReasoningLevel.HIGH, None, 32768),
    ],
)
async def test_google_reasoning_maps_by_model(
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    reasoning: ReasoningLevel,
    level: Any,
    budget: Any,
) -> None:
    captured: dict[str, Any] = {}

    class _FakeModels:
        async def generate_content(self, **kwargs: Any) -> Any:
            captured.update(kwargs)
            return SimpleNamespace(
                candidates=[
                    SimpleNamespace(
                        content=SimpleNamespace(
                            parts=[google_types.Part.from_text(text="hi")]
                        ),
                        finish_reason=google_types.FinishReason.STOP,
                    )
                ]
            )

    fake_client = SimpleNamespace(aio=SimpleNamespace(models=_FakeModels()))
    monkeypatch.setattr(
        "sake.provider.clients.google.genai.Client", lambda **_: fake_client
    )
    client = create_client(f"google@{model}", api_key="test-key")

    await client.create_chat_completion(
        [{"role": "user", "content": "hi"}],
        **client.request_options(reasoning=reasoning),
    )

    thinking = captured["config"].thinking_config
    assert thinking.thinking_level == level
    assert thinking.thinking_budget == budget
    assert thinking.include_thoughts is True


@pytest.mark.parametrize(
    ("model", "level", "budget"),
    [
        ("gemini-2.5-pro", None, 0),
        ("gemini-3.1-pro-preview", google_types.ThinkingLevel.LOW, None),
        ("gemini-3-unknown-preview", None, None),
    ],
    ids=["budget-zero", "lowest-listed-level", "unknown-level-model-omitted"],
)
async def test_google_none_disables_thinking_per_registry(
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    level: Any,
    budget: Any,
) -> None:
    captured: dict[str, Any] = {}

    class _FakeModels:
        async def generate_content(self, **kwargs: Any) -> Any:
            captured.update(kwargs)
            return SimpleNamespace(
                candidates=[
                    SimpleNamespace(
                        content=SimpleNamespace(
                            parts=[google_types.Part.from_text(text="hi")]
                        ),
                        finish_reason=google_types.FinishReason.STOP,
                    )
                ]
            )

    fake_client = SimpleNamespace(aio=SimpleNamespace(models=_FakeModels()))
    monkeypatch.setattr(
        "sake.provider.clients.google.genai.Client", lambda **_: fake_client
    )
    client = create_client(f"google@{model}", api_key="test-key")

    await client.create_chat_completion(
        [{"role": "user", "content": "hi"}],
        **client.request_options(reasoning=ReasoningLevel.NONE),
    )

    thinking = captured["config"].thinking_config
    if level is None and budget is None:
        assert thinking is None
    else:
        assert thinking.thinking_level == level
        assert thinking.thinking_budget == budget


async def test_anthropic_drops_sampling_parameters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = create_client("anthropic@claude-opus-4-8", api_key="test-key")
    create = AsyncMock(return_value=_aiter([]))
    monkeypatch.setattr(provider.client.messages, "create", create)
    async for _ in provider.stream_chat_completion(
        [{"role": "user", "content": "hi"}], temperature=0, top_p=0.9
    ):
        pass

    sent = create.call_args.kwargs
    assert "temperature" not in sent
    assert "top_p" not in sent


async def test_anthropic_profile_cap_at_minimum_thinking_budget_fails() -> None:
    provider = create_client("anthropic@claude-opus-4-20250514", api_key="test-key")
    provider.config.max_tokens = 1024

    with pytest.raises(BadRequestError, match=r"max_tokens \(1024\).*thinking budget"):
        await provider.complete_simple("hi", reasoning=ReasoningLevel.LOW)


async def test_anthropic_streaming_uses_larger_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = create_client("anthropic@claude-opus-4-20250514", api_key="test-key")
    create = AsyncMock(return_value=_aiter([SimpleNamespace(type="message_stop")]))
    monkeypatch.setattr(provider.client.messages, "create", create)

    events = [event async for event in provider.stream_simple("hi")]

    assert events[-1].type == "done"
    assert create.call_args.kwargs["max_tokens"] == 16384
    assert create.call_args.kwargs["stream"] is True


def test_model_info_r2_defaults_are_conservative() -> None:
    """UNKNOWN must never falsely advertise a capability — every new
    capability bool defaults to False, every new optional field to None.
    R6's cap-gating relies on this: an unsynced model returns UNKNOWN
    and its capability bits read False, so the carve-out lets the
    request through to the SDK rather than blocking it locally with
    stale data.
    """
    from sake.provider.model_registry import UNKNOWN, ModelInfo

    # Belt-and-braces: UNKNOWN is built from defaults.
    assert ModelInfo() == UNKNOWN

    # Capability bits — every one defaults False.
    for bit in (
        "supports_function_calling",
        "supports_response_schema",
        "supports_reasoning",
        "supports_vision",
        "supports_prompt_caching",
    ):
        assert getattr(UNKNOWN, bit) is False, f"{bit} should default False"

    # Optional metadata — every one defaults None.
    for field in (
        "provider_kind",
        "input_cost_per_token",
        "output_cost_per_token",
        "cache_read_input_token_cost",
    ):
        assert getattr(UNKNOWN, field) is None, f"{field} should default None"


def test_model_info_r2_fields_are_keyword_constructible() -> None:
    """Pure-add: existing positional/keyword construction must keep
    working, AND the new fields can be set without disturbing the old
    ones. This locks the schema's back-compat contract for R3 (which
    will start populating these from the snapshot)."""
    from sake.provider.model_registry import ModelInfo

    # Old-style construction — unchanged.
    legacy = ModelInfo(context_window=128_000, max_tokens=16_000)
    assert legacy.context_window == 128_000
    assert legacy.max_tokens == 16_000
    assert legacy.supports_function_calling is False  # new default
    assert legacy.input_cost_per_token is None  # new default

    # New-style with capability bits.
    info = ModelInfo(
        context_window=128_000,
        max_tokens=16_000,
        provider_kind="openai",
        supports_function_calling=True,
        supports_response_schema=True,
        input_cost_per_token=1.5e-07,
    )
    assert info.provider_kind == "openai"
    assert info.supports_function_calling is True
    assert info.supports_response_schema is True
    assert info.supports_vision is False  # left default
    assert info.input_cost_per_token == 1.5e-07


def test_openai_request_options_none_reasoning_none_effort(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    client = create_client("openai@gpt-5")

    opts = client.request_options(reasoning=ReasoningLevel.NONE)

    # Neutral marker; the wire gate drops it unless the registry lists "none".
    assert opts == {"reasoning_effort": "none"}


def test_openai_request_options_high_reasoning_effort(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    client = create_client("openai@gpt-5")

    opts = client.request_options(reasoning=ReasoningLevel.HIGH)

    assert opts == {"reasoning_effort": "high"}


def test_openai_request_options_max_tokens_passes_through(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    client = create_client("openai@gpt-5")

    opts = client.request_options(reasoning=ReasoningLevel.HIGH, max_tokens=16000)

    assert opts == {"reasoning_effort": "high", "max_tokens": 16000}


def _assert_adapter_cost_state(model: str, usage: Any, *, complete: bool) -> None:
    tape = InMemoryTape()
    emit_aux_llm_call(
        tape,
        source="side_query",
        caller="test",
        model=model,
        provider="test",
        usage=usage,
        is_error=False,
        started=0.0,
    )
    (record,) = [entry.payload["data"] for entry in tape.entries]
    assert record["cost_unknown"] is (not complete)
    totals, _ = collect_usage(tape.entries)
    assert totals.cost_complete is complete


@pytest.mark.parametrize(
    ("usage", "prompt_tokens", "completion_tokens", "complete"),
    [
        (SimpleNamespace(input_tokens=100), 100, None, False),
        (SimpleNamespace(output_tokens=5), None, 5, False),
        (SimpleNamespace(input_tokens=100, output_tokens=0), 100, 0, True),
    ],
)
async def test_anthropic_adapter_preserves_missing_usage_counts(
    monkeypatch: pytest.MonkeyPatch,
    usage: Any,
    prompt_tokens: int | None,
    completion_tokens: int | None,
    complete: bool,
) -> None:
    client = create_client("anthropic@claude-sonnet-4-6", api_key="test-key")

    class _FakeMessages:
        async def create(self, **_kwargs: Any) -> Any:
            return SimpleNamespace(
                stop_reason="end_turn",
                usage=usage,
                content=[SimpleNamespace(type="text", text="hi")],
            )

    monkeypatch.setattr(client, "client", SimpleNamespace(messages=_FakeMessages()))
    response = await client.create_chat_completion(
        [{"role": "user", "content": "hi"}], max_tokens=512
    )

    assert response.usage is not None
    assert response.usage.prompt_tokens == prompt_tokens
    assert response.usage.completion_tokens == completion_tokens
    _assert_adapter_cost_state("claude-sonnet-4-6", response.usage, complete=complete)


@pytest.mark.parametrize(
    ("delta_usage", "completion_tokens", "complete"),
    [
        (None, None, False),
        (SimpleNamespace(output_tokens=0), 0, True),
    ],
)
async def test_anthropic_stream_adapter_preserves_missing_output_usage(
    monkeypatch: pytest.MonkeyPatch,
    delta_usage: Any,
    completion_tokens: int | None,
    complete: bool,
) -> None:
    client = create_client("anthropic@claude-sonnet-4-6", api_key="test-key")

    async def _events() -> AsyncIterator[Any]:
        yield SimpleNamespace(
            type="message_start",
            message=SimpleNamespace(usage=SimpleNamespace(input_tokens=100)),
        )
        yield SimpleNamespace(
            type="content_block_start",
            index=0,
            content_block=SimpleNamespace(type="text"),
        )
        yield SimpleNamespace(
            type="content_block_delta",
            index=0,
            delta=SimpleNamespace(type="text_delta", text="hi"),
        )
        yield SimpleNamespace(type="content_block_stop", index=0)
        if delta_usage is not None:
            yield SimpleNamespace(
                type="message_delta",
                delta=SimpleNamespace(stop_reason="end_turn"),
                usage=delta_usage,
            )
        yield SimpleNamespace(type="message_stop")

    class _FakeMessages:
        async def create(self, **_kwargs: Any) -> Any:
            return _events()

    monkeypatch.setattr(client, "client", SimpleNamespace(messages=_FakeMessages()))
    events = [
        event
        async for event in client.stream_chat_completion(
            [{"role": "user", "content": "hi"}], max_tokens=512
        )
    ]

    done = next(event for event in events if event.type == "done")
    assert done.response is not None
    assert done.response.usage is not None
    assert done.response.usage.prompt_tokens == 100
    assert done.response.usage.completion_tokens == completion_tokens
    _assert_adapter_cost_state(
        "claude-sonnet-4-6", done.response.usage, complete=complete
    )


@pytest.mark.parametrize(
    ("response_extra", "prompt_tokens", "completion_tokens", "complete"),
    [
        ({}, None, None, False),
        ({"usage_metadata": None}, None, None, False),
        (
            {"usage_metadata": SimpleNamespace(prompt_token_count=100)},
            100,
            None,
            False,
        ),
        (
            {
                "usage_metadata": SimpleNamespace(
                    prompt_token_count=100, candidates_token_count=0
                )
            },
            100,
            0,
            True,
        ),
    ],
)
async def test_google_adapter_preserves_missing_usage_counts(
    monkeypatch: pytest.MonkeyPatch,
    response_extra: dict[str, Any],
    prompt_tokens: int | None,
    completion_tokens: int | None,
    complete: bool,
) -> None:
    class _FakeModels:
        async def generate_content(self, **_kwargs: Any) -> Any:
            return SimpleNamespace(
                candidates=[
                    SimpleNamespace(
                        content=SimpleNamespace(
                            parts=[google_types.Part.from_text(text="hi")]
                        ),
                        finish_reason=google_types.FinishReason.STOP,
                    )
                ],
                **response_extra,
            )

    fake_client = SimpleNamespace(aio=SimpleNamespace(models=_FakeModels()))
    monkeypatch.setattr(
        "sake.provider.clients.google.genai.Client", lambda **_: fake_client
    )
    client = create_client("google@gemini-flash-latest", api_key="test-key")
    response = await client.create_chat_completion([{"role": "user", "content": "hi"}])

    assert response.usage is not None
    assert response.usage.prompt_tokens == prompt_tokens
    assert response.usage.completion_tokens == completion_tokens
    _assert_adapter_cost_state("gemini-flash-latest", response.usage, complete=complete)


@pytest.mark.parametrize(
    ("usage_metadata", "prompt_tokens", "completion_tokens", "complete"),
    [
        (None, None, None, False),
        (SimpleNamespace(prompt_token_count=100), 100, None, False),
        (
            SimpleNamespace(prompt_token_count=100, candidates_token_count=0),
            100,
            0,
            True,
        ),
    ],
)
async def test_google_stream_adapter_preserves_missing_usage_counts(
    monkeypatch: pytest.MonkeyPatch,
    usage_metadata: Any,
    prompt_tokens: int | None,
    completion_tokens: int | None,
    complete: bool,
) -> None:
    class _FakeModels:
        async def generate_content_stream(self, **_kwargs: Any) -> Any:
            return _aiter(
                [
                    SimpleNamespace(
                        candidates=[
                            SimpleNamespace(
                                content=SimpleNamespace(
                                    parts=[google_types.Part.from_text(text="hi")]
                                ),
                                finish_reason=google_types.FinishReason.STOP,
                            )
                        ],
                        usage_metadata=usage_metadata,
                    )
                ]
            )

    fake_client = SimpleNamespace(aio=SimpleNamespace(models=_FakeModels()))
    monkeypatch.setattr(
        "sake.provider.clients.google.genai.Client", lambda **_: fake_client
    )
    client = create_client("google@gemini-flash-latest", api_key="test-key")
    events = [
        event
        async for event in client.stream_chat_completion(
            [{"role": "user", "content": "hi"}]
        )
    ]

    done = next(event for event in events if event.type == "done")
    assert done.response is not None
    assert done.response.usage is not None
    assert done.response.usage.prompt_tokens == prompt_tokens
    assert done.response.usage.completion_tokens == completion_tokens
    _assert_adapter_cost_state(
        "gemini-flash-latest", done.response.usage, complete=complete
    )


def test_google_converter_extracts_thoughts_tokens_and_reconciles_cost() -> None:
    from sake.agent.runtime.telemetry import estimate_call_cost
    from sake.provider import model_registry

    converter = GoogleConverter()
    candidate = SimpleNamespace(
        content=SimpleNamespace(parts=[google_types.Part.from_text(text="42")]),
        finish_reason=google_types.FinishReason.STOP,
    )
    response = SimpleNamespace(
        candidates=[candidate],
        usage_metadata=SimpleNamespace(
            prompt_token_count=100,
            candidates_token_count=20,
            thoughts_token_count=80,
            cached_content_token_count=10,
            total_token_count=None,
        ),
    )

    completion = converter.convert_response(response)
    usage = completion.usage
    assert usage is not None
    assert usage.prompt_tokens == 100
    assert usage.completion_tokens == 100
    assert usage.total_tokens == 200
    assert usage.completion_tokens_details is not None
    assert usage.completion_tokens_details.reasoning_tokens == 80
    assert usage.prompt_tokens_details is not None
    assert usage.prompt_tokens_details.cached_tokens == 10

    model = "gemini-2.5-pro"
    info = model_registry.lookup(model)
    assert info.input_cost_per_token is not None
    assert info.output_cost_per_token is not None
    cache_price = (
        info.cache_read_input_token_cost
        if info.cache_read_input_token_cost is not None
        else info.input_cost_per_token
    )
    expected_cost = (
        90 * info.input_cost_per_token
        + 10 * cache_price
        + (20 + 80) * info.output_cost_per_token
    )
    actual_cost = estimate_call_cost(
        model,
        usage.prompt_tokens,
        usage.prompt_tokens_details.cached_tokens or 0,
        usage.completion_tokens,
    )
    assert actual_cost == pytest.approx(expected_cost)
    assert actual_cost > estimate_call_cost(model, 100, 10, 20)


@pytest.mark.parametrize(
    (
        "usage_metadata",
        "expected_completion",
        "expected_reasoning",
        "expected_total",
    ),
    [
        (
            SimpleNamespace(prompt_token_count=50, thoughts_token_count=30),
            30,
            30,
            80,
        ),
        (
            SimpleNamespace(
                prompt_token_count=50,
                candidates_token_count=10,
                thoughts_token_count=None,
            ),
            10,
            None,
            60,
        ),
        (
            SimpleNamespace(prompt_token_count=50),
            None,
            None,
            None,
        ),
        (
            SimpleNamespace(
                prompt_token_count=50,
                candidates_token_count=0,
                thoughts_token_count=0,
            ),
            0,
            0,
            50,
        ),
    ],
)
def test_google_converter_thoughts_tokens_missing_and_zero_cases(
    usage_metadata: Any,
    expected_completion: int | None,
    expected_reasoning: int | None,
    expected_total: int | None,
) -> None:
    converter = GoogleConverter()
    response = SimpleNamespace(
        candidates=[
            SimpleNamespace(
                content=SimpleNamespace(parts=[google_types.Part.from_text(text="ok")]),
                finish_reason=google_types.FinishReason.STOP,
            )
        ],
        usage_metadata=usage_metadata,
    )

    completion = converter.convert_response(response)
    usage = completion.usage
    assert usage is not None
    assert usage.completion_tokens == expected_completion
    assert usage.total_tokens == expected_total
    if expected_reasoning is None:
        assert usage.completion_tokens_details is None
    else:
        assert usage.completion_tokens_details is not None
        assert usage.completion_tokens_details.reasoning_tokens == expected_reasoning


@pytest.mark.asyncio
async def test_google_stream_extracts_thoughts_tokens_and_preserves_usage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeModels:
        async def generate_content_stream(self, **_kwargs: Any) -> Any:
            return _aiter(
                [
                    SimpleNamespace(
                        candidates=[
                            SimpleNamespace(
                                content=SimpleNamespace(
                                    parts=[
                                        SimpleNamespace(text="plan", thought=True),
                                    ]
                                ),
                                finish_reason=None,
                            )
                        ],
                        usage_metadata=None,
                    ),
                    SimpleNamespace(
                        candidates=[
                            SimpleNamespace(
                                content=SimpleNamespace(
                                    parts=[google_types.Part.from_text(text="answer")]
                                ),
                                finish_reason=google_types.FinishReason.STOP,
                            )
                        ],
                        usage_metadata=SimpleNamespace(
                            prompt_token_count=40,
                            candidates_token_count=12,
                            thoughts_token_count=28,
                            total_token_count=None,
                        ),
                    ),
                    SimpleNamespace(
                        candidates=[],
                        usage_metadata=None,
                    ),
                ]
            )

    fake_client = SimpleNamespace(aio=SimpleNamespace(models=_FakeModels()))
    monkeypatch.setattr(
        "sake.provider.clients.google.genai.Client", lambda **_: fake_client
    )
    client = create_client("google@gemini-2.5-pro", api_key="test-key")
    events = [
        event
        async for event in client.stream_chat_completion(
            [{"role": "user", "content": "hi"}]
        )
    ]

    done = next(event for event in events if event.type == "done")
    assert done.response is not None
    usage = done.response.usage
    assert usage is not None
    assert usage.prompt_tokens == 40
    assert usage.completion_tokens == 40
    assert usage.total_tokens == 80
    assert usage.completion_tokens_details is not None
    assert usage.completion_tokens_details.reasoning_tokens == 28


def test_anthropic_provider_forwards_timeout_and_bearer_header() -> None:
    client = create_client(
        "anthropic@claude-sonnet-4-5", api_key="sk-test", timeout=12.5
    )

    assert client.client.timeout == 12.5
    assert client.client.default_headers["Authorization"] == "Bearer sk-test"


def test_google_provider_builds_http_options_in_ms_and_base_url() -> None:
    from sake.provider.clients.google import GoogleProvider
    from sake.provider.types.provider_config import ProviderConfig

    kwargs = GoogleProvider._build_client_kwargs(
        ProviderConfig(
            api_key="k",
            timeout=60,
            base_url="https://gateway.example",
        )
    )
    assert kwargs == {
        "api_key": "k",
        "http_options": {
            "timeout": 60000,
            "base_url": "https://gateway.example",
        },
    }
    assert GoogleProvider._build_client_kwargs(
        ProviderConfig(api_key="k", timeout=0.5)
    )["http_options"] == {"timeout": 500}
    assert GoogleProvider._build_client_kwargs(
        ProviderConfig(api_key="k", timeout=0.0001)
    )["http_options"] == {"timeout": 1}


@pytest.mark.parametrize(
    "bad_timeout",
    [-5, 0, float("nan"), float("inf"), float("-inf"), True],
)
def test_provider_config_and_overrides_reject_invalid_timeout(
    bad_timeout: object,
) -> None:
    from sake.provider.types.provider_config import ProviderConfig

    with pytest.raises(ValidationError):
        ProviderConfig(timeout=bad_timeout)
    with pytest.raises(ValidationError):
        create_client("openai@gpt-5", timeout=bad_timeout)
    with pytest.raises(ValidationError):
        ProviderClientFactory.from_config(
            {"provider": "openai", "timeout": 5},
            timeout=bad_timeout,
        )

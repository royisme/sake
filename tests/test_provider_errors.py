import asyncio as _asyncio
import builtins
from types import SimpleNamespace
from typing import Any

import anthropic
import httpx
import httpx2
import openai
import pytest
from google.auth import exceptions as google_auth_exceptions
from google.genai import errors as google_errors
from google.genai import types as google_types

from sake.provider import (
    APIConnectionError,
    APIStatusError,
    AuthError,
    BadRequestError,
    ContextLengthError,
    ErrorClass,
    LlmError,
    RateLimitError,
    TimeoutError,
    normalize_api_error,
)
from sake.provider.clients.converter.anthropic_converter import AnthropicConverter
from sake.provider.clients.converter.google_converter import GoogleConverter
from sake.provider.clients.converter.openai_converter import (
    OpenAICompliantMessageConverter,
)
from sake.provider.clients.converter.openai_responses_converter import (
    OpenAIResponsesConverter,
)
from sake.provider.clients.google import GoogleProvider
from sake.provider.exceptions import is_retryable_error
from sake.provider.types.completion_response import FinishReason
from sake.provider.types.provider_config import ProviderConfig
from sake.provider.types.stream import StreamError

_ASYNCIO_TIMEOUT = _asyncio.TimeoutError
_OPENAI_REQ = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
_ANTHROPIC_REQ = httpx.Request("POST", "https://api.anthropic.com/v1/messages")


def _openai_status(
    status_code: int,
    message: str = "error",
    *,
    headers: dict[str, str] | None = None,
    body: Any = None,
) -> openai.APIStatusError:
    resp = httpx.Response(
        status_code,
        request=_OPENAI_REQ,
        text=message,
        headers=headers,
    )
    return openai.APIStatusError(message, response=resp, body=body)


def _anthropic_status(
    status_code: int, message: str = "error"
) -> anthropic.APIStatusError:
    resp = httpx.Response(status_code, request=_ANTHROPIC_REQ, text=message)
    return anthropic.APIStatusError(message, response=resp, body=None)


def test_error_class_values() -> None:
    assert ErrorClass.TRANSIENT == "transient"
    assert ErrorClass.QUOTA == "quota"
    assert ErrorClass.AUTH == "auth"
    assert ErrorClass.NOT_FOUND == "not_found"
    assert ErrorClass.CONTEXT == "context"
    assert ErrorClass.INVALID == "invalid"
    assert ErrorClass.UNKNOWN == "unknown"


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (RateLimitError("slow down"), ErrorClass.TRANSIENT),
        (AuthError("bad key"), ErrorClass.AUTH),
        (APIConnectionError("down"), ErrorClass.TRANSIENT),
        (TimeoutError("late"), ErrorClass.TRANSIENT),
        (ContextLengthError("too long"), ErrorClass.CONTEXT),
        (BadRequestError("bad input"), ErrorClass.INVALID),
        (APIStatusError("payment required", status_code=402), ErrorClass.QUOTA),
        (APIStatusError("missing", status_code=404), ErrorClass.NOT_FOUND),
        (APIStatusError("timeout", status_code=408), ErrorClass.TRANSIENT),
        (APIStatusError("unprocessable", status_code=422), ErrorClass.INVALID),
        (APIStatusError("server error", status_code=500), ErrorClass.TRANSIENT),
        (APIStatusError("unknown"), ErrorClass.UNKNOWN),
        (LlmError("unknown"), ErrorClass.UNKNOWN),
        (BadRequestError("mislabelled", status_code=500), ErrorClass.TRANSIENT),
        (ContextLengthError("over limit", status_code=400), ErrorClass.CONTEXT),
        (
            RateLimitError("insufficient_quota", status_code=429),
            ErrorClass.QUOTA,
        ),
    ],
)
def test_llm_error_derives_error_class(exc: LlmError, expected: ErrorClass) -> None:
    assert exc.error_class is expected


def test_llm_error_accepts_explicit_error_class() -> None:
    exc = RateLimitError(
        "quota exhausted",
        status_code=429,
        retry_after_seconds=9.0,
        error_class=ErrorClass.QUOTA,
    )

    assert exc.error_class is ErrorClass.QUOTA
    assert exc.retry_after_seconds == 9.0


def test_normalize_api_error_assigns_error_class_for_http_statuses() -> None:
    cases = [
        (_openai_status(401, "bad key"), AuthError, ErrorClass.AUTH),
        (_anthropic_status(403, "forbidden"), AuthError, ErrorClass.AUTH),
        (_openai_status(402, "payment required"), APIStatusError, ErrorClass.QUOTA),
        (_openai_status(404, "missing"), APIStatusError, ErrorClass.NOT_FOUND),
        (_openai_status(408, "timeout"), APIStatusError, ErrorClass.TRANSIENT),
        (_openai_status(409, "conflict"), APIStatusError, ErrorClass.INVALID),
        (_openai_status(413, "too large"), ContextLengthError, ErrorClass.CONTEXT),
        (_openai_status(422, "unprocessable"), APIStatusError, ErrorClass.INVALID),
        (_openai_status(429, "slow down"), RateLimitError, ErrorClass.TRANSIENT),
        (_openai_status(500, "server error"), APIStatusError, ErrorClass.TRANSIENT),
        (_openai_status(503, "unavailable"), APIStatusError, ErrorClass.TRANSIENT),
    ]

    for raw, expected_type, expected_class in cases:
        result = normalize_api_error(raw)
        assert isinstance(result, expected_type), raw
        assert result.error_class is expected_class, raw


def test_normalize_api_error_400_context_and_generic() -> None:
    context = normalize_api_error(
        _openai_status(400, "This model's maximum context length is 8192 tokens")
    )
    generic = normalize_api_error(_openai_status(400, "invalid field"))

    assert isinstance(context, ContextLengthError)
    assert context.error_class is ErrorClass.CONTEXT
    assert isinstance(generic, BadRequestError)
    assert generic.error_class is ErrorClass.INVALID


def test_normalize_api_error_quota_markers_take_precedence_over_429() -> None:
    cases = [
        _openai_status(
            429,
            "rate limited",
            headers={"Retry-After": "9"},
            body={"error": {"code": "insufficient_quota"}},
        ),
        _openai_status(400, "Insufficient Balance"),
        _openai_status(
            429,
            "rate limited",
            body={"error": {"message": "billing hard limit reached"}},
        ),
        openai.APIStatusError(
            "rate limited",
            response=httpx.Response(
                429, request=_OPENAI_REQ, text="insufficient_quota"
            ),
            body=None,
        ),
    ]

    for raw in cases:
        result = normalize_api_error(raw)
        assert result.error_class is ErrorClass.QUOTA, raw
        assert is_retryable_error(result) is False, raw


def test_normalize_api_error_billing_help_url_on_429_stays_transient() -> None:
    raw = _openai_status(
        429,
        "rate limited; see https://platform.example.com/account/billing",
        body={"error": {"message": "see account/billing for details"}},
    )

    result = normalize_api_error(raw)

    assert isinstance(result, RateLimitError)
    assert result.error_class is ErrorClass.TRANSIENT
    assert is_retryable_error(result) is True


@pytest.mark.parametrize(
    "raw",
    [
        _openai_status(429, "Monthly usage limit reached"),
        _openai_status(429, "enable available balance usage"),
        _openai_status(
            429,
            "rate limited",
            body={"error": {"type": "GoUsageLimitError", "message": "limit"}},
        ),
        _openai_status(429, "FreeUsageLimitError: free tier exhausted"),
        _openai_status(429, "quota exceeded for this API key"),
        _openai_status(429, "workspace is out of budget"),
        _openai_status(429, "subscription_sharing_usage_limit_exceeded"),
        _openai_status(
            429,
            "subscription_sharing_workplace_individual_usage_limit_exceeded",
        ),
        _openai_status(429, '{"code":1308,"message":"usage limit reached"}'),
        _openai_status(
            429,
            "rate limited",
            body={"error": {"code": 1308, "message": "plan limit"}},
        ),
        _openai_status(429, "You reached your monthly allowance on this plan"),
        _openai_status(429, "Monthly Google AI Ultra allowance reached"),
        _openai_status(429, "model is not available on the Google AI Ultra plan"),
    ],
    ids=[
        "monthly-limit",
        "available-balance",
        "go-usage-limit",
        "free-usage-limit",
        "quota-exceeded",
        "out-of-budget",
        "chatgpt-sharing",
        "chatgpt-workplace-sharing",
        "zai-1308-text",
        "zai-1308-body-code",
        "google-ultra-allowance-regex",
        "google-ultra-monthly",
        "google-ultra-model-unavailable",
    ],
)
def test_normalize_api_error_pi_quota_markers_are_not_retryable(raw: Any) -> None:
    result = normalize_api_error(raw)

    assert result.error_class is ErrorClass.QUOTA, raw
    assert is_retryable_error(result) is False, raw


def test_normalize_api_error_code_13080_is_not_zai_quota() -> None:
    raw = _openai_status(429, '{"code":13080,"message":"rate limited"}')

    result = normalize_api_error(raw)

    assert result.error_class is ErrorClass.TRANSIENT
    assert is_retryable_error(result) is True


def test_normalize_api_error_preserves_retry_after_on_quota_rate_limit() -> None:
    raw = _openai_status(
        429,
        "quota exhausted",
        headers={"Retry-After": "9"},
        body={"error": {"code": "insufficient_quota"}},
    )
    result = normalize_api_error(raw)

    assert isinstance(result, RateLimitError)
    assert result.error_class is ErrorClass.QUOTA
    assert result.retry_after_seconds == 9.0


def test_normalize_api_error_transport_and_unknown_classes() -> None:
    timeout = normalize_api_error(openai.APITimeoutError(request=_OPENAI_REQ))
    connection = normalize_api_error(
        anthropic.APIConnectionError(request=_ANTHROPIC_REQ)
    )
    unknown = normalize_api_error(RuntimeError("boom"))

    assert timeout.error_class is ErrorClass.TRANSIENT
    assert connection.error_class is ErrorClass.TRANSIENT
    assert isinstance(unknown, APIStatusError)
    assert unknown.status_code is None
    assert unknown.error_class is ErrorClass.UNKNOWN


def test_normalize_google_api_error_extracts_code_attribute() -> None:
    cases = [
        (
            google_errors.ClientError(
                402, {"error": {"code": 402, "message": "payment required"}}
            ),
            APIStatusError,
            ErrorClass.QUOTA,
        ),
        (
            google_errors.ClientError(
                404, {"error": {"code": 404, "message": "model not found"}}
            ),
            APIStatusError,
            ErrorClass.NOT_FOUND,
        ),
        (
            google_errors.ClientError(
                429, {"error": {"code": 429, "message": "rate limit"}}
            ),
            RateLimitError,
            ErrorClass.TRANSIENT,
        ),
        (
            google_errors.ServerError(
                503, {"error": {"code": 503, "message": "unavailable"}}
            ),
            APIStatusError,
            ErrorClass.TRANSIENT,
        ),
    ]

    for raw, expected_type, expected_class in cases:
        result = normalize_api_error(raw)
        assert isinstance(result, expected_type), raw
        assert result.status_code == raw.code, raw
        assert result.error_class is expected_class, raw


class _FailingGoogleModels:
    def __init__(self, exc: Exception, *, stream: bool = False) -> None:
        self.exc = exc
        self.stream = stream

    async def generate_content(self, **kwargs: Any) -> Any:
        raise self.exc

    async def generate_content_stream(self, **kwargs: Any) -> Any:
        async def _events() -> Any:
            raise self.exc
            yield

        return _events()


def _google_provider(exc: Exception, *, stream: bool = False) -> GoogleProvider:
    provider = GoogleProvider(
        ProviderConfig(
            provider="google",
            api_key="test-key",
            model="gemini-2.5-flash",
        )
    )
    provider.client = SimpleNamespace(
        aio=SimpleNamespace(models=_FailingGoogleModels(exc, stream=stream))
    )
    return provider


@pytest.mark.asyncio
async def test_google_provider_create_extracts_api_error_code() -> None:
    exc = google_errors.ClientError(
        402, {"error": {"code": 402, "message": "payment required"}}
    )
    provider = _google_provider(exc)

    with pytest.raises(APIStatusError) as info:
        await provider.create_chat_completion([{"role": "user", "content": "hi"}])

    assert info.value.status_code == 402
    assert info.value.error_class is ErrorClass.QUOTA
    assert is_retryable_error(info.value) is False


@pytest.mark.asyncio
async def test_google_provider_stream_error_preserves_google_status_class() -> None:
    exc = google_errors.ClientError(
        404, {"error": {"code": 404, "message": "model not found"}}
    )
    provider = _google_provider(exc, stream=True)

    events = [
        event
        async for event in provider.stream_chat_completion(
            [{"role": "user", "content": "hi"}]
        )
    ]

    error_events = [event for event in events if event.type == "error"]
    assert len(error_events) == 1
    assert error_events[0].error is not None
    assert error_events[0].error.status_code == 404
    assert error_events[0].error.error_class is ErrorClass.NOT_FOUND
    assert error_events[0].error.retryable is False


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (APIStatusError("payment", status_code=402), False),
        (APIStatusError("missing", status_code=404), False),
        (APIStatusError("unprocessable", status_code=422), False),
        (BadRequestError("bad", status_code=400), False),
        (AuthError("bad key"), False),
        (ContextLengthError("too long"), False),
        (APIStatusError("unknown"), False),
        (LlmError("unknown"), False),
        (APIStatusError("timeout", status_code=408), True),
        (RateLimitError("slow down", status_code=429), True),
        (APIStatusError("server", status_code=500), True),
        (APIConnectionError("down"), True),
        (TimeoutError("late"), True),
        (builtins.TimeoutError("builtin"), True),
        (_ASYNCIO_TIMEOUT("asyncio"), True),
        (LlmError("flagged", error_class=ErrorClass.TRANSIENT), True),
    ],
)
def test_is_retryable_error_uses_error_class(
    exc: BaseException, expected: bool
) -> None:
    assert is_retryable_error(exc) is expected


def test_stream_error_round_trips_error_class_and_retry_after() -> None:
    original = RateLimitError(
        "slow down",
        status_code=429,
        retry_after_seconds=9.0,
    )
    payload = StreamError.from_exception(original)

    assert payload.error_class is ErrorClass.TRANSIENT
    assert payload.retry_after_seconds == 9.0
    assert payload.retryable is True

    restored = StreamError.model_validate(payload.model_dump()).to_exception()

    assert isinstance(restored, RateLimitError)
    assert restored.status_code == 429
    assert restored.error_class is ErrorClass.TRANSIENT
    assert restored.retry_after_seconds == 9.0


def test_stream_error_round_trips_non_retryable_class() -> None:
    original = normalize_api_error(_openai_status(402, "payment required"))
    payload = StreamError.from_exception(original)

    assert payload.error_class is ErrorClass.QUOTA
    assert payload.retryable is False

    restored = StreamError.model_validate(payload.model_dump()).to_exception()

    assert restored.error_class is ErrorClass.QUOTA
    assert is_retryable_error(restored) is False


def test_stream_error_accepts_legacy_payload_without_new_fields() -> None:
    payload = StreamError.model_validate(
        {
            "error_type": "AuthError",
            "message": "bad key",
            "status_code": 401,
            "retryable": False,
        }
    )

    assert payload.error_class is None
    assert payload.retry_after_seconds is None

    restored = payload.to_exception()

    assert isinstance(restored, AuthError)
    assert restored.error_class is ErrorClass.AUTH
    assert restored.retry_after_seconds is None


class _UnreadStream(httpx2.AsyncByteStream):
    async def __aiter__(self) -> Any:
        yield b"chunk"


def _unread_httpx2_response(status_code: int = 200) -> httpx2.Response:
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    return httpx2.Response(status_code, request=request, stream=_UnreadStream())


def test_normalize_api_error_skips_unread_streaming_response_text() -> None:
    exc = anthropic.APIStatusError(
        "stream broke",
        response=_unread_httpx2_response(),
        body=None,
    )

    result = normalize_api_error(exc)

    assert isinstance(result, APIStatusError)
    assert result.status_code == 200
    assert is_retryable_error(result) is False


def test_normalize_api_error_maps_anthropic_overloaded_stream() -> None:
    exc = anthropic.APIStatusError(
        "overloaded",
        response=_unread_httpx2_response(),
        body={
            "type": "error",
            "error": {"type": "overloaded_error", "message": "Overloaded"},
        },
    )

    result = normalize_api_error(exc)

    assert isinstance(result, APIStatusError)
    assert result.status_code == 200
    assert result.error_class is ErrorClass.TRANSIENT
    assert is_retryable_error(result) is True


@pytest.mark.parametrize(
    "body",
    [
        {"type": "server_error", "message": "boom"},
        {"error": {"type": "server_error", "message": "boom"}},
        {"error": {"code": "rate_limit_exceeded", "message": "slow down"}},
    ],
)
def test_normalize_api_error_maps_openai_midstream_error_without_status(
    body: Any,
) -> None:
    exc = openai.APIError(
        "mid-stream failure",
        request=httpx2.Request("POST", "https://api.openai.com/v1/chat/completions"),
        body=body,
    )

    result = normalize_api_error(exc)

    assert result.status_code is None
    assert result.error_class is ErrorClass.TRANSIENT
    assert is_retryable_error(result) is True


def test_normalize_api_error_keeps_non_transient_vendor_error_non_retryable() -> None:
    exc = anthropic.APIStatusError(
        "bad request",
        response=_unread_httpx2_response(),
        body={
            "type": "error",
            "error": {"type": "invalid_request_error", "message": "bad"},
        },
    )

    result = normalize_api_error(exc)

    assert result.error_class is not ErrorClass.TRANSIENT
    assert is_retryable_error(result) is False


async def _aiter(items: list[Any]) -> Any:
    for item in items:
        yield item


@pytest.mark.asyncio
async def test_responses_stream_failed_event_marks_transient_error() -> None:
    event = SimpleNamespace(
        type="response.failed",
        response=SimpleNamespace(
            status="failed",
            error=SimpleNamespace(code="server_error", message="boom"),
        ),
    )
    converter = OpenAIResponsesConverter()

    with pytest.raises(APIStatusError) as info:
        async for _ in converter.convert_stream(_aiter([event])):
            pass

    assert info.value.error_class is ErrorClass.TRANSIENT
    assert is_retryable_error(info.value) is True


@pytest.mark.asyncio
async def test_responses_stream_invalid_request_error_stays_non_retryable() -> None:
    event = SimpleNamespace(
        type="error",
        code="invalid_request_error",
        message="bad input",
    )
    converter = OpenAIResponsesConverter()

    with pytest.raises(APIStatusError) as info:
        async for _ in converter.convert_stream(_aiter([event])):
            pass

    assert info.value.error_class is not ErrorClass.TRANSIENT
    assert is_retryable_error(info.value) is False


@pytest.mark.parametrize(
    "exc",
    [
        builtins.TimeoutError("builtin timeout"),
        httpx.ReadTimeout("httpx read timeout"),
        httpx2.ReadTimeout("httpx2 read timeout"),
        google_auth_exceptions.TimeoutError("google auth timeout"),
    ],
)
def test_normalize_api_error_maps_transport_timeouts(exc: Exception) -> None:
    result = normalize_api_error(exc)

    assert isinstance(result, TimeoutError)
    assert result.status_code is None
    assert result.error_class is ErrorClass.TRANSIENT
    assert is_retryable_error(result) is True


@pytest.mark.parametrize(
    "exc",
    [
        httpx.ConnectError("httpx connect"),
        httpx.RemoteProtocolError("httpx remote protocol"),
        httpx2.ConnectError("httpx2 connect"),
        httpx2.RemoteProtocolError("httpx2 remote protocol"),
        ConnectionResetError("reset"),
        BrokenPipeError("pipe"),
        google_auth_exceptions.TransportError("google transport"),
    ],
)
def test_normalize_api_error_maps_transport_connection_errors(
    exc: Exception,
) -> None:
    result = normalize_api_error(exc)

    assert isinstance(result, APIConnectionError)
    assert result.status_code is None
    assert result.error_class is ErrorClass.TRANSIENT
    assert is_retryable_error(result) is True


@pytest.mark.parametrize(
    "exc",
    [
        httpx.LocalProtocolError("local protocol"),
        httpx.UnsupportedProtocol("unsupported protocol"),
        httpx.DecodingError("decode"),
        OSError("generic os error"),
        ValueError("bad value"),
    ],
)
def test_normalize_api_error_leaves_non_transport_errors_non_retryable(
    exc: Exception,
) -> None:
    result = normalize_api_error(exc)

    assert result.error_class is not ErrorClass.TRANSIENT
    assert is_retryable_error(result) is False


def test_normalize_api_error_preserves_existing_llm_error() -> None:
    original = BadRequestError("bad", status_code=400)

    assert normalize_api_error(original) is original


class _PagingPager:
    def __init__(self, exc: Exception) -> None:
        self.exc = exc

    def __aiter__(self) -> Any:
        return self._iterate()

    async def _iterate(self) -> Any:
        yield SimpleNamespace(name="models/gemini-2.5-flash")
        raise self.exc


class _PagingGoogleModels:
    def __init__(self, exc: Exception) -> None:
        self.exc = exc

    async def list(self) -> _PagingPager:
        return _PagingPager(self.exc)


@pytest.mark.asyncio
async def test_google_provider_list_models_normalizes_page_two_timeout() -> None:
    provider = _google_provider(RuntimeError("unused"))
    provider.client = SimpleNamespace(
        aio=SimpleNamespace(models=_PagingGoogleModels(httpx2.ReadTimeout("slow")))
    )

    with pytest.raises(TimeoutError) as info:
        await provider.list_models()

    assert info.value.error_class is ErrorClass.TRANSIENT
    assert is_retryable_error(info.value) is True


def _chat_chunk(**delta: Any) -> SimpleNamespace:
    fields = {"content": None, "tool_calls": None, **delta}
    return SimpleNamespace(
        choices=[SimpleNamespace(delta=SimpleNamespace(**fields), finish_reason=None)],
        usage=None,
    )


def _google_chunk(part: google_types.Part) -> google_types.GenerateContentResponse:
    return google_types.GenerateContentResponse(
        candidates=[google_types.Candidate(content=google_types.Content(parts=[part]))]
    )


_TRUNCATED_STREAMS: dict[str, tuple[type[Any], dict[str, list[Any]]]] = {
    "openai": (
        OpenAICompliantMessageConverter,
        {
            "empty": [],
            "text": [_chat_chunk(content="partial")],
            "tool_call": [
                _chat_chunk(
                    tool_calls=[
                        SimpleNamespace(
                            index=0,
                            id="call_1",
                            function=SimpleNamespace(name="read", arguments='{"pa'),
                        )
                    ]
                )
            ],
        },
    ),
    "anthropic": (
        AnthropicConverter,
        {
            "empty": [],
            "text": [
                SimpleNamespace(
                    type="content_block_delta",
                    index=0,
                    delta=SimpleNamespace(type="text_delta", text="partial"),
                )
            ],
            "tool_call": [
                SimpleNamespace(
                    type="content_block_start",
                    index=0,
                    content_block=SimpleNamespace(
                        type="tool_use", id="toolu_1", name="read"
                    ),
                ),
                SimpleNamespace(
                    type="content_block_delta",
                    index=0,
                    delta=SimpleNamespace(type="input_json_delta", partial_json='{"pa'),
                ),
            ],
        },
    ),
    "responses": (
        OpenAIResponsesConverter,
        {
            "empty": [],
            "text": [
                SimpleNamespace(
                    type="response.output_text.delta", output_index=0, delta="partial"
                )
            ],
            "tool_call": [
                SimpleNamespace(
                    type="response.function_call_arguments.delta",
                    output_index=0,
                    delta='{"pa',
                )
            ],
        },
    ),
    "google": (
        GoogleConverter,
        {
            "empty": [],
            "text": [_google_chunk(google_types.Part(text="partial"))],
            "tool_call": [
                _google_chunk(
                    google_types.Part.from_function_call(name="read", args={"p": 1})
                )
            ],
        },
    ),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("shape", ["empty", "text", "tool_call"])
@pytest.mark.parametrize("vendor", list(_TRUNCATED_STREAMS))
async def test_converter_eof_without_terminal_marker_raises_transient(
    vendor: str, shape: str
) -> None:
    converter_cls, streams = _TRUNCATED_STREAMS[vendor]
    seen: list[str] = []

    with pytest.raises(APIConnectionError) as info:
        async for event in converter_cls().convert_stream(_aiter(streams[shape])):
            seen.append(event.type)

    assert info.value.error_class is ErrorClass.TRANSIENT
    assert "done" not in seen


@pytest.mark.asyncio
async def test_google_blocked_prompt_stream_finishes_as_content_filter() -> None:
    blocked = google_types.GenerateContentResponse(
        prompt_feedback=google_types.GenerateContentResponsePromptFeedback(
            block_reason=google_types.BlockedReason.SAFETY
        )
    )

    events = [e async for e in GoogleConverter().convert_stream(_aiter([blocked]))]

    assert events[-1].type == "done"
    assert events[-1].response.choices[0].finish_reason is FinishReason.CONTENT_FILTER


@pytest.mark.asyncio
async def test_responses_stream_stops_reading_after_terminal_event() -> None:
    completed = SimpleNamespace(
        type="response.completed",
        response=SimpleNamespace(status="completed", output=[], usage=None),
    )
    trailing_error = SimpleNamespace(type="error", code="server_error", message="late")
    converter = OpenAIResponsesConverter()

    events = [
        e async for e in converter.convert_stream(_aiter([completed, trailing_error]))
    ]

    assert [e.type for e in events] == ["stream_start", "done"]

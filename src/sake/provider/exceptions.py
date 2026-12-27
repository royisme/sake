"""Provider-layer exceptions.

All public exceptions are subclasses of :class:`LlmError` so callers can catch
a single type without importing vendor SDK names.
"""

from __future__ import annotations

import builtins
import re
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from enum import StrEnum
from typing import ClassVar

import anthropic
import httpx
import openai

try:
    import httpx2
except ImportError:  # pragma: no cover - optional transport backend
    _HTTPX2_TIMEOUT_TYPES: tuple[type[BaseException], ...] = ()
    _HTTPX2_CONNECTION_TYPES: tuple[type[BaseException], ...] = ()
    _HTTPX2_UNREAD_TYPES: tuple[type[BaseException], ...] = ()
else:
    _HTTPX2_TIMEOUT_TYPES = (httpx2.TimeoutException,)
    _HTTPX2_CONNECTION_TYPES = (
        httpx2.ConnectError,
        httpx2.ReadError,
        httpx2.WriteError,
        httpx2.CloseError,
        httpx2.RemoteProtocolError,
        httpx2.PoolTimeout,
    )
    _HTTPX2_UNREAD_TYPES = (httpx2.ResponseNotRead,)

try:
    from google.auth import exceptions as google_auth_exceptions
except ImportError:  # pragma: no cover - optional auth backend
    _GOOGLE_TIMEOUT_TYPES: tuple[type[BaseException], ...] = ()
    _GOOGLE_CONNECTION_TYPES: tuple[type[BaseException], ...] = ()
else:
    _GOOGLE_TIMEOUT_TYPES = (google_auth_exceptions.TimeoutError,)
    _GOOGLE_CONNECTION_TYPES = (google_auth_exceptions.TransportError,)

__all__ = [
    "APIConnectionError",
    "APIStatusError",
    "AuthError",
    "BadRequestError",
    "ContextLengthError",
    "ErrorClass",
    "LlmError",
    "ProviderError",
    "RateLimitError",
    "TimeoutError",
    "ToolCallError",
    "classify_vendor_error",
    "is_retryable_error",
    "normalize_api_error",
    "vendor_error_class",
]

_QUOTA_MARKERS = (
    "insufficient_quota",
    "insufficient balance",
    "insufficient_balance",
    "billing_hard_limit",
    "billing hard limit",
    "credit balance is too low",
    "gousagelimiterror",
    "freeusagelimiterror",
    "monthly usage limit reached",
    "available balance",
    "out of budget",
    "quota exceeded",
    "subscription_sharing_usage_limit_exceeded",
    "subscription_sharing_workplace_individual_usage_limit_exceeded",
    "monthly google ai ultra allowance reached",
    "is not available on the google ai ultra plan",
)
# Z.ai plan-limit code 1308 (raw JSON text) and Google AI Ultra allowance wording.
_QUOTA_PATTERNS = (
    re.compile(r'"code"\s*:\s*"?1308(?![0-9])'),
    re.compile(r"reached (?:your monthly|today's) .*?(?:allowance|limit)"),
)
# pi treats Z.ai's 1308 as non-retryable; structured codes carry it as a string.
_QUOTA_STRUCTURED_CODES = frozenset({"1308"})
_TRANSIENT_VENDOR_CODES = frozenset(
    {
        "overloaded_error",
        "api_error",
        "rate_limit_error",
        "timeout_error",
        "server_error",
        "internal_error",
        "service_unavailable",
        "unavailable",
        "resource_exhausted",
        "too_many_requests",
        "rate_limit_exceeded",
        "timeout",
        "overloaded",
    }
)
_ERROR_CODE_FIELDS = ("type", "code", "error_type", "error_code")
_TIMEOUT_ERRORS: tuple[type[BaseException], ...] = (
    openai.APITimeoutError,
    anthropic.APITimeoutError,
    builtins.TimeoutError,
    httpx.TimeoutException,
    *_HTTPX2_TIMEOUT_TYPES,
    *_GOOGLE_TIMEOUT_TYPES,
)
_CONNECTION_ERRORS: tuple[type[BaseException], ...] = (
    openai.APIConnectionError,
    anthropic.APIConnectionError,
    httpx.ConnectError,
    httpx.ReadError,
    httpx.WriteError,
    httpx.CloseError,
    httpx.RemoteProtocolError,
    httpx.PoolTimeout,
    ConnectionResetError,
    BrokenPipeError,
    ConnectionAbortedError,
    *_HTTPX2_CONNECTION_TYPES,
    *_GOOGLE_CONNECTION_TYPES,
)
_UNREAD_RESPONSE_ERRORS: tuple[type[BaseException], ...] = (
    httpx.ResponseNotRead,
    *_HTTPX2_UNREAD_TYPES,
)
_CONTEXT_LENGTH_MARKERS = (
    "context length",
    "context_length",
    "maximum context",
    "prompt is too long",
    "input is too long",
)


class ErrorClass(StrEnum):
    """Retry/recovery classification for normalized provider errors."""

    TRANSIENT = "transient"
    QUOTA = "quota"
    AUTH = "auth"
    NOT_FOUND = "not_found"
    CONTEXT = "context"
    INVALID = "invalid"
    UNKNOWN = "unknown"


class LlmError(Exception):
    """Base class for all LLM operation errors."""

    _default_error_class: ClassVar[ErrorClass] = ErrorClass.UNKNOWN

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retry_after_seconds: float | None = None,
        error_class: ErrorClass | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retry_after_seconds = retry_after_seconds
        self.error_class = (
            error_class
            if error_class is not None
            else _derive_error_class(
                status_code,
                message,
                self._default_error_class,
            )
        )


class ProviderError(Exception):
    """Raised when a provider operation fails."""


class ToolCallError(Exception):
    """Raised when a tool call fails."""


class AuthError(LlmError):
    """Raised on 401 / 403 responses — bad or missing credentials."""

    _default_error_class = ErrorClass.AUTH


class RateLimitError(LlmError):
    """Raised on 429 responses — the vendor rate limit was exceeded."""

    _default_error_class = ErrorClass.TRANSIENT


class ContextLengthError(LlmError):
    """Raised when the request exceeds the model's context window (413 or 400)."""

    _default_error_class = ErrorClass.CONTEXT


class BadRequestError(LlmError):
    """Raised on 400 responses that are not context-length related."""

    _default_error_class = ErrorClass.INVALID


class TimeoutError(LlmError):
    """Raised when the vendor SDK reports a request timeout."""

    _default_error_class = ErrorClass.TRANSIENT


class APIConnectionError(LlmError):
    """Raised when the vendor SDK cannot reach the API endpoint."""

    _default_error_class = ErrorClass.TRANSIENT


class APIStatusError(LlmError):
    """Raised for vendor HTTP errors not covered by a more specific subclass."""


def normalize_api_error(exc: Exception) -> LlmError:
    """Translate a vendor SDK exception into an :class:`LlmError` subclass."""
    if isinstance(exc, LlmError):
        return exc
    if isinstance(exc, _TIMEOUT_ERRORS):
        return TimeoutError(
            str(exc),
            status_code=None,
            error_class=ErrorClass.TRANSIENT,
        )
    if isinstance(exc, _CONNECTION_ERRORS):
        return APIConnectionError(
            str(exc),
            status_code=None,
            error_class=ErrorClass.TRANSIENT,
        )

    status = _extract_status_code(exc)
    message = str(exc)
    default_class = ErrorClass.UNKNOWN
    structured = _structured_error_codes(exc)
    if status is None or status < 400:
        vendor_class = vendor_error_class(*structured)
        if vendor_class is not None:
            default_class = vendor_class
    error_class = _derive_error_class(
        status,
        _error_text(exc),
        default_class,
    )
    if structured & _QUOTA_STRUCTURED_CODES:
        error_class = ErrorClass.QUOTA

    if status in (401, 403):
        return AuthError(message, status_code=status, error_class=error_class)
    if status == 429:
        return RateLimitError(
            message,
            status_code=status,
            retry_after_seconds=_retry_after_seconds(exc),
            error_class=error_class,
        )
    if status == 413:
        return ContextLengthError(
            message,
            status_code=status,
            error_class=ErrorClass.CONTEXT,
        )
    if status == 400 and error_class is ErrorClass.CONTEXT:
        return ContextLengthError(
            message,
            status_code=status,
            error_class=ErrorClass.CONTEXT,
        )
    if status == 400:
        return BadRequestError(message, status_code=status, error_class=error_class)
    return APIStatusError(message, status_code=status, error_class=error_class)


def vendor_error_class(*codes: str | None) -> ErrorClass | None:
    """Classify known transient vendor error codes, if any."""
    if any(
        code is not None and code.lower() in _TRANSIENT_VENDOR_CODES for code in codes
    ):
        return ErrorClass.TRANSIENT
    return None


def classify_vendor_error(message: str, *codes: str | None) -> ErrorClass:
    """Classify a status-less vendor error; quota and context text wins over codes."""
    if any(
        code is not None and code.strip() in _QUOTA_STRUCTURED_CODES for code in codes
    ):
        return ErrorClass.QUOTA
    text = " ".join([message, *filter(None, codes)])
    default = vendor_error_class(*codes) or ErrorClass.UNKNOWN
    return _derive_error_class(None, text, default)


def is_retryable_error(exc: BaseException) -> bool:
    """Whether a provider error is transient and worth retrying."""
    if isinstance(exc, builtins.TimeoutError):
        return True
    return getattr(exc, "error_class", None) is ErrorClass.TRANSIENT


def _derive_error_class(
    status_code: int | None,
    text: str,
    default: ErrorClass,
) -> ErrorClass:
    lowered = text.lower()
    if (
        status_code == 402
        or _has_marker(lowered, _QUOTA_MARKERS)
        or any(pattern.search(lowered) for pattern in _QUOTA_PATTERNS)
    ):
        return ErrorClass.QUOTA
    if status_code in (401, 403):
        return ErrorClass.AUTH
    if status_code == 404:
        return ErrorClass.NOT_FOUND
    if status_code == 413:
        return ErrorClass.CONTEXT
    if status_code in (408, 429) or (
        status_code is not None and 500 <= status_code < 600
    ):
        return ErrorClass.TRANSIENT
    if status_code is not None and 400 <= status_code < 500:
        if default is ErrorClass.CONTEXT or _has_marker(
            lowered, _CONTEXT_LENGTH_MARKERS
        ):
            return ErrorClass.CONTEXT
        return ErrorClass.INVALID
    if (status_code is None or status_code < 400) and _has_marker(
        lowered, _CONTEXT_LENGTH_MARKERS
    ):
        return ErrorClass.CONTEXT
    return default


def _has_marker(text: str, markers: tuple[str, ...]) -> bool:
    return any(marker in text for marker in markers)


def _extract_status_code(exc: Exception) -> int | None:
    for attr in ("status_code", "code"):
        value = getattr(exc, attr, None)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return None


def _error_text(exc: Exception) -> str:
    parts = [str(exc)]
    for attr in ("body", "details"):
        _append_strings(getattr(exc, attr, None), parts)
    response = getattr(exc, "response", None)
    if response is not None:
        try:
            response_text = getattr(response, "text", None)
        except _UNREAD_RESPONSE_ERRORS:
            response_text = None
        if isinstance(response_text, str):
            parts.append(response_text)
    return " ".join(parts).lower()


def _structured_error_codes(exc: Exception) -> set[str]:
    codes: list[str] = []
    for attr in _ERROR_CODE_FIELDS:
        value = getattr(exc, attr, None)
        if isinstance(value, str):
            codes.append(value.lower())
    for attr in ("body", "details"):
        _collect_error_codes(getattr(exc, attr, None), codes)
    return set(codes)


def _collect_error_codes(value: object, out: list[str], depth: int = 0) -> None:
    if depth > 5 or not isinstance(value, dict):
        return
    for key in _ERROR_CODE_FIELDS:
        item = value.get(key)
        if isinstance(item, str):
            out.append(item.lower())
        elif key == "code" and isinstance(item, int) and not isinstance(item, bool):
            out.append(str(item))
    nested = value.get("error")
    if nested is not None:
        _collect_error_codes(nested, out, depth + 1)


def _append_strings(value: object, out: list[str], depth: int = 0) -> None:
    if depth > 5:
        return
    if isinstance(value, str):
        out.append(value)
    elif isinstance(value, dict):
        for key, item in value.items():
            if isinstance(key, str):
                out.append(key)
            _append_strings(item, out, depth + 1)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _append_strings(item, out, depth + 1)


def _retry_after_seconds(exc: Exception) -> float | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    raw = headers.get("retry-after") or headers.get("Retry-After")
    if raw is None:
        return None
    try:
        seconds = float(raw)
    except ValueError:
        try:
            retry_at = parsedate_to_datetime(raw)
        except (TypeError, ValueError, IndexError, OverflowError):
            return None
        if retry_at.tzinfo is None:
            retry_at = retry_at.replace(tzinfo=UTC)
        seconds = (retry_at - datetime.now(UTC)).total_seconds()
    return max(0.0, seconds)

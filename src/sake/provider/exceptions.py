"""Provider-layer exceptions.

All public exceptions are subclasses of :class:`LlmError` so callers can catch
a single type without importing vendor SDK names.
"""

from __future__ import annotations

from datetime import UTC, datetime
from email.utils import parsedate_to_datetime

import anthropic
import openai

__all__ = [
    "APIConnectionError",
    "APIStatusError",
    "AuthError",
    "BadRequestError",
    "ContextLengthError",
    "LlmError",
    "ProviderError",
    "RateLimitError",
    "TimeoutError",
    "ToolCallError",
    "is_retryable_error",
    "normalize_api_error",
]

_CONTEXT_LENGTH_MARKERS = (
    "context length",
    "context_length",
    "maximum context",
    "prompt is too long",
    "input is too long",
)


class LlmError(Exception):
    """Base class for all LLM operation errors.

    Args:
        message: Human-readable description of the error.
        status_code: HTTP status code from the vendor response, if applicable.
    """

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retry_after_seconds: float | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retry_after_seconds = retry_after_seconds


class ProviderError(Exception):
    """Raised when a provider operation fails."""


class ToolCallError(Exception):
    """Raised when a tool call fails."""


class AuthError(LlmError):
    """Raised on 401 / 403 responses — bad or missing credentials."""


class RateLimitError(LlmError):
    """Raised on 429 responses — the vendor rate limit was exceeded."""


class ContextLengthError(LlmError):
    """Raised when the request exceeds the model's context window (413 or 400)."""


class BadRequestError(LlmError):
    """Raised on 400 responses that are not context-length related."""


# These names intentionally shadow builtins and vendor SDK names within OUR namespace.
class TimeoutError(LlmError):
    """Raised when the vendor SDK reports a request timeout."""


class APIConnectionError(LlmError):
    """Raised when the vendor SDK cannot reach the API endpoint."""


class APIStatusError(LlmError):
    """Raised for vendor HTTP errors not covered by a more specific subclass."""


def normalize_api_error(exc: Exception) -> LlmError:
    """Translate a vendor SDK exception into the appropriate :class:`LlmError` subclass.

    The caller is responsible for raising the result::

        try:
            response = self.client...create(...)
        except LlmError:
            raise
        except Exception as exc:
            raise normalize_api_error(exc) from exc

    Args:
        exc: The raw vendor exception to normalize.

    Returns:
        A :class:`LlmError` subclass instance wrapping the original error.
    """
    # Transport errors — check before status_code (APITimeoutError has no status_code)
    if isinstance(exc, (openai.APITimeoutError, anthropic.APITimeoutError)):
        return TimeoutError(str(exc), status_code=None)
    if isinstance(exc, (openai.APIConnectionError, anthropic.APIConnectionError)):
        return APIConnectionError(str(exc), status_code=None)

    # Status-code-based errors
    status = getattr(exc, "status_code", None)
    message = str(exc)

    if status in (401, 403):
        return AuthError(message, status_code=status)
    if status == 429:
        return RateLimitError(
            message,
            status_code=status,
            retry_after_seconds=_retry_after_seconds(exc),
        )
    if status == 413:
        return ContextLengthError(message, status_code=status)
    if status == 400:
        typed_marker = " ".join(
            value for value in (_error_code(exc), _error_type(exc)) if value
        )
        if any(marker in typed_marker for marker in _CONTEXT_LENGTH_MARKERS):
            return ContextLengthError(message, status_code=status)
        lowered = message.lower()
        if any(marker in lowered for marker in _CONTEXT_LENGTH_MARKERS):
            return ContextLengthError(message, status_code=status)
        return BadRequestError(message, status_code=status)

    # Fallback: any other 4xx/5xx, or unknown errors with no status_code
    return APIStatusError(message, status_code=status)


def is_retryable_error(exc: LlmError) -> bool:
    """Whether a normalized provider error is transient and worth retrying.

    Single source of truth shared by the streaming classifier
    (:class:`~sake.provider.types.stream.StreamError`) and the agent loop's
    provider-retry policy, so the two cannot drift apart.
    """
    if isinstance(
        exc, (APIConnectionError, APIStatusError, RateLimitError, TimeoutError)
    ):
        return True
    return exc.status_code is not None and exc.status_code >= 500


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


def _error_code(exc: Exception) -> str | None:
    return _nested_error_value(exc, "code")


def _error_type(exc: Exception) -> str | None:
    return _nested_error_value(exc, "type")


def _nested_error_value(exc: Exception, key: str) -> str | None:
    body = getattr(exc, "body", None)
    if not isinstance(body, dict):
        return None
    error = body.get("error", body)
    if not isinstance(error, dict):
        return None
    value = error.get(key)
    return value.lower() if isinstance(value, str) else None

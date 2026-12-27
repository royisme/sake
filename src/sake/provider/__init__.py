from typing import Any

from sake.provider import clients as _clients  # noqa: F401  (registers providers)
from sake.provider.client import ProviderClient, ProviderClientFactory
from sake.provider.exceptions import (
    APIConnectionError,
    APIStatusError,
    AuthError,
    BadRequestError,
    ContextLengthError,
    ErrorClass,
    LlmError,
    ProviderError,
    RateLimitError,
    TimeoutError,
    ToolCallError,
    normalize_api_error,
)
from sake.provider.fallback import (
    CircuitBreakerConfig,
    FallbackEvent,
    FallbackProviderClient,
    FallbackTarget,
)
from sake.provider.pricing import (
    CostBreakdown,
    MeterSummary,
    SessionTokenMeter,
    compute_usage_cost,
)
from sake.provider.settings import Settings
from sake.provider.types.enums import Provider, ReasoningLevel, Role
from sake.provider.types.tool import ToolFunction, ToolInput, ToolSpec


def create_client(spec: str, **overrides: Any) -> ProviderClient:
    """Create a provider client from a ``"provider@model"`` spec string.

    Thin convenience wrapper over :meth:`ProviderClientFactory.from_spec`.

    Example:
        client = create_client("openai@gpt-5.5")
        client = create_client("anthropic@claude-opus-4-8", api_key="sk-...")
    """
    return ProviderClientFactory.from_spec(spec, **overrides)


__all__ = [
    "APIConnectionError",
    "APIStatusError",
    "AuthError",
    "BadRequestError",
    "CircuitBreakerConfig",
    "ContextLengthError",
    "CostBreakdown",
    "ErrorClass",
    "FallbackEvent",
    "FallbackProviderClient",
    "FallbackTarget",
    "LlmError",
    "MeterSummary",
    "Provider",
    "ProviderClient",
    "ProviderClientFactory",
    "ProviderError",
    "RateLimitError",
    "ReasoningLevel",
    "Role",
    "SessionTokenMeter",
    "Settings",
    "TimeoutError",
    "ToolCallError",
    "ToolFunction",
    "ToolInput",
    "ToolSpec",
    "compute_usage_cost",
    "create_client",
    "normalize_api_error",
]

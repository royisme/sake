import math

from pydantic import BaseModel, ConfigDict, ValidationInfo, field_validator

from sake.provider.streaming import (
    DEFAULT_STREAM_FIRST_TIMEOUT,
    DEFAULT_STREAM_IDLE_TIMEOUT,
)
from sake.provider.types.enums import ReasoningLevel


class ProviderConfig(BaseModel):
    """Runtime configuration for a single provider client instance.

    Distinct from :class:`ProviderMetadata`, which is static, code-defined
    capability information. A ``ProviderConfig`` is what you (or a config file)
    supply to instantiate one client. ``extra="forbid"`` turns typos in config
    files into validation errors instead of silently-ignored keys.
    """

    model_config = ConfigDict(extra="forbid")

    provider: str | None = None
    model: str | None = None
    api_key: str | None = None
    base_url: str | None = None
    timeout: float | None = None

    stream_first_timeout: float = DEFAULT_STREAM_FIRST_TIMEOUT
    """Seconds from opening a stream to its first progress chunk."""

    stream_idle_timeout: float = DEFAULT_STREAM_IDLE_TIMEOUT
    """Longest silence in seconds between later progress chunks."""

    reasoning: ReasoningLevel | None = None
    """Thinking/reasoning effort for this profile. ``None`` → fall back to the
    model registry default, else off. A ``StrEnum``, so TOML ``reasoning =
    "medium"`` validates directly."""

    max_tokens: int | None = None
    """Max output tokens per request. ``None`` → registry default, else the
    client's built-in floor. Must exceed the thinking budget when reasoning is
    on, or the provider rejects the request."""

    @field_validator(
        "timeout", "stream_first_timeout", "stream_idle_timeout", mode="before"
    )
    @classmethod
    def _validate_timeout(cls, value: object, info: ValidationInfo) -> object:
        if value is None:
            return None
        message = f"{info.field_name} must be a positive finite number"
        if isinstance(value, bool):
            raise ValueError(message)
        try:
            numeric = float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(message) from exc
        if not math.isfinite(numeric) or numeric <= 0:
            raise ValueError(message)
        return numeric

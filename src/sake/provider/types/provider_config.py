from pydantic import BaseModel, ConfigDict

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

    reasoning: ReasoningLevel | None = None
    """Thinking/reasoning effort for this profile. ``None`` → fall back to the
    model registry default, else off. A ``StrEnum``, so TOML ``reasoning =
    "medium"`` validates directly."""

    max_tokens: int | None = None
    """Max output tokens per request. ``None`` → registry default, else the
    client's built-in floor. Must exceed the thinking budget when reasoning is
    on, or the provider rejects the request."""

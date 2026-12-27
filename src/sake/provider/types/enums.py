"""Domain enums shared across the provider layer.

These are ``StrEnum``s, so each member *is* a string: ``Role.USER == "user"`` is
true and the value serializes to ``"user"`` in JSON. That lets us compare against
raw dict payloads and vendor SDK wire formats without sprinkling string literals
through the codebase.
"""

from enum import StrEnum


class Provider(StrEnum):
    """Built-in provider names (the key registered in the factory)."""

    OPENAI = "openai"
    OPENAI_RESPONSES = "openai-responses"
    ANTHROPIC = "anthropic"
    GOOGLE = "google"


class Role(StrEnum):
    """Chat message roles, matching the OpenAI/Anthropic message vocabulary."""

    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"
    TOOL = "tool"


class ReasoningLevel(StrEnum):
    """Provider-agnostic reasoning effort hint for simple calls."""

    NONE = "none"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    XHIGH = "xhigh"
    MAX = "max"

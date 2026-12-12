"""Shared base for provider message converters.

Each provider converter translates between the framework's OpenAI-shaped types
(``Message`` / ``CompletionResponse``) and that provider's native wire format.
This base centralizes the normalization helper that every converter needs, so the
per-provider subclasses only hold provider-specific logic.
"""

from abc import ABC, abstractmethod
from typing import Any

from sake.provider.types.completion_response import CompletionResponse
from sake.provider.types.message import Message, MessageInput


class BaseMessageConverter(ABC):
    """Base class for normalizing ``MessageInput`` payloads before conversion."""

    #: Tool-call discriminator shared by the OpenAI/Anthropic tool wire formats.
    TOOL_TYPE_FUNCTION = "function"

    @abstractmethod
    def convert_response(self, response: Any) -> CompletionResponse:
        """Normalize a provider-native response into a ``CompletionResponse``."""
        ...

    @staticmethod
    def _normalize(messages: list[MessageInput]) -> list[Message]:
        """Coerce every element to a typed ``Message``, validating dicts."""
        return [
            m if isinstance(m, Message) else Message.model_validate(m) for m in messages
        ]


__all__ = ["BaseMessageConverter", "Message", "MessageInput"]

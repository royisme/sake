from enum import StrEnum

from pydantic import BaseModel, Field

from sake.provider.types.enums import Role
from sake.provider.types.message import CompletionUsage, Message


class FinishReason(StrEnum):
    STOP = "stop"
    TOOL_CALLS = "tool_calls"
    LENGTH = "length"
    CONTENT_FILTER = "content_filter"
    ERROR = "error"


def _default_message() -> Message:
    return Message(role=Role.ASSISTANT)


class Choice(BaseModel):
    finish_reason: FinishReason | None = None
    finish_reason_detail: str | None = None
    message: Message = Field(default_factory=_default_message)
    intermediate_messages: list[Message] = Field(default_factory=list)


class CompletionResponse(BaseModel):
    """Normalized response that conforms to the OpenAI response shape."""

    choices: list[Choice] = Field(default_factory=lambda: [Choice()])
    usage: CompletionUsage | None = None
    served_model: str | None = None

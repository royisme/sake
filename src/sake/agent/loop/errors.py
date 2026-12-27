"""Loop-local exceptions."""

from sake.provider.exceptions import LlmError

OUTPUT_TRUNCATED_EMPTY_MESSAGE = (
    "Response truncated at max_tokens (finish_reason=length) with empty output; "
    "increase max_tokens or reduce reasoning effort."
)


class OutputTruncatedEmpty(LlmError):
    """Output tokens ran out before the model returned text or tool calls."""

    stop_reason = "output_truncated_empty"


class IncompleteResponse(LlmError):
    """A provider ended the response early for a reason other than token limits."""

    stop_reason = "response_incomplete"


class LoopStateError(RuntimeError):
    """Raised when a provider response or stream violates loop expectations."""

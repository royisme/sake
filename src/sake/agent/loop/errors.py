"""Loop-local exceptions."""


class LoopStateError(RuntimeError):
    """Raised when a provider response or stream violates loop expectations."""

"""Task-local host session identity for frontend callbacks."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

_SESSION_ID: ContextVar[str | None] = ContextVar("host_session_id", default=None)


def current_session_id() -> str | None:
    """Return the host session currently invoking frontend code."""
    return _SESSION_ID.get()


@contextmanager
def bind_session(session_id: str) -> Iterator[None]:
    """Associate frontend callbacks with their originating host session."""
    token = _SESSION_ID.set(session_id)
    try:
        yield
    finally:
        _SESSION_ID.reset(token)


__all__ = ["bind_session", "current_session_id"]

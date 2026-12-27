"""Shared helpers for core tool implementations."""

import contextlib
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


def resolve_path(root: Path, path: str) -> str:
    """Resolve a tool path against the workspace root."""
    candidate = Path(path)
    with contextlib.suppress(RuntimeError):
        candidate = candidate.expanduser()
    return str(candidate if candidate.is_absolute() else root / candidate)


def coerce_input(input_data: BaseModel, model: type[T]) -> T:
    """Coerce executor-provided BaseModel instances into a concrete input model."""
    if isinstance(input_data, model):
        return input_data
    return model.model_validate(input_data.model_dump())


def cap_text(text: str, max_bytes: int) -> tuple[str, bool]:
    """Return a UTF-8-safe prefix capped by byte count."""
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text, False
    clipped = encoded[:max_bytes].decode("utf-8", errors="ignore")
    return clipped, True

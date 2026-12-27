"""Shared replay of failures attached to persisted assistant responses."""

from collections.abc import Iterable

from sake.agent.loop.errors import (
    OUTPUT_TRUNCATED_EMPTY_MESSAGE,
    IncompleteResponse,
    OutputTruncatedEmpty,
)
from sake.agent.runtime.tape import TapeEntry, TapeEntryKind


def recorded_response_errors(entries: Iterable[TapeEntry]) -> dict[int, str]:
    """Index response errors by assistant entry ID for active-lineage replay."""
    errors: dict[int, str] = {}
    assistant_id: int | None = None
    message: str | None = None
    for entry in entries:
        if entry.kind_value == TapeEntryKind.ASSISTANT:
            assistant_id, message = entry.id, None
        elif entry.kind_value == TapeEntryKind.USER:
            assistant_id, message = None, None
        elif entry.kind_value == TapeEntryKind.EVENT:
            event_type = entry.payload.get("type")
            data = entry.payload.get("data")
            if event_type == "loop.start":
                assistant_id, message = None, None
            elif event_type == "loop.error" and isinstance(data, dict):
                raw_message = data.get("message")
                message = raw_message if isinstance(raw_message, str) else None
            elif event_type == "loop.finish":
                if assistant_id is not None and isinstance(data, dict):
                    reason = data.get("stop_reason")
                    if reason == OutputTruncatedEmpty.stop_reason:
                        errors[assistant_id] = message or OUTPUT_TRUNCATED_EMPTY_MESSAGE
                    elif reason == IncompleteResponse.stop_reason and message:
                        errors[assistant_id] = message
                assistant_id, message = None, None
    return errors

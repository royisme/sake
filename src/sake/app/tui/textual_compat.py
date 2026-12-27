"""Isolation for Textual 8.2.8 MarkdownStream private and timing contracts."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

_log = logging.getLogger(__name__)

__all__ = ["salvage_pending", "stop_markdown_stream", "write_markdown_chunk"]


def salvage_pending(stream: Any) -> str:
    """Drain Textual's private pending queue after an unstarted-task stop."""
    pending = getattr(stream, "_pending", None)
    if not pending:
        return ""
    text = "".join(pending)
    pending.clear()
    return text


async def stop_markdown_stream(stream: Any, assistant: Any | None) -> None:
    """Stop a MarkdownStream, salvaging pending text on the 8.2.8 cancel quirk."""
    try:
        await stream.stop()
    except asyncio.CancelledError:
        current = asyncio.current_task()
        if current is not None and current.cancelling():
            raise
        text = salvage_pending(stream)
        if text and assistant is not None:
            await assistant.append(text)


async def write_markdown_chunk(stream: Any, chunk: str) -> bool:
    """Write a chunk; return False only when it failed before enqueueing."""
    try:
        await stream.write(chunk)
    except asyncio.CancelledError:
        raise
    except Exception:
        _log.exception("markdown stream write failed")
        return False
    return True

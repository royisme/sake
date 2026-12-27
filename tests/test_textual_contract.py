"""Contract tests against the real Textual 8.2.8 MarkdownStream."""

import asyncio
from typing import Any

import pytest
from textual.widgets.markdown import MarkdownStream

from sake.app.tui import textual_compat


class _RecordingWidget:
    def __init__(self) -> None:
        self.parts: list[str] = []

    async def append(self, content: Any) -> None:
        self.parts.append(str(content))


@pytest.mark.asyncio
async def test_write_enqueues_before_first_await_and_cancelled_chunk_appears_once() -> (
    None
):
    widget = _RecordingWidget()
    stream = MarkdownStream(widget)  # type: ignore[arg-type]
    stream.start()
    task = asyncio.create_task(stream.write("hello"))
    asyncio.get_running_loop().call_soon(task.cancel)
    with pytest.raises(asyncio.CancelledError):
        await task
    await stream.stop()
    assert "".join(widget.parts) == "hello"


@pytest.mark.asyncio
async def test_write_after_stop_raises_and_does_not_enqueue() -> None:
    widget = _RecordingWidget()
    stream = MarkdownStream(widget)  # type: ignore[arg-type]
    stream.start()
    await stream.write("first")
    await stream.stop()
    with pytest.raises(RuntimeError):
        await stream.write("second")
    assert "".join(widget.parts) == "first"
    assert stream._pending == []


@pytest.mark.asyncio
async def test_stop_unstarted_task_raises_and_pending_is_salvageable() -> None:
    widget = _RecordingWidget()
    stream = MarkdownStream(widget)  # type: ignore[arg-type]
    stream.start()
    stream._pending.append("buffered ")
    with pytest.raises(asyncio.CancelledError):
        await stream.stop()
    assert widget.parts == []
    assert stream._pending == ["buffered "]
    assert textual_compat.salvage_pending(stream) == "buffered "
    assert stream._pending == []
    assert textual_compat.salvage_pending(stream) == ""


@pytest.mark.asyncio
async def test_stop_markdown_stream_salvages_pending_into_assistant() -> None:
    widget = _RecordingWidget()
    stream = MarkdownStream(widget)  # type: ignore[arg-type]
    stream.start()
    stream._pending.append("buffered ")
    await textual_compat.stop_markdown_stream(stream, widget)
    assert widget.parts == ["buffered "]
    assert stream._pending == []

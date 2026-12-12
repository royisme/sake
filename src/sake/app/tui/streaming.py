"""Assistant stream rendering helpers for the TUI."""

import asyncio
from typing import Any

from textual.containers import Vertical
from textual.css.query import NoMatches
from textual.widgets import Markdown

from sake.agent.runtime.events import RuntimeEvent
from sake.app.tui import ui_sync
from sake.app.tui.attachments import format_user_transcript, parse_entry_images
from sake.app.tui.motion import WaitLineData
from sake.app.tui.render import message_view, role_tag
from sake.app.tui.turn_view import ThinkingBlock, TurnHeader
from sake.app.tui.widgets import ActionSpinner, AssistantMessageView
from sake.provider.types import StreamEvent


async def open_assistant_segment(app: Any) -> None:
    """Close the current text segment and start a fresh one at the tail."""
    await app._stop_stream()
    transcript_view = app._transcript
    if not app._turn_had_assistant:
        if getattr(transcript_view, "active_turn_header", None) is None:
            await transcript_view.append(role_tag("assistant"))
        app._turn_had_assistant = True
    app._active_assistant = AssistantMessageView(classes="assistant")
    await transcript_view.append(app._active_assistant)
    app._active_stream = Markdown.get_stream(app._active_assistant)
    app._streamed_any = True


async def show_assistant_text(app: Any, text: str) -> None:
    """Mount a static assistant message for non-streaming and error fallback."""
    transcript_view = app._transcript
    if not app._turn_had_assistant:
        if getattr(transcript_view, "active_turn_header", None) is None:
            await transcript_view.append(role_tag("assistant"))
        app._turn_had_assistant = True
    view = AssistantMessageView(classes="assistant")
    await transcript_view.append(view)
    await view.update(text)


async def append_message(app: Any, role: str, content: str) -> None:
    """Append a complete non-streaming message to the transcript."""
    transcript_view = app._transcript
    await transcript_view.append(role_tag(role))
    await transcript_view.append(message_view(role, content))


async def append_user_message(
    app: Any,
    content: str,
    *,
    badge: str | None = None,
) -> None:
    """Append a user message (or auto-injected nudge) at the transcript tail."""
    transcript_view = app._transcript
    await transcript_view.append(role_tag("user", badge=badge))
    await transcript_view.append(message_view("user", content))


async def prepare_injected_user_turn(app: Any) -> None:
    """Seal active assistant blocks before mounting mid-run injected user messages."""
    await app._stop_stream()
    await finish_thinking_block(app)
    transcript_view = getattr(app, "_transcript", None)
    if transcript_view is not None:
        transcript_view.active_activity_group = None
        transcript_view.active_turn_header = None
    app._turn_had_assistant = False


async def on_runtime_event(app: Any, event: RuntimeEvent) -> None:
    """Handle runtime bus events for mid-run steering/follow-up/nudge injection."""
    if event.type != "steering.injected":
        return
    raw_count = event.data.get("count", 0)
    count = (
        raw_count
        if isinstance(raw_count, int) and not isinstance(raw_count, bool)
        else 0
    )
    if count <= 0:
        return
    tape = getattr(getattr(getattr(app, "runtime", None), "record", None), "tape", None)
    if tape is None:
        return
    user_entries = [entry for entry in tape.lineage() if entry.kind_value == "user"][
        -count:
    ]
    if not user_entries:
        return
    await prepare_injected_user_turn(app)
    dock = None
    try:
        dock = app._dock()
    except NoMatches:
        dock = None
    is_auto = event.data.get("source") == "pre_stop"
    badge = "auto" if is_auto else None
    for entry in user_entries:
        raw_text = entry.payload.get("content")
        text = raw_text if isinstance(raw_text, str) else ""
        images = parse_entry_images(entry.payload)
        rendered = format_user_transcript(text, images)
        if dock is not None and not is_auto:
            dock.consume_pending(text, display_text=rendered)
        await append_user_message(app, rendered, badge=badge)
    if dock is not None and getattr(app, "runtime", None) is not None:
        dock.sync_pending_from_runtime(app.runtime)
    ui_sync.sync_chrome(app)


def _update_spinner(app: Any, data: WaitLineData) -> None:
    spinner = app._active_spinner
    if spinner is None:
        return
    if spinner._data.primary == data.primary and spinner._data.kind == data.kind:
        return
    spinner.update_data(data)


async def ensure_turn_header(app: Any) -> TurnHeader | None:
    """Mount the turn header once for the current turn."""
    transcript_view = app._transcript
    if transcript_view.active_turn_header is not None:
        return transcript_view.active_turn_header
    sm = transcript_view.state_machine
    if sm.current_turn is None:
        sm.start_turn(transcript_view.last_user_prompt)
    header = TurnHeader(sm.current_turn, classes="role-assistant")
    transcript_view.active_turn_header = header
    app._turn_had_assistant = True
    await transcript_view.append(header)
    return header


async def finish_thinking_block(app: Any) -> None:
    """Finish the active thinking block, if it is still running."""
    transcript_view = getattr(app, "_transcript", None)
    if transcript_view is None:
        return
    thinking = getattr(transcript_view, "active_thinking", None)
    if thinking is None:
        return
    if not thinking.finished:
        sm = transcript_view.state_machine
        sm.finish_thinking()
        turn = sm.current_turn
        thinking.finish(turn.thinking_duration_s if turn is not None else None)
    transcript_view.active_thinking = None


async def on_stream_event(app: Any, event: StreamEvent, *, sync: bool = True) -> None:
    """Stream sink that keeps Markdown writes ordered and live status visible."""
    if event.type in ("thinking_start", "thinking_delta"):
        _update_spinner(app, WaitLineData(primary="Thinking…", kind="model_wait"))
        transcript_view = app._transcript
        sm = transcript_view.state_machine
        sm.on_thinking(event.delta or "")
        await ensure_turn_header(app)
        if transcript_view.active_thinking is None:
            block = ThinkingBlock(event.delta or "")
            transcript_view.active_thinking = block
            await transcript_view.append(block)
        elif event.delta:
            transcript_view.active_thinking.append_delta(event.delta)
        if sync:
            ui_sync.sync_chrome(app)
        return
    if event.type == "tool_call_start":
        _update_spinner(app, WaitLineData(primary="Preparing tools…", kind="tool_wait"))
        await finish_thinking_block(app)
        return
    if event.type == "done":
        if app._stream_done_has_tool_calls(event):
            _update_spinner(
                app, WaitLineData(primary="Running tools…", kind="tool_wait")
            )
            return
        _update_spinner(app, WaitLineData(primary="Finishing…", kind="model_wait"))
        return
    if event.type == "text_start":
        _update_spinner(app, WaitLineData(primary="Writing…", kind="model_stream"))
        await finish_thinking_block(app)
        await app._stop_stream()
        app._active_assistant = None
        return
    if event.type == "text" and event.delta is not None:
        _update_spinner(app, WaitLineData(primary="Writing…", kind="model_stream"))
        await finish_thinking_block(app)
        if event.delta:
            if app._active_stream is None:
                transcript_view = getattr(app, "_transcript", None)
                if transcript_view is not None:
                    transcript_view.active_activity_group = None
                await app._open_assistant_segment()
            if app._active_stream is not None:
                await app._active_stream.write(event.delta)
        elif app._active_stream is not None:
            await app._active_stream.write(event.delta)
    # Do not also handle "text_delta"; converters dual-emit it with "text".


async def stop_stream(app: Any) -> None:
    """Flush and close the active Markdown stream."""
    stream = app._active_stream
    assistant = app._active_assistant
    try:
        if stream is not None:
            try:
                await stream.stop()
            except asyncio.CancelledError:
                current = asyncio.current_task()
                if current is not None and current.cancelling():
                    raise
                # Textual 8.2.8 MarkdownStream.stop() cancels an unstarted
                # _task before its try/except block, raising CancelledError.
                pending = getattr(stream, "_pending", None)
                if pending and assistant is not None:
                    text = "".join(pending)
                    pending.clear()
                    if text:
                        await assistant.append(text)
    finally:
        app._active_stream = None
        app._active_assistant = None


def _turn_status_slot(app: Any) -> Vertical | None:
    try:
        return app.query_one("#turn-status", Vertical)
    except NoMatches:
        return None


async def mount_spinner(app: Any) -> None:
    """Mount an ActionSpinner anchored above the composer for the current turn."""
    slot = _turn_status_slot(app)
    spinner = ActionSpinner()
    app._active_spinner = spinner
    if slot is not None:
        await slot.remove_children()
        await slot.mount(spinner)
        return
    await app._transcript.append(spinner)


def stop_spinner(app: Any) -> None:
    """Stop the active spinner and empty the fixed one-row turn status slot."""
    if app._active_spinner is not None:
        app._active_spinner.stop()
        app._active_spinner = None
    slot = _turn_status_slot(app)
    if slot is not None:
        slot.remove_children()

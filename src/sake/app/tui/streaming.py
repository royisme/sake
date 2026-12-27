"""Assistant stream rendering helpers for the TUI."""

import contextlib
from typing import Any

from textual.containers import Vertical
from textual.css.query import NoMatches
from textual.widgets import Markdown

from sake.agent.runtime.events import RuntimeEvent
from sake.agent.runtime.surface import AUTO_INJECTED_SOURCES
from sake.app.tui import ui_sync
from sake.app.tui.attachments import format_user_transcript, parse_entry_images
from sake.app.tui.motion import WaitLineData
from sake.app.tui.render import message_view, role_tag
from sake.app.tui.segment_stream import SegmentStream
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
    assistant = AssistantMessageView(classes="assistant")
    await transcript_view.append(assistant)
    app._segment = SegmentStream(
        Markdown.get_stream(assistant),
        assistant,
        owner=app,
    )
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
    expected_runtime: Any = None,
) -> None:
    """Append a user message (or auto-injected nudge) at the transcript tail."""
    transcript_view = app._transcript
    await transcript_view.append(role_tag("user", badge=badge))
    if (
        expected_runtime is not None
        and getattr(app, "runtime", None) is not expected_runtime
    ):
        return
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


def served_model_line(data: Any) -> str | None:
    """Format the one-line served-model drift notice, or ``None`` if unusable."""
    if not isinstance(data, dict):
        return None
    requested = data.get("requested_model")
    served = data.get("served_model")
    if not isinstance(requested, str) or not isinstance(served, str):
        return None
    if not requested or not served:
        return None
    line = f"model: requested={requested} served={served}"
    previous = data.get("previous_served_model")
    if isinstance(previous, str) and previous:
        line += f" previous={previous}"
    return line


async def on_runtime_event(app: Any, event: RuntimeEvent) -> None:
    """Render provider notices and mid-run user messages."""
    if event.type == "subagent.lifecycle":
        app._refresh_task_tree()
        from sake.app.tui.views.sidebar.state import schedule_data_refresh

        with contextlib.suppress(Exception):
            sidebar = app.query_one("#sidebar")
            schedule_data_refresh(sidebar, force=True)
        ui_sync.sync_chrome(app)
        return
    if event.type == "loop.provider_retry":
        await app._stop_stream()
        await finish_thinking_block(app)
        _update_spinner(app, WaitLineData(primary="Retrying…", kind="model_wait"))
        await append_message(app, "system", "Provider request failed. Retrying…")
        return
    if event.type == "provider.served_model":
        line = served_model_line(event.data)
        if line is not None:
            await append_message(app, "system", line)
        return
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
    runtime = getattr(app, "runtime", None)
    tape = getattr(getattr(runtime, "record", None), "tape", None)
    if tape is None:
        return
    user_entries = [entry for entry in tape.lineage() if entry.kind_value == "user"][
        -count:
    ]
    if not user_entries:
        return
    await prepare_injected_user_turn(app)
    if getattr(app, "runtime", None) is not runtime:
        return
    dock = None
    try:
        dock = app._dock()
    except NoMatches:
        dock = None
    is_auto = event.data.get("source") in AUTO_INJECTED_SOURCES
    badge = "auto" if is_auto else None
    for entry in user_entries:
        if getattr(app, "runtime", None) is not runtime:
            return
        raw_text = entry.payload.get("content")
        text = raw_text if isinstance(raw_text, str) else ""
        images = parse_entry_images(entry.payload)
        rendered = format_user_transcript(text, images)
        if dock is not None and not is_auto:
            dock.consume_pending(text, display_text=rendered)
        await append_user_message(app, rendered, badge=badge, expected_runtime=runtime)
    if dock is not None and getattr(app, "runtime", None) is runtime:
        dock.sync_pending_from_runtime(runtime)
    if getattr(app, "runtime", None) is runtime:
        ui_sync.sync_chrome(app)


def _update_spinner(app: Any, data: WaitLineData) -> None:
    spinner = app._active_spinner
    if spinner is None:
        return
    current = spinner._data
    if data.right_summary is None and current.right_summary:
        from dataclasses import replace as _replace

        data = _replace(data, right_summary=current.right_summary)
    if (
        current.primary == data.primary
        and current.kind == data.kind
        and current.resolved_shinobi_state == data.resolved_shinobi_state
        and current.token_in == data.token_in
        and current.token_out == data.token_out
    ):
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


async def _flush_reveal(app: Any) -> None:
    segment = getattr(app, "_segment", None)
    if segment is not None:
        await segment.flush()


async def on_stream_event(app: Any, event: StreamEvent, *, sync: bool = True) -> None:
    """Stream sink that keeps Markdown writes ordered and live status visible."""
    if event.type in ("thinking_start", "thinking_delta"):
        _update_spinner(app, WaitLineData(primary="Thinking…", kind="model_wait"))
        if event.type == "thinking_start":
            # Seal any in-flight text before the thinking block mounts, so
            # interleaved thinking never appears above still-revealing text.
            await _flush_reveal(app)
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
        await _flush_reveal(app)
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
        return
    if event.type == "text_end":
        await _flush_reveal(app)
        return
    if event.type == "text" and event.delta is not None:
        _update_spinner(app, WaitLineData(primary="Writing…", kind="model_stream"))
        await finish_thinking_block(app)
        if event.delta:
            if getattr(app, "_segment", None) is None:
                transcript_view = getattr(app, "_transcript", None)
                if transcript_view is not None:
                    transcript_view.active_activity_group = None
                await app._open_assistant_segment()
            segment = getattr(app, "_segment", None)
            if segment is not None:
                if segment.paced:
                    segment.feed(event.delta)
                else:
                    await segment.write(event.delta)
    # Do not also handle "text_delta"; converters dual-emit it with "text".


async def stop_stream(app: Any) -> None:
    """Flush and close the active Markdown stream."""
    segment = getattr(app, "_segment", None)
    if segment is not None:
        await segment.aclose()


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
        slot.display = True
        await slot.remove_children()
        await slot.mount(spinner)
        slot.display = True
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
        slot.display = False


async def show_transient(
    app: Any, data: WaitLineData, *, duration_s: float = 2.0
) -> None:
    """Show a short-lived result in the turn-status slot, then yield it."""
    if app._active_spinner is None:
        try:
            await mount_spinner(app)
        except (NoMatches, RuntimeError, AttributeError, LookupError):
            return
    spinner = app._active_spinner
    if spinner is None:
        return
    slot = _turn_status_slot(app)
    if slot is not None:
        slot.display = True
    spinner.play_transient(data, duration_s=duration_s)


def interrupt_spinner(app: Any) -> None:
    spinner = getattr(app, "_active_spinner", None)
    if spinner is None:
        return
    slot = _turn_status_slot(app)
    if slot is not None:
        slot.display = True
    spinner.interrupt()


def fail_spinner(app: Any, detail: str | None) -> None:
    spinner = getattr(app, "_active_spinner", None)
    if spinner is None:
        return
    slot = _turn_status_slot(app)
    if slot is not None:
        slot.display = True
    short = " ".join(str(detail or "").split())[:80] or None
    spinner.fail(short)


async def show_success_transient(app: Any, done: int, total: int) -> None:
    """Show the all-tasks-done result briefly before yielding the slot."""
    data = WaitLineData(
        primary=f"{done}/{total} tasks completed",
        kind="success",
        shinobi_state="success",
    )
    await show_transient(app, data, duration_s=2.0)


async def show_rollback_transient(app: Any, label: str = "Rewound") -> None:
    """Show the rollback result briefly before yielding the slot."""
    data = WaitLineData(
        primary=label,
        kind="success",
        shinobi_state="rollback",
    )
    await show_transient(app, data, duration_s=2.0)

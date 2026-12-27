"""Turn submission and Ctrl+C/ESC/Ctrl+D interrupt handling for the TUI.

Phase C-H2: turn execution is owned by the in-process AgentHost. Interrupt
state (abort/running/idle) is read from ``host.snapshot(active_session_id)``,
not from a Textual worker; ``cancel`` is the host public method used for
interrupts. The ``_run_turn`` worker survives only to give mid-turn modals
(approval /login ``push_screen_wait``) a Textual worker context — it does not
own the agent run.
"""

import contextlib
import time
from collections.abc import Callable, Sequence
from typing import Any

from textual.css.query import NoMatches

from sake.agent.harness import AdmissionDecision
from sake.agent.harness.ask import Choice, Question
from sake.agent.harness.queues import BusyMode
from sake.agent.loop import LoopStatus
from sake.app.tui import streaming, suggestion, ui_sync
from sake.app.tui.attachments import format_user_transcript
from sake.app.tui.render import message_view, role_tag
from sake.app.tui.turn_settlement import (
    handoff_next_pending,
    has_queues,
    is_active_owner,
    is_armed_judge_goal,
    settle_final_turn,
    sync_pending_if_active,
    wait_for_turn,
)
from sake.app.tui.turn_state import TurnRecord, TurnState
from sake.app.tui.turn_view import TurnDivider
from sake.app.tui.widgets import Composer
from sake.host import HostTurnResult
from sake.provider.types import ImageAttachment


def _attachment_bar(app: Any) -> Any:
    with contextlib.suppress(Exception):
        return app._dock().attachment_bar
    return None


def _has_draft_attachments(app: Any) -> bool:
    bar = _attachment_bar(app)
    return bool(bar is not None and bar.has_attachments())


def start_turn(
    app: Any,
    text: str,
    images: Sequence[ImageAttachment] = (),
    busy_mode: BusyMode | None = None,
) -> None:
    """Launch the turn through the in-process host."""
    if busy_mode is not None:
        app._run_turn(text, tuple(images), busy_mode=busy_mode)
    elif images:
        app._run_turn(text, tuple(images))
    else:
        app._run_turn(text)


async def submit_text(
    app: Any,
    text: str,
    images: Sequence[ImageAttachment] = (),
    busy_mode: BusyMode | None = None,
) -> None:
    """Submit one user message or slash command."""
    assert app.mode is not None
    if busy_mode is not None:
        await app.mode.submit_text(text, images=tuple(images), busy_mode=busy_mode)
    elif images:
        await app.mode.submit_text(text, images=tuple(images))
    else:
        await app.mode.submit_text(text)


async def mount_user_turn(
    app: Any,
    text: str,
    images: Sequence[ImageAttachment] = (),
    *,
    wall_time: str | None = None,
    target_sid: str | None = None,
    target_runtime: Any = None,
) -> TurnRecord:
    """Start a conversation turn and append divider + user message to transcript."""
    attached = tuple(images)
    rendered = format_user_transcript(text, attached)
    transcript_view = app._transcript
    sm = transcript_view.state_machine
    turn = sm.start_turn(text, wall_time=wall_time)
    transcript_view.reset_for_turn()
    transcript_view.last_user_prompt = text
    transcript_view.last_user_images = attached
    await transcript_view.append(TurnDivider(turn.started_wall))
    if not is_active_owner(app, target_sid, target_runtime):
        return turn
    await transcript_view.append(role_tag("user"))
    if not is_active_owner(app, target_sid, target_runtime):
        return turn
    await transcript_view.append(message_view("user", rendered))
    return turn


async def submit_user_turn(
    app: Any,
    text: str,
    images: Sequence[ImageAttachment] = (),
    busy_mode: BusyMode | None = None,
    *,
    target_sid: str | None = None,
    target_runtime: Any = None,
    on_busy_admitted: Callable[[], None] | None = None,
) -> None:
    """Admit one user turn through the in-process AgentHost."""
    assert app.host is not None
    sid = target_sid if target_sid is not None else app.active_session_id
    runtime = target_runtime if target_runtime is not None else app.runtime
    assert runtime is not None and sid is not None
    attached = tuple(images)
    rendered = format_user_transcript(text, attached)
    was_process = False
    cycle_one_settled = False

    async def on_turn(ctx: Any) -> Any:
        nonlocal was_process, cycle_one_settled
        if ctx.decision in (AdmissionDecision.FOLLOW_UP, AdmissionDecision.STEER):
            if on_busy_admitted is not None:
                on_busy_admitted()
            if is_active_owner(app, sid, runtime):
                with contextlib.suppress(NoMatches):
                    dock = app._dock()
                    if has_queues(runtime):
                        dock.sync_pending_from_runtime(runtime)
                    else:
                        dock.enqueue_pending(
                            text,
                            display_text=rendered,
                            mode=ctx.decision.value,
                        )
            return None
        if ctx.decision != AdmissionDecision.PROCESS:
            return None
        was_process = True
        if is_active_owner(app, sid, runtime):
            await mount_user_turn(
                app,
                text,
                attached,
                target_sid=sid,
                target_runtime=runtime,
            )
            if is_active_owner(app, sid, runtime):
                ui_sync.sync_chrome(app)
        result = await app._run_agent_turn(
            text,
            images=attached,
            target_sid=sid,
            target_runtime=runtime,
        )
        cycle_one_settled = getattr(
            result, "status", None
        ) != LoopStatus.MAX_STEPS or not is_armed_judge_goal(runtime)
        return HostTurnResult(loop_result=result)

    completed_cleanly = False
    handed_off = False
    app._prompt_suggestion_defer_depth = (
        getattr(app, "_prompt_suggestion_defer_depth", 0) + 1
    )
    try:
        submit_kwargs: dict[str, Any] = {"on_turn": on_turn}
        if attached:
            submit_kwargs["images"] = attached
        if busy_mode is not None:
            submit_kwargs["busy_mode"] = busy_mode
        submission = await app.host.submit(sid, text, **submit_kwargs)
        final_result = await wait_for_turn(submission)
        final_loop = getattr(final_result, "loop_result", None)
        final_status = getattr(final_loop, "status", None)
        final_stop_reason = getattr(final_loop, "stop_reason", None)
        completed_cleanly = was_process and final_status in (
            LoopStatus.COMPLETED,
            None,
        )
        if was_process:
            await settle_final_turn(
                app,
                final_loop,
                sid,
                runtime,
                cycle_one_settled=cycle_one_settled,
                update_header=_update_turn_header,
            )
            if (
                final_status == LoopStatus.COMPLETED
                and final_stop_reason != "tool_terminate"
            ):
                handed_off = handoff_next_pending(app, sid, runtime, submit_user_turn)
                if handed_off:
                    completed_cleanly = False
            elif final_status not in (LoopStatus.COMPLETED, None):
                sync_pending_if_active(app, sid, runtime)
        elif final_loop is not None and final_status is LoopStatus.TOOL_ERROR:
            app.notify(final_loop.error or "", severity="error", markup=False)
    finally:
        active_now = is_active_owner(app, sid, runtime)
        if was_process and active_now:
            ui_sync.finish_turn_chrome(app)
        depth = max(0, getattr(app, "_prompt_suggestion_defer_depth", 1) - 1)
        app._prompt_suggestion_defer_depth = depth
        if depth == 0:
            pending = getattr(app, "_deferred_prompt_suggestion", None)
            app._deferred_prompt_suggestion = None
            if (
                completed_cleanly
                and active_now
                and pending is not None
                and not handed_off
            ):
                await suggestion.on_prompt_suggestion(app, pending)


async def run_agent_turn(
    app: Any,
    text: str,
    images: Sequence[ImageAttachment] = (),
    target_sid: str | None = None,
    target_runtime: Any = None,
) -> Any:
    """Run one PROCESS turn through the agent loop with streaming."""
    runtime = target_runtime if target_runtime is not None else app.runtime
    assert runtime is not None
    if not is_active_owner(app, target_sid, runtime):
        return (
            await runtime.submit_user(text, images=images)
            if images
            else await runtime.submit_user(text)
        )
    await app._mount_spinner()
    await streaming.ensure_turn_header(app)
    app._turn_had_assistant = True
    ui_sync.sync_chrome(app)
    app._streamed_any = False
    try:
        result = (
            await runtime.submit_user(text, images=images)
            if images
            else await runtime.submit_user(text)
        )
    finally:
        if is_active_owner(app, target_sid, runtime):
            await app._stop_stream()
    if not is_active_owner(app, target_sid, runtime):
        return result
    if result.status == LoopStatus.COMPLETED:
        app._transcript.state_machine.complete_turn(
            answer_text=result.assistant_text or ""
        )
        if not app._streamed_any and result.assistant_text:
            await app._show_assistant_text(result.assistant_text)
    elif result.status == LoopStatus.CANCELLED:
        app._transcript.state_machine.interrupt_turn()
        streaming.interrupt_spinner(app)
        ui_sync.sync_chrome(app)
        _update_turn_header(app)
    elif result.status == LoopStatus.MAX_STEPS:
        if not is_armed_judge_goal(runtime):
            max_steps = runtime.loop_config.max_steps
            await app._show_assistant_text(
                f"**stopped:** step cap reached (max_steps={max_steps}) — "
                "press Enter to continue, or unset prefs.max_steps / "
                "set SAKE_MAX_STEPS=0 for unlimited."
            )
            if is_active_owner(app, target_sid, runtime):
                app._transcript.state_machine.interrupt_turn()
                _update_turn_header(app)
                sync_pending_if_active(app, target_sid, runtime)
    else:
        await streaming.finish_thinking_block(app)
        error = result.error or result.stop_reason or result.status.value
        await app._show_assistant_text(f"**error:** {error}")
        if is_active_owner(app, target_sid, runtime):
            app._transcript.state_machine.fail_turn(error, stderr=result.error or "")
            streaming.fail_spinner(app, error)
    if is_active_owner(app, target_sid, runtime):
        app._active_assistant = None
        app._streamed_any = False
        app._turn_had_assistant = False
    return result


def _update_turn_header(app: Any) -> None:
    header = getattr(app._transcript, "active_turn_header", None)
    turn = app._transcript.state_machine.current_turn
    if header is not None and turn is not None:
        header.update_turn(turn)


async def action_retry_failed(app: Any) -> None:
    """Re-submit the last prompt after a failed turn."""
    sm = app._transcript.state_machine
    prompt = app._transcript.last_user_prompt
    if sm.state is TurnState.FAILED and prompt:
        app._start_turn(prompt, images=app._transcript.last_user_images)


async def action_fix_failed(app: Any) -> None:
    """Ask the agent to fix the failed step."""
    sm = app._transcript.state_machine
    turn = sm.current_turn
    if sm.state is not TurnState.FAILED or turn is None:
        return
    error = turn.failed_error or "unknown error"
    prompt = app._transcript.last_user_prompt
    fix = (
        f"Fix the failed step: {error}. Original task: {prompt}"
        if prompt
        else f"Fix the failed step: {error}"
    )
    app._start_turn(fix)


async def action_continue_interrupted(app: Any) -> None:
    """Continue work from an interrupted turn."""
    if app._transcript.state_machine.state is TurnState.INTERRUPTED:
        app._start_turn("Continue the interrupted work")


async def action_background_step(app: Any) -> None:
    """Move the active foreground shell command to a background job."""
    if app._transcript.state_machine.state is not TurnState.RUNNING:
        return
    bg_fn = getattr(getattr(app, "runtime", None), "background_active_step", None)
    if callable(bg_fn) and bg_fn():
        app.notify("Moving command to background…")
        ui_sync.sync_chrome(app)
        return
    app.notify("No running shell command to move to background.")


def _is_running(app: Any) -> bool:
    """True when the host owns an active run for the active session.

    Phase C-H2: execution truth is the AgentHost, not the Textual worker. This
    helper reads ``host.snapshot(active_session_id).status`` so the interrupt
    state machine never queries ``asyncio.all_tasks`` or the worker registry.
    """
    if app.host is None or app.active_session_id is None:
        return False
    return app.host.snapshot(app.active_session_id).status.value in (
        "running",
        "waiting",
    )


async def action_ctrl_c(app: Any) -> None:
    """Implement draft-clear, arm, and exit Ctrl+C states.

    A non-empty composer is only ever cleared. With the composer empty the
    first press arms the exit gesture (notification + transcript hint, never a
    steering message); a second press within the interrupt window aborts the
    running turn (if any) and exits. Ctrl+D remains the single-press quit.
    """
    composer = app.query_one("#prompt-input", Composer)
    bar = _attachment_bar(app)
    if composer.text or (bar is not None and bar.has_attachments()):
        composer.reset_input_history()
        composer.text = ""
        composer.suggestion = ""
        with contextlib.suppress(Exception):
            if bar is not None:
                bar.clear()
        app._hide_slash_complete()
        app._last_ctrl_c = None
        return
    now = time.monotonic()
    within_window = (
        app._last_ctrl_c is not None
        and now - app._last_ctrl_c < app._CTRL_C_INTERRUPT_WINDOW
    )
    if within_window:
        if _is_running(app):
            await app._abort_turn()
        await ctrl_d_quit(app)
        app._last_ctrl_c = None
        return
    app._last_ctrl_c = now
    if _is_running(app):
        app.notify("Press Ctrl+C again to stop the turn and exit")
        await app._append_message(
            "system", "◐ press Ctrl+C again to stop the turn and exit"
        )
    else:
        app.notify("Press Ctrl+C again to exit")
        await app._append_message("system", "◐ press Ctrl+C again to exit")


async def ctrl_d_quit(app: Any) -> None:
    """Quit on Ctrl+D, confirming once when host work is active."""
    composer = app.query_one("#prompt-input", Composer)
    if composer.text or _has_draft_attachments(app):
        return  # don't discard a draft
    active = []
    host = app.host
    if host is not None:
        for meta in host.list_sessions():
            if host.snapshot(meta.id).status.value in ("running", "waiting"):
                active.append(meta)
    if active:
        assert host is not None
        answer = await app.ask_user(
            Question(
                prompt=f"Stop {len(active)} active session(s) and exit?",
                options=[
                    Choice(label="Stop and exit", value="accept"),
                    Choice(label="Keep running", value="deny"),
                ],
            )
        )
        if answer != "accept":
            app._dock().focus_input()
            return
        await host.stop()
    await app._goodbye_exit()


async def action_escape(app: Any) -> None:
    """ESC interrupts a running turn — two-press (MiMo-style).

    Idle: no-op (ESC does nothing when nothing is running). Running: first ESC
    primes an interrupt counter (UI hint), a second ESC within the interrupt
    window force-aborts the turn. Mirrors MiMo-Code's session_interrupt.
    """
    # First ESC while a turn runs primes; second within the window aborts.
    if not _is_running(app):
        app._last_escape = None
        return
    now = time.monotonic()
    within_window = (
        getattr(app, "_last_escape", None) is not None
        and now - app._last_escape < app._CTRL_C_INTERRUPT_WINDOW
    )
    if within_window:
        app._last_escape = None
        await app._abort_turn()
    else:
        app._last_escape = now
        app.notify("Press Esc again to interrupt")
        await app._append_message("system", "⊘ Press Esc again to interrupt")


async def action_copy_selection(app: Any) -> None:
    """Copy non-empty selected transcript text to the clipboard."""
    text = app.screen.get_selected_text()
    if text:
        app.copy_to_clipboard(text)
        app.notify("Copied to clipboard.")


async def abort_turn(app: Any) -> None:
    """Cancel the host-owned run for the active session immediately."""
    app._last_ctrl_c = None
    assert app.host is not None and app.active_session_id is not None
    cancelled = app.runtime.subagents_in_flight if app.runtime is not None else 0
    # host.cancel cancels + awaits the running task so spinner/stream teardown
    # has no orphan task.
    await app.host.cancel(app.active_session_id)
    await app._stop_stream()
    streaming.interrupt_spinner(app)
    msg = "⊘ Interrupted"
    if cancelled:
        msg += f"  ({cancelled} sub-agent{'s' if cancelled != 1 else ''} cancelled)"
    await app._append_message("system", msg)
    turn = app._transcript.state_machine.interrupt_turn()
    if turn is not None:
        _update_turn_header(app)
    ui_sync.sync_chrome(app)

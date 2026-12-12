"""Tool lifecycle rendering helpers for the TUI."""

import time
from dataclasses import replace
from typing import Any, Literal

from sake.agent.runtime.tool_events import ToolEvent
from sake.app.tui import ui_sync
from sake.app.tui.motion import MotionKind, WaitLineData
from sake.app.tui.render import role_tag
from sake.app.tui.tool_views import ToolCallView, ToolCallViewData
from sake.app.tui.tool_views.formatters import extract_duration_s
from sake.app.tui.turn_state import (
    StepRecord,
    StepState,
    extract_wrote_file,
    summarize_tool_args,
)
from sake.app.tui.turn_view import ActivityGroupView
from sake.provider.types import StreamEvent


def stream_done_has_tool_calls(event: StreamEvent) -> bool:
    """Return true when a done event ends with pending tool calls."""
    response = event.response
    if response is None or not response.choices:
        return False
    return bool(response.choices[0].message.tool_calls)


def update_spinner_for_tool_start(app: Any, event: ToolEvent) -> None:
    """Switch the wait-line copy when a tool starts."""
    if app._active_spinner is None:
        return
    by_tool: dict[str, tuple[MotionKind, str]] = {
        "bash": ("bash", "Running shell command…"),
        "read": ("read", "Reading files…"),
        "write": ("write", "Writing files…"),
        "edit": ("edit", "Editing files…"),
    }
    kind, primary = by_tool.get(event.tool_name, ("tool_wait", "Running tools…"))
    app._active_spinner.update_data(WaitLineData(primary=primary, kind=kind))


def reset_spinner_after_tools(app: Any) -> None:
    """Return the spinner to model-wait copy after all tool views finish."""
    if app._active_spinner is None:
        return
    transcript_view = getattr(app, "_transcript", None)
    sm = getattr(transcript_view, "state_machine", None)
    turn = getattr(sm, "current_turn", None) if sm is not None else None
    if turn is not None:
        if any(s.state == StepState.RUNNING for s in turn.steps):
            return
    elif app._tool_views:
        return
    app._active_spinner.update_data(
        WaitLineData(primary="Thinking…", kind="model_wait")
    )


async def _mount_step_in_group(app: Any, step: StepRecord) -> ActivityGroupView:
    transcript_view = app._transcript
    if (
        not app._turn_had_assistant
        and getattr(transcript_view, "active_turn_header", None) is None
    ):
        await transcript_view.append(role_tag("assistant"))
        app._turn_had_assistant = True
    group = transcript_view.active_activity_group
    needs_mount = group is None
    if group is None:
        group = ActivityGroupView()
        transcript_view.active_activity_group = group
    transcript_view.activity_group_closed = False
    group.upsert_step(step)
    if needs_mount:
        await transcript_view.append(group)
    return group


async def on_tool_event(app: Any, event: ToolEvent, *, sync: bool = True) -> None:
    """Map a tool lifecycle event to a ToolCallView widget."""
    view = app._tool_views.get(event.tool_call_id)
    transcript_view = getattr(app, "_transcript", None)
    sm = getattr(transcript_view, "state_machine", None)

    if event.phase == "start":
        step = None
        if sm is not None:
            step = sm.start_step(
                event.tool_call_id,
                event.tool_name,
                summarize_tool_args(event.tool_name, event.arguments or {}),
            )
        # Internal data holder only: tools render via ActivityGroupView,
        # never as a duplicate mounted ToolCallView in #transcript.
        view = ToolCallView(event.tool_name)
        app._tool_views[event.tool_call_id] = view
        app._update_spinner_for_tool_start(event)
        view.update(
            ToolCallViewData(
                tool_name=event.tool_name,
                arguments=event.arguments or {},
                phase="start",
                status="pending",
                started_at=time.monotonic(),
            )
        )
        if transcript_view is not None and sm is not None and step is not None:
            await _mount_step_in_group(app, step)
        if sync:
            ui_sync.sync_chrome(app)
        return

    if view is None:
        if sync:
            ui_sync.sync_chrome(app)
        return

    if event.phase == "update":
        chunk = event.update.content if event.update else ""
        step = sm.update_step_output(event.tool_call_id, chunk) if sm else None
        if (
            step is not None
            and transcript_view is not None
            and transcript_view.active_activity_group is not None
        ):
            transcript_view.active_activity_group.upsert_step(step)
        prev = view.data
        new_content = prev.content + chunk
        upd_meta = (
            event.update.metadata if event.update and event.update.metadata else {}
        )
        view.update(
            replace(
                prev,
                content=new_content,
                phase="update",
                metadata={**prev.metadata, **upd_meta},
            )
        )
        return

    result = event.result
    status: Literal["success", "error"] = (
        "success" if result is not None and result.status == "ok" else "error"
    )
    prev = view.data
    merged_meta = {
        **prev.metadata,
        **(result.metadata if result else {}),
    }
    duration_s = extract_duration_s(merged_meta, prev.started_at)
    content = result.content if result else prev.content
    view.update(
        replace(
            prev,
            status=status,
            phase="finish",
            content=content,
            metadata=merged_meta,
            duration_s=duration_s,
        )
    )
    app._tool_views.pop(event.tool_call_id, None)
    if sm is not None:
        meta = result.metadata if result else {}
        raw_exit = meta.get("exit_code", meta.get("returncode"))
        ok = status == "success"
        error_reason = None
        if not ok:
            error_reason = next(
                (ln.strip() for ln in content.splitlines() if ln.strip()), None
            )
        args = prev.arguments if prev.arguments else (event.arguments or {})
        step = sm.finish_step(
            event.tool_call_id,
            ok=ok,
            exit_code=int(raw_exit) if isinstance(raw_exit, int) else None,
            line_count=len(content.splitlines()) if content else None,
            full_output=content,
            duration_s=duration_s,
            error_reason=error_reason,
            wrote_file=extract_wrote_file(event.tool_name, args),
        )
        if (
            step is not None
            and transcript_view is not None
            and transcript_view.active_activity_group is not None
        ):
            transcript_view.active_activity_group.upsert_step(step)
    app._reset_spinner_after_tools()
    if sync:
        ui_sync.sync_chrome(app)

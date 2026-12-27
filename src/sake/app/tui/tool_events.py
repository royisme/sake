"""Tool lifecycle rendering helpers for the TUI."""

import contextlib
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
from sake.redact import redact_text


def _run_code_summary_and_preview(arguments: dict[str, Any]) -> tuple[str, list[str]]:
    raw_code = redact_text(str(arguments.get("code", "")))
    lines = [ln.rstrip() for ln in raw_code.splitlines() if ln.strip()]
    if not lines:
        return "python", []
    summary = lines[0].strip()
    if len(lines) > 1:
        summary = f"{summary} ({len(lines)}L)"
    preview = [f"code: {ln[:100]}" for ln in lines[:4]]
    return summary, preview


READ_ONLY_TOOLS = frozenset({"read", "glob", "grep", "find", "list", "search"})


def _running_steps(app: Any) -> list[Any]:
    transcript_view = getattr(app, "_transcript", None)
    sm = getattr(transcript_view, "state_machine", None)
    turn = getattr(sm, "current_turn", None) if sm is not None else None
    if turn is None:
        return []
    return [s for s in turn.steps if s.state == StepState.RUNNING]


def _tool_wait_data(tool_name: str, count: int = 1) -> WaitLineData:
    if count >= 2:
        return WaitLineData(
            primary=f"Running {count} tools…",
            kind="tool_wait",
            shinobi_state="batch",
        )
    if tool_name in READ_ONLY_TOOLS:
        primary = "Reading files…" if tool_name == "read" else f"Running {tool_name}…"
        return WaitLineData(primary=primary, kind="read", shinobi_state="read")
    by_tool: dict[str, tuple[MotionKind, str]] = {
        "bash": ("bash", "Running shell command…"),
        "write": ("write", "Writing files…"),
        "edit": ("edit", "Editing files…"),
    }
    kind, primary = by_tool.get(tool_name, ("tool_wait", f"Running {tool_name}…"))
    return WaitLineData(primary=primary, kind=kind)


def running_wait_data(app: Any) -> WaitLineData:
    """Wait data for the currently running steps, else model-wait."""
    running = _running_steps(app)
    if running:
        return _tool_wait_data(running[-1].tool_name, len(running))
    return WaitLineData(primary="Thinking…", kind="model_wait", shinobi_state="think")


def _with_right_summary(app: Any, data: WaitLineData) -> WaitLineData:
    if data.right_summary is not None:
        return data
    spinner = getattr(app, "_active_spinner", None)
    preserved = getattr(getattr(spinner, "_data", None), "right_summary", None)
    if preserved:
        return replace(data, right_summary=preserved)
    with contextlib.suppress(AttributeError, RuntimeError, LookupError):
        computed = ui_sync.right_summary_for(app, getattr(app, "runtime", None))
        if computed:
            return replace(data, right_summary=computed)
    return data


def _finish_wait_data(
    tool_name: str,
    *,
    ok: bool,
    exit_code: int | None,
    denied: bool = False,
) -> WaitLineData | None:
    if denied:
        return None
    if tool_name in {"write", "edit"} and ok:
        return WaitLineData(primary="Saved", kind="write", shinobi_state="save")
    if tool_name == "bash":
        if ok and exit_code == 0:
            return WaitLineData(
                primary=f"Command finished (exit {exit_code})",
                kind="bash",
                shinobi_state="cmdDone",
                exit_code=exit_code,
            )
        if not ok or (exit_code is not None and exit_code != 0):
            return WaitLineData(primary="Failed", kind="error", shinobi_state="fail")
        return None
    if not ok:
        return WaitLineData(primary="Failed", kind="error", shinobi_state="fail")
    return None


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
    app._active_spinner.update_data(
        _with_right_summary(
            app, _tool_wait_data(event.tool_name, len(_running_steps(app)) or 1)
        )
    )


def reset_spinner_after_tools(app: Any) -> None:
    """Return the spinner to model-wait copy after all tool views finish."""
    if app._active_spinner is None:
        return
    running = _running_steps(app)
    if running:
        app._active_spinner.update_data(
            _with_right_summary(
                app, _tool_wait_data(running[-1].tool_name, len(running))
            )
        )
        return
    transcript_view = getattr(app, "_transcript", None)
    sm = getattr(transcript_view, "state_machine", None)
    if sm is None and getattr(app, "_tool_views", None):
        return
    app._active_spinner.update_data(
        _with_right_summary(
            app,
            WaitLineData(primary="Thinking…", kind="model_wait", shinobi_state="think"),
        )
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
            args_dict = event.arguments or {}
            if event.tool_name == "run_code":
                args_summary, code_preview = _run_code_summary_and_preview(args_dict)
            else:
                args_summary = summarize_tool_args(event.tool_name, args_dict)
                code_preview = []
            step = sm.start_step(event.tool_call_id, event.tool_name, args_summary)
            if code_preview:
                step.progress_lines.extend(code_preview)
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
        upd_meta = (
            event.update.metadata if event.update and event.update.metadata else {}
        )
        step = sm.update_step_output(event.tool_call_id, chunk) if sm else None
        if (
            step is not None
            and event.tool_name == "run_code"
            and (upd_meta.get("nested_tool") or chunk.strip().startswith("→ "))
        ):
            step.dispatch_count = (step.dispatch_count or 0) + 1
            clean = redact_text(chunk).strip()
            if clean:
                step.progress_lines.append(clean[:120])
        if (
            step is not None
            and transcript_view is not None
            and transcript_view.active_activity_group is not None
        ):
            transcript_view.active_activity_group.upsert_step(step)
        prev = view.data
        new_content = prev.content + chunk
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
        raw_diff = meta.get("diff")
        step = sm.finish_step(
            event.tool_call_id,
            ok=ok,
            exit_code=int(raw_exit) if isinstance(raw_exit, int) else None,
            line_count=len(content.splitlines()) if content else None,
            full_output=content,
            duration_s=duration_s,
            error_reason=error_reason,
            wrote_file=extract_wrote_file(event.tool_name, args),
            diff=raw_diff if isinstance(raw_diff, dict) else None,
        )
        if step is not None and event.tool_name == "run_code":
            raw_dispatches = merged_meta.get("dispatch_count")
            if isinstance(raw_dispatches, int):
                step.dispatch_count = raw_dispatches
            sm.record_effects(meta)
        if (
            step is not None
            and transcript_view is not None
            and transcript_view.active_activity_group is not None
        ):
            transcript_view.active_activity_group.upsert_step(step)
    app._reset_spinner_after_tools()
    if app._active_spinner is not None and not _running_steps(app):
        raw_exit = merged_meta.get("exit_code", merged_meta.get("returncode"))
        finish_data = _finish_wait_data(
            event.tool_name,
            ok=status == "success",
            exit_code=int(raw_exit) if isinstance(raw_exit, int) else None,
            denied=result is not None and result.status == "denied",
        )
        if finish_data is not None:
            app._active_spinner.update_data(_with_right_summary(app, finish_data))
    if sync:
        ui_sync.sync_chrome(app)

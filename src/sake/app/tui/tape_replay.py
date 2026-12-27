"""Unified tape replay into live TUI transcript widgets."""

from __future__ import annotations

import json
from collections.abc import Iterable
from datetime import datetime
from typing import Any, Literal, cast

from sake.agent.runtime.surface import AUTO_INJECTED_SOURCES, injected_user_sources
from sake.agent.runtime.tape import TapeEntry, TapeEntryKind
from sake.agent.runtime.tool_events import ToolEvent
from sake.agent.tools import ToolResult
from sake.app.tape_replay import recorded_response_errors
from sake.app.tui import streaming, tool_events, turns, ui_sync
from sake.app.tui.attachments import format_user_transcript, parse_entry_images
from sake.app.tui.shell_mode import replay_shell_entry
from sake.app.tui.turn_state import TurnState
from sake.app.tui.turn_view import ActivityGroupView
from sake.provider.types import StreamEvent


def _parse_tool_args(raw: object) -> dict[str, Any]:
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _reasoning_segments(message: dict[str, Any]) -> list[str]:
    blocks = message.get("reasoning_blocks")
    if isinstance(blocks, list) and blocks:
        parts: list[str] = []
        for block in blocks:
            if not isinstance(block, dict):
                continue
            thinking = block.get("thinking")
            if isinstance(thinking, str) and thinking:
                parts.append(thinking)
            elif block.get("redacted_data"):
                parts.append("[redacted reasoning]")
        if parts:
            return parts
    rc = message.get("reasoning_content")
    if isinstance(rc, str) and rc:
        return [rc]
    return []


def _wall_time(entry: TapeEntry) -> str:
    created = getattr(entry, "created_at", None)
    if isinstance(created, datetime):
        return created.astimezone().strftime("%H:%M")
    return ""


_ToolStatus = Literal[
    "ok", "denied", "invalid_arguments", "unknown_tool", "timeout", "error"
]
_VALID_TOOL_STATUSES: frozenset[str] = frozenset(
    {"ok", "denied", "invalid_arguments", "unknown_tool", "timeout", "error"}
)


def _tool_status(raw: object) -> _ToolStatus:
    value = str(raw or "ok")
    if value in _VALID_TOOL_STATUSES:
        return cast(_ToolStatus, value)
    return "error"


def _traced_effects(entries: Iterable[TapeEntry]) -> dict[str, list[dict[str, Any]]]:
    """Group nested receipts by ``run_code`` call, for results that lost theirs."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for entry in entries:
        if entry.payload.get("type") != "trace.ptc_dispatch":
            continue
        data = entry.payload.get("data")
        if isinstance(data, dict) and data.get("side_effect", "read") != "read":
            grouped.setdefault(str(data.get("parent_call_id")), []).append(data)
    return grouped


async def replay_tape(app: Any) -> None:
    """Replay the active tape branch through the live stream/tool renderers."""
    tape = getattr(getattr(getattr(app, "runtime", None), "record", None), "tape", None)
    if tape is None:
        return
    lineage = tape.lineage()
    entries = tape.entries
    injected_sources = injected_user_sources(entries, {e.id for e in lineage})
    traced_effects = _traced_effects(entries)
    response_errors = recorded_response_errors(entries)
    sm = app._transcript.state_machine
    pending_tool_args: dict[str, dict[str, Any]] = {}
    pending_calls: set[str] = set()
    turn_has_assistant = False
    in_injected_segment = False
    last_assistant_text = ""

    def finalize_turn() -> None:
        if (
            sm.current_turn is not None
            and turn_has_assistant
            and sm.state is not TurnState.FAILED
        ):
            sm.complete_turn(answer_text=last_assistant_text)
            header = getattr(app._transcript, "active_turn_header", None)
            if header is not None:
                header.update_turn(sm.current_turn)

    for entry in lineage:
        kind = entry.kind_value
        if kind == TapeEntryKind.USER and await replay_shell_entry(app, entry.payload):
            continue
        if kind == TapeEntryKind.USER:
            raw_text = entry.payload.get("content")
            text = raw_text if isinstance(raw_text, str) else ""
            images = parse_entry_images(entry.payload)
            if entry.id in injected_sources:
                await streaming.prepare_injected_user_turn(app)
                rendered = format_user_transcript(text, images)
                badge = (
                    "auto"
                    if injected_sources[entry.id] in AUTO_INJECTED_SOURCES
                    else None
                )
                await streaming.append_user_message(app, rendered, badge=badge)
                turn_has_assistant = False
                in_injected_segment = True
                last_assistant_text = ""
            else:
                finalize_turn()
                await turns.mount_user_turn(
                    app, text, images, wall_time=_wall_time(entry)
                )
                turn_has_assistant = False
                in_injected_segment = False
                last_assistant_text = ""
                pending_calls.clear()
        elif kind == TapeEntryKind.ASSISTANT:
            raw_message = entry.payload.get("message")
            if not isinstance(raw_message, dict):
                continue
            reasoning = _reasoning_segments(raw_message)
            raw_content = raw_message.get("content")
            content_text = raw_content if isinstance(raw_content, str) else ""
            raw_calls = raw_message.get("tool_calls")
            calls_list = raw_calls if isinstance(raw_calls, list) else []
            error = response_errors.get(entry.id)
            if not reasoning and not content_text and not calls_list and not error:
                continue
            if not turn_has_assistant and not in_injected_segment:
                await streaming.ensure_turn_header(app)
            turn_has_assistant = True
            in_injected_segment = False
            for thought in reasoning:
                await streaming.on_stream_event(
                    app, StreamEvent(type="thinking_start"), sync=False
                )
                await streaming.on_stream_event(
                    app, StreamEvent(type="thinking_delta", delta=thought), sync=False
                )
                await streaming.finish_thinking_block(app)
            if content_text and (not error or content_text.strip()):
                await streaming.finish_thinking_block(app)
                app._transcript.active_activity_group = None
                await streaming.show_assistant_text(app, content_text)
                last_assistant_text = content_text
            if error:
                await streaming.show_assistant_text(app, f"**error:** {error}")
                turn = sm.fail_turn(error, stderr=error)
                header = app._transcript.active_turn_header
                if header is not None and turn is not None:
                    header.update_turn(turn)
                continue
            if calls_list:
                await streaming.finish_thinking_block(app)
                for tc in calls_list:
                    if not isinstance(tc, dict):
                        continue
                    cid = str(tc.get("id") or "")
                    fn = tc.get("function")
                    name = (
                        str(fn.get("name") or "tool")
                        if isinstance(fn, dict)
                        else "tool"
                    )
                    args = _parse_tool_args(
                        fn.get("arguments") if isinstance(fn, dict) else None
                    )
                    if not cid:
                        continue
                    pending_tool_args[cid] = args
                    pending_calls.add(cid)
                    await tool_events.on_tool_event(
                        app,
                        ToolEvent(
                            phase="start",
                            tool_call_id=cid,
                            tool_name=name,
                            arguments=args,
                        ),
                        sync=False,
                    )
        elif kind == TapeEntryKind.TOOL_RESULT:
            cid = str(entry.payload.get("tool_call_id") or "")
            name = str(entry.payload.get("tool_name") or "tool")
            raw_content = entry.payload.get("content")
            content_text = raw_content if isinstance(raw_content, str) else ""
            status = _tool_status(entry.payload.get("status"))
            raw_meta = entry.payload.get("metadata")
            meta_dict = raw_meta if isinstance(raw_meta, dict) else {}
            if "codemode_effects" not in meta_dict and cid in traced_effects:
                meta_dict = {**meta_dict, "codemode_effects": traced_effects[cid]}
            args = pending_tool_args.pop(cid, {})
            pending_calls.discard(cid)
            if cid and cid not in app._tool_views:
                await tool_events.on_tool_event(
                    app,
                    ToolEvent(
                        phase="start",
                        tool_call_id=cid,
                        tool_name=name,
                        arguments=args,
                    ),
                    sync=False,
                )
            result = ToolResult(
                tool_call_id=cid,
                tool_name=name,
                content=content_text,
                status=status,
                metadata=meta_dict,
                fatal=bool(entry.payload.get("fatal", False)),
                terminate=bool(entry.payload.get("terminate", False)),
            )
            await tool_events.on_tool_event(
                app,
                ToolEvent(
                    phase="finish",
                    tool_call_id=cid,
                    tool_name=name,
                    arguments=args,
                    result=result,
                ),
                sync=False,
            )
        elif kind == TapeEntryKind.COMPACTION:
            summary = entry.payload.get("content")
            if isinstance(summary, str) and summary.strip():
                await streaming.append_message(
                    app, "system", f"[Compacted summary]\n{summary}"
                )

    if pending_calls:
        sm.interrupt_turn()
        for group in list(app.query(ActivityGroupView)):
            group._refresh()
    else:
        finalize_turn()
    await streaming.stop_stream(app)
    app._active_assistant = None
    app._streamed_any = False
    app._turn_had_assistant = False
    app._tool_views.clear()
    ui_sync.sync_chrome(app)


__all__ = ["replay_tape"]

"""DefaultRenderer — used for all non-bash tools."""

from __future__ import annotations

import json

from rich.text import Text

from sake.app.tui.tool_views.formatters import (
    format_duration,
    header_prefix,
    pending_elapsed_s,
    tail_non_empty_lines,
)
from sake.app.tui.tool_views.view import ToolCallViewData, truncate_preview

_MAX_VALUE_LEN = 60
_MAX_ARGS = 5
_MAX_ERROR_PREVIEW_LEN = 120
_PATH_TOOLS = frozenset({"read", "write", "edit"})


def _truncate_value(value: object) -> str:
    s = str(value)
    clipped = s.split("\n", 1)[0][:_MAX_VALUE_LEN]
    return clipped + "…" if clipped != s else clipped


def _format_args(tool_name: str, arguments: dict) -> str:
    if not arguments:
        return ""
    if tool_name in _PATH_TOOLS and "path" in arguments:
        target = _truncate_value(arguments["path"])
        start = arguments.get("start_line")
        end = arguments.get("end_line")
        if start is not None:
            return f"{target}:{start}-{end}" if end is not None else f"{target}:{start}"
        offset = arguments.get("offset")
        if offset is not None:
            return f"{target}:{offset}"
        return target
    items = list(arguments.items())[:_MAX_ARGS]
    return " ".join(f"{k}={_truncate_value(v)}" for k, v in items)


def _extract_error_message(content: str) -> str:
    try:
        parsed = json.loads(content)
    except (json.JSONDecodeError, TypeError):
        return content
    if isinstance(parsed, dict):
        msg = parsed.get("message") or parsed.get("error")
        if isinstance(msg, str) and msg.strip():
            return msg
    return content


def _format_meta(data: ToolCallViewData) -> str:
    if data.status == "pending":
        elapsed = pending_elapsed_s(data)
        return f"  · {elapsed}s" if elapsed is not None else ""

    if data.phase != "finish":
        return ""

    parts: list[str] = []
    if data.status == "success" and data.content:
        line_count = len(data.content.splitlines())
        if line_count > 1:
            parts.append(f"{line_count} lines")
    if data.duration_s is not None:
        parts.append(format_duration(data.duration_s))
    return f"  · {' · '.join(parts)}" if parts else ""


class DefaultRenderer:
    """Renders non-bash tools with fold chevrons, natural args, and summaries."""

    def render(self, data: ToolCallViewData) -> Text:
        text = header_prefix(data)
        text.append(data.tool_name, style="bold")
        args_str = _format_args(data.tool_name, data.arguments)
        if args_str:
            text.append(f"  {args_str}")
        meta = _format_meta(data)
        if meta:
            text.append(meta, style="dim")

        if not data.expanded:
            if data.status == "error" and data.content:
                err = _extract_error_message(data.content)
                preview_lines = tail_non_empty_lines(err, 1)
                if preview_lines:
                    line = preview_lines[0]
                    if len(line) > _MAX_ERROR_PREVIEW_LEN:
                        line = line[:_MAX_ERROR_PREVIEW_LEN] + "…"
                    text.append(f"\n  {line}", style="red")
            return text

        if data.phase == "finish" and data.content:
            text.append("\n")
            if data.status == "success":
                text.append(truncate_preview(data.content))
            else:
                msg = _extract_error_message(data.content)
                text.append(f"✗ {msg}", style="red")

        return text


__all__ = ["DefaultRenderer"]

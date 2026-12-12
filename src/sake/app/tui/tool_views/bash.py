"""BashRenderer — dedicated renderer for bash tool calls."""

from __future__ import annotations

from rich.text import Text

from sake.app.tui.tool_views.formatters import (
    format_duration,
    header_prefix,
    pending_elapsed_s,
    tail_non_empty_lines,
)
from sake.app.tui.tool_views.view import (
    PREVIEW_LINES,
    ToolCallViewData,
    truncate_preview,
)

_MAX_CMD_LEN = 60
_LIVE_TAIL_LINES = 3
_ERROR_TAIL_LINES = 4


def _format_command(data: ToolCallViewData) -> str:
    raw = str(data.arguments.get("cmd", data.arguments.get("command", "")))
    clipped = raw.split("\n", 1)[0][:_MAX_CMD_LEN]
    return clipped + "…" if clipped != raw else clipped


def _format_meta(data: ToolCallViewData) -> str:
    if data.status == "pending":
        elapsed = pending_elapsed_s(data)
        if elapsed is not None:
            return f"  · {elapsed}s  (Esc×2 interrupt)"  # noqa: RUF001
        return "  (Esc×2 interrupt)"  # noqa: RUF001

    parts: list[str] = []
    exit_code = data.metadata.get("exit_code")
    if exit_code is not None:
        parts.append(f"exit {exit_code}")
    if data.status == "success" and data.content.strip():
        line_count = len(data.content.splitlines())
        parts.append(f"{line_count} {'line' if line_count == 1 else 'lines'}")
    if data.duration_s is not None:
        parts.append(format_duration(data.duration_s))
    return f"  · {' · '.join(parts)}" if parts else ""


class BashRenderer:
    """Renders bash tool calls with fold chevrons, live tail, and error preview."""

    def render(self, data: ToolCallViewData) -> Text:
        cmd = _format_command(data)
        text = header_prefix(data)
        text.append("bash", style="bold")
        text.append(f"  $ {cmd}")
        meta = _format_meta(data)
        if meta:
            text.append(meta, style="dim")

        if not data.expanded:
            if data.status == "pending" and data.content:
                for line in tail_non_empty_lines(data.content, _LIVE_TAIL_LINES):
                    text.append(f"\n  {line}", style="dim")
            elif data.status == "error" and data.content:
                for line in tail_non_empty_lines(data.content, _ERROR_TAIL_LINES):
                    text.append(f"\n  {line}", style="dim red")
            return text

        if data.content:
            text.append("\n")
            text.append(truncate_preview(data.content, PREVIEW_LINES))

        if data.phase == "finish" and data.status == "error":
            exit_code = data.metadata.get("exit_code")
            if exit_code is not None:
                text.append(f"\n(exit {exit_code})", style="red")

        return text


__all__ = ["BashRenderer"]

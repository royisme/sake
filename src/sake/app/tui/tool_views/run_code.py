"""RunCodeRenderer — dedicated renderer for ``run_code`` tool calls."""

from __future__ import annotations

import re

from rich.text import Text

from sake.app.tui.tool_views.formatters import (
    format_duration,
    header_prefix,
    pending_elapsed_s,
)
from sake.app.tui.tool_views.view import (
    PREVIEW_LINES,
    ToolCallViewData,
    truncate_preview,
)

_NESTED_MARKER = re.compile(r"(?=→ )")
_MAX_CODE_LINES = 12
_MAX_EFFECT_LINES = 8


def nested_call_lines(content: str) -> list[str]:
    """Split accumulated update text into one line per nested call."""
    if not content:
        return []
    parts = [part.strip() for part in _NESTED_MARKER.split(content) if part.strip()]
    lines: list[str] = []
    for part in parts:
        lines.extend(line.strip() for line in part.splitlines() if line.strip())
    return lines


def effect_lines(metadata: dict) -> list[str]:
    """Render receipts for calls that did, or may have, changed something."""
    effects = metadata.get("codemode_effects")
    lines = [
        f"{effect.get('tool')} {effect.get('target') or ''}".rstrip()
        + f" · {effect['state']}"
        for effect in (effects if isinstance(effects, list) else [])
        if isinstance(effect, dict) and effect.get("state") in ("completed", "unknown")
    ]
    if len(lines) > _MAX_EFFECT_LINES:
        hidden = len(lines) - _MAX_EFFECT_LINES
        lines = [*lines[:_MAX_EFFECT_LINES], f"…{hidden} more calls"]
    return lines


def _call_count(data: ToolCallViewData) -> int:
    count = data.metadata.get("dispatch_count")
    if isinstance(count, int):
        return count
    return len(nested_call_lines(data.content))


def _format_meta(data: ToolCallViewData) -> str:
    if data.status == "pending":
        elapsed = pending_elapsed_s(data)
        calls = _call_count(data)
        parts = [f"{calls} calls"] if calls else []
        if elapsed is not None:
            parts.append(f"{elapsed}s")
        parts.append("running")
        return f"  · {' · '.join(parts)}"
    parts: list[str] = []
    calls = _call_count(data)
    if calls:
        parts.append(f"{calls} calls")
    if data.duration_s is not None:
        parts.append(format_duration(data.duration_s))
    return f"  · {' · '.join(parts)}" if parts else ""


def _code_preview(data: ToolCallViewData) -> str:
    code = str(data.arguments.get("code", ""))
    lines = code.splitlines()
    if len(lines) > _MAX_CODE_LINES:
        hidden = len(lines) - _MAX_CODE_LINES
        lines = [f"…{hidden} more lines", *lines[-_MAX_CODE_LINES:]]
    return "\n".join(lines)


class RunCodeRenderer:
    """Renders ``run_code`` calls: header summary, nested calls, script."""

    def render(self, data: ToolCallViewData) -> Text:
        text = header_prefix(data)
        text.append("run_code", style="bold")
        meta = _format_meta(data)
        if meta:
            text.append(meta, style="dim")

        nested = nested_call_lines(data.content) if data.phase != "finish" else []
        if not data.expanded:
            if data.status == "pending" and nested:
                for line in nested[-3:]:
                    text.append(f"\n  {line}", style="dim")
            elif data.status == "error" and data.content:
                for line in data.content.splitlines()[-4:]:
                    if line.strip():
                        text.append(f"\n  {line}", style="dim red")
                for line in effect_lines(data.metadata):
                    text.append(f"\n  {line}", style="dim")
            return text

        code = _code_preview(data)
        if code:
            text.append("\n")
            text.append(code, style="dim")
        for line in nested:
            text.append(f"\n  {line}", style="dim")
        for line in effect_lines(data.metadata):
            text.append(f"\n  {line}", style="dim")
        if data.phase == "finish" and data.content:
            text.append("\n")
            text.append(truncate_preview(data.content, PREVIEW_LINES))
        return text


__all__ = ["RunCodeRenderer", "effect_lines", "nested_call_lines"]

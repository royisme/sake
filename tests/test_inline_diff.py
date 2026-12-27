"""Tests for inline renderer diff output and wide/narrow formatting."""

from __future__ import annotations

import io
import re

from rich.console import Console

from sake.agent.runtime.tool_events import ToolEvent
from sake.agent.tools.types import ToolResult
from sake.app.inline.diff_format import INLINE_PREVIEW_LINES, render_diff_lines
from sake.app.inline.renderer import InlineRenderer
from sake.capability.tools.diff import build_file_diff

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def _strip_ansi(raw: str) -> str:
    return _ANSI_RE.sub("", raw)


def _renderer(width: int, *, color: bool = False) -> tuple[InlineRenderer, io.StringIO]:
    buf = io.StringIO()
    console = Console(
        file=buf,
        force_terminal=True,
        width=width,
        height=40,
        color_system="standard" if color else None,
    )
    return InlineRenderer(console), buf


def _emit_edit(renderer: InlineRenderer, path: str, diff: dict[str, object]) -> None:
    renderer.on_tool_event(
        ToolEvent(
            phase="start",
            tool_call_id="c1",
            tool_name="edit",
            arguments={"path": path},
        )
    )
    renderer.on_tool_event(
        ToolEvent(
            phase="finish",
            tool_call_id="c1",
            tool_name="edit",
            arguments={"path": path},
            result=ToolResult(
                tool_call_id="c1",
                tool_name="edit",
                status="ok",
                content=f"edited {path}",
                metadata={"path": path, "diff": diff},
            ),
        )
    )


def test_inline_diff_wide_shows_ansi_colors_and_line_numbers() -> None:
    diff = build_file_diff(
        "src/app.py",
        before="one\ntwo\nthree\n",
        after="one\nTWO\nthree\n",
    )
    renderer, buf = _renderer(100, color=True)
    _emit_edit(renderer, "src/app.py", diff)

    raw = buf.getvalue()
    plain = _strip_ansi(raw)
    assert "✓ edit src/app.py · +1 -1" in plain
    assert " 1  1   one" in plain
    assert " 2    - two" in plain
    assert "    2 + TWO" in plain
    # ANSI red for removed and green for added lines.
    assert "\x1b[31m" in raw
    assert "\x1b[32m" in raw


def test_expanded_write_shows_the_redacted_diff_not_the_raw_payload() -> None:
    key = "-----BEGIN PRIVATE KEY-----\nMIIEsecretBody\n-----END PRIVATE KEY-----\n"
    renderer, buf = _renderer(100, color=False)
    renderer.on_tool_event(
        ToolEvent(
            phase="finish",
            tool_call_id="c1",
            tool_name="write",
            arguments={"path": "k.pem", "content": key},
            result=ToolResult(
                tool_call_id="c1",
                tool_name="write",
                status="ok",
                content="wrote k.pem",
                metadata={"diff": build_file_diff("k.pem", before=None, after=key)},
            ),
        )
    )
    assert renderer.print_tool_detail() is True
    assert "k.pem" in buf.getvalue()
    assert "MIIEsecretBody" not in buf.getvalue()


def test_inline_diff_narrow_omits_line_numbers() -> None:
    diff = build_file_diff(
        "src/app.py",
        before="alpha\nbeta\n",
        after="alpha\ngamma\n",
    )
    renderer, buf = _renderer(45, color=False)
    _emit_edit(renderer, "src/app.py", diff)

    text = buf.getvalue()
    assert " - beta" in text
    assert " + gamma" in text
    assert " 2     -" not in text
    assert "    2  +" not in text


def test_inline_diff_preview_caps_at_12_lines_and_expand_shows_more() -> None:
    after = "\n".join(f"line_{i} = {i}" for i in range(1, 25)) + "\n"
    diff = build_file_diff("many.py", before=None, after=after)

    renderer, buf = _renderer(100, color=False)
    _emit_edit(renderer, "many.py", diff)

    preview = buf.getvalue()
    assert f"… +{24 - INLINE_PREVIEW_LINES} more lines (/expand for more)" in preview
    assert "line_12 = 12" in preview
    assert "line_13 = 13" not in preview

    buf.truncate(0)
    buf.seek(0)
    assert renderer.print_tool_detail() is True
    expanded = buf.getvalue()
    assert "line_24 = 24" in expanded


def test_render_diff_lines_multi_hunk_and_backend_truncation() -> None:
    lines_before = [f"L{i}" for i in range(1, 21)]
    lines_after = list(lines_before)
    lines_after[1] = "L2_new"
    lines_after[18] = "L19_new"
    diff = build_file_diff(
        "multi.py",
        before="\n".join(lines_before) + "\n",
        after="\n".join(lines_after) + "\n",
    )
    rendered = "\n".join(
        t.plain for t in render_diff_lines(diff, width=100, max_lines=50)
    )
    assert "@@ -1," in rendered
    assert "@@ -16," in rendered

    # Backend-truncated diff shows truncated notice on expand.
    huge_after = "\n".join(f"x{i}" for i in range(215)) + "\n"
    huge_diff = build_file_diff("huge.py", before=None, after=huge_after)
    expanded = "\n".join(
        t.plain for t in render_diff_lines(huge_diff, width=100, max_lines=120)
    )
    assert "… +95 more lines (truncated)" in expanded

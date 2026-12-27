"""Tests for the tool_views package — 4 layers as per the spec.

Layer 1: Renderer pure units (DefaultRenderer + BashRenderer).
Layer 2: Registry dispatch.
Layer 3: truncate_preview helper.
Layer 4: Assembly _on_tool_event timing (Textual app test).
"""

from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from sake.agent.runtime.tool_events import ToolEvent
from sake.app.build import build_app_runtime
from sake.app.tui import SakeApp
from sake.app.tui.tool_views import ToolCallView, ToolCallViewData, ToolViewRegistry
from sake.app.tui.tool_views.bash import BashRenderer
from sake.app.tui.tool_views.default import DefaultRenderer
from sake.app.tui.tool_views.formatters import (
    extract_duration_s,
    format_duration,
    tail_non_empty_lines,
)
from sake.app.tui.tool_views.registry import default_registry
from sake.app.tui.tool_views.view import truncate_preview
from sake.session import FileTapeStore

# ---------------------------------------------------------------------------
# Layer 1 — Renderer pure unit tests
# ---------------------------------------------------------------------------


class TestDefaultRenderer:
    def _data(self, **kwargs: Any) -> ToolCallViewData:
        base: dict[str, Any] = {
            "tool_name": "read",
            "arguments": {},
            "phase": "start",
            "status": "pending",
            "content": "",
            "metadata": {},
            "expanded": True,  # full render by default; folded tests opt out below
        }
        base.update(kwargs)
        return ToolCallViewData(**base)

    def test_title_with_no_args(self) -> None:
        r = DefaultRenderer()
        data = self._data(tool_name="read", arguments={})
        text = r.render(data)
        assert text.plain == "▾ ● read"

    def test_natural_path_args_for_file_tools(self) -> None:
        r = DefaultRenderer()
        read_plain = r.render(
            self._data(tool_name="read", arguments={"path": "CLAUDE.md"})
        ).plain
        assert read_plain == "▾ ● read  CLAUDE.md"
        assert "path=" not in read_plain

        read_line = r.render(
            self._data(
                tool_name="read",
                arguments={
                    "path": "docs/design/self-iterating-harness.md",
                    "start_line": 200,
                },
            )
        ).plain
        assert read_line == "▾ ● read  docs/design/self-iterating-harness.md:200"

        read_range = r.render(
            self._data(
                tool_name="read",
                arguments={"path": "a.py", "start_line": 10, "end_line": 50},
            )
        ).plain
        assert read_range == "▾ ● read  a.py:10-50"

        edit_plain = r.render(
            self._data(
                tool_name="edit", arguments={"path": "/a/b.py", "old": "x", "new": "y"}
            )
        ).plain
        assert edit_plain == "▾ ● edit  /a/b.py"

    def test_general_tool_falls_back_to_key_value_args(self) -> None:
        r = DefaultRenderer()
        data = self._data(tool_name="search", arguments={"pattern": "foo", "limit": 10})
        text = r.render(data)
        assert "search  pattern=foo limit=10" in text.plain

    def test_long_value_truncated_to_60(self) -> None:
        r = DefaultRenderer()
        long_val = "x" * 80
        data = self._data(arguments={"k": long_val})
        text = r.render(data)
        assert "k=" in text.plain
        k_part = text.plain.split("k=")[1]
        assert k_part.endswith("…")
        assert len(k_part) <= 62

    def test_multiline_value_uses_first_line_with_ellipsis(self) -> None:
        r = DefaultRenderer()
        data = self._data(arguments={"code": "line1\nline2\nline3"})
        text = r.render(data)
        assert "line1" in text.plain
        assert "line2" not in text.plain
        assert "…" in text.plain

    def test_long_first_line_with_newline_still_capped_at_60(self) -> None:
        r = DefaultRenderer()
        data = self._data(arguments={"code": "x" * 500 + "\nmore"})
        text = r.render(data)
        k_part = text.plain.split("code=")[1]
        assert k_part.endswith("…")
        assert len(k_part) <= 62
        assert "more" not in text.plain

    def test_at_most_5_args(self) -> None:
        r = DefaultRenderer()
        args = {f"k{i}": f"v{i}" for i in range(8)}
        data = self._data(arguments=args)
        text = r.render(data)
        for i in range(5):
            assert f"k{i}" in text.plain
        for i in range(5, 8):
            assert f"k{i}" not in text.plain

    def test_no_result_block_on_start(self) -> None:
        r = DefaultRenderer()
        data = self._data(phase="start", status="pending", content="some content")
        text = r.render(data)
        assert "some content" not in text.plain

    def test_success_content_preview_and_summary_on_finish(self) -> None:
        r = DefaultRenderer()
        data = self._data(
            tool_name="read",
            arguments={"path": "README.md"},
            phase="finish",
            status="success",
            content="line1\nline2\nline3",
            duration_s=0.042,
        )
        text = r.render(data)
        assert "▾ ✓ read  README.md  · 3 lines · 42ms" in text.plain
        assert "line1\nline2\nline3" in text.plain

    def test_error_json_message_extraction(self) -> None:
        r = DefaultRenderer()
        import json

        payload = json.dumps({"message": "file not found", "code": 404})
        data = self._data(phase="finish", status="error", content=payload)
        text = r.render(data)
        assert "file not found" in text.plain
        assert "✗" in text.plain

    def test_error_json_fallback_to_raw(self) -> None:
        r = DefaultRenderer()
        data = self._data(phase="finish", status="error", content="raw error text")
        text = r.render(data)
        assert "raw error text" in text.plain
        assert "✗" in text.plain

    def test_tail_preview_truncation_in_success(self) -> None:
        r = DefaultRenderer()
        lines = [f"line {i}" for i in range(30)]
        content = "\n".join(lines)
        data = self._data(phase="finish", status="success", content=content)
        text = r.render(data)
        assert "…10 more lines" in text.plain
        assert "line 29" in text.plain
        assert "line 0" not in text.plain

    def test_folded_success_uses_chevron_green_check_and_summary(self) -> None:
        r = DefaultRenderer()
        content = "\n".join(f"line {i}" for i in range(111))
        data = self._data(
            tool_name="read",
            arguments={"path": "src/foo.py"},
            phase="finish",
            status="success",
            content=content,
            duration_s=1.2,
            expanded=False,
        )
        text = r.render(data)
        assert text.plain == "▸ ✓ read  src/foo.py  · 111 lines · 1.2s"
        assert "line 0" not in text.plain
        assert any(span.style == "green" for span in text.spans)

    def test_folded_error_auto_previews_one_line_reason(self) -> None:
        r = DefaultRenderer()
        data = self._data(
            tool_name="read",
            arguments={"path": "missing"},
            phase="finish",
            status="error",
            content='{"message": "not found"}',
            duration_s=0.015,
            expanded=False,
        )
        text = r.render(data)
        lines = text.plain.splitlines()
        assert lines[0] == "▸ ✗ read  missing  · 15ms"
        assert lines[1] == "  not found"
        assert any(span.style == "red" for span in text.spans)

    def test_folded_pending_shows_yellow_dot_not_hourglass(self) -> None:
        r = DefaultRenderer()
        data = self._data(
            tool_name="read", arguments={}, duration_s=3.0, expanded=False
        )
        text = r.render(data)
        assert text.plain == "▸ ● read  · 3s"
        assert "⏳" not in text.plain
        assert any(span.style == "yellow" for span in text.spans)


class TestBashRenderer:
    def _data(self, **kwargs: Any) -> ToolCallViewData:
        base: dict[str, Any] = {
            "tool_name": "bash",
            "arguments": {"cmd": "echo hi"},
            "phase": "start",
            "status": "pending",
            "content": "",
            "metadata": {},
            "expanded": True,
        }
        base.update(kwargs)
        return ToolCallViewData(**base)

    def test_title_bash_dollar_cmd(self) -> None:
        r = BashRenderer()
        data = self._data()
        text = r.render(data)
        assert text.plain.startswith("▾ ● bash  $ echo hi")

    def test_long_cmd_truncated(self) -> None:
        r = BashRenderer()
        long_cmd = "ls " + "/very/long/path/" * 10
        data = self._data(arguments={"cmd": long_cmd})
        text = r.render(data)
        first_line = text.plain.split("\n")[0]
        assert "…" in first_line
        assert long_cmd not in first_line

    def test_no_exit_line_on_success(self) -> None:
        r = BashRenderer()
        data = self._data(
            phase="finish",
            status="success",
            content="output",
            metadata={"exit_code": 0},
        )
        text = r.render(data)
        assert "(exit" not in text.plain
        assert "exit 0" in text.plain

    def test_exit_code_on_error(self) -> None:
        r = BashRenderer()
        data = self._data(
            phase="finish",
            status="error",
            content="error output",
            metadata={"exit_code": 1},
        )
        text = r.render(data)
        assert "(exit 1)" in text.plain

    def test_content_tail_preview_on_finish(self) -> None:
        r = BashRenderer()
        data = self._data(
            phase="finish",
            status="success",
            content="out",
        )
        text = r.render(data)
        assert "out" in text.plain

    def test_command_key_fallback(self) -> None:
        r = BashRenderer()
        data = self._data(arguments={"command": "npm test"})
        text = r.render(data)
        assert "bash  $ npm test" in text.plain

    def test_folded_success_compact_single_line(self) -> None:
        r = BashRenderer()
        data = self._data(
            phase="finish",
            status="success",
            content="line1\nline2",
            metadata={"exit_code": 0},
            duration_s=2.1,
            expanded=False,
        )
        text = r.render(data)
        assert text.plain == "▸ ✓ bash  $ echo hi  · exit 0 · 2 lines · 2.1s"
        assert "line1" not in text.plain

    def test_folded_error_auto_discloses_last_four_lines(self) -> None:
        r = BashRenderer()
        output = "\n".join(["l1", "l2", "", "l3", "l4", "l5", "l6"])
        data = self._data(
            arguments={"command": "pytest"},
            phase="finish",
            status="error",
            content=output,
            metadata={"exit_code": 1},
            duration_s=1.4,
            expanded=False,
        )
        text = r.render(data)
        lines = text.plain.splitlines()
        assert lines[0] == "▸ ✗ bash  $ pytest  · exit 1 · 1.4s"
        assert lines[1:] == ["  l3", "  l4", "  l5", "  l6"]
        assert "l1" not in text.plain

    def test_folded_pending_shows_elapsed_hint_and_live_three_line_tail(self) -> None:
        r = BashRenderer()
        stream = "step 1\n\nstep 2\nstep 3\nstep 4\n   \nstep 5\n"
        data = self._data(
            phase="update",
            status="pending",
            content=stream,
            duration_s=4.0,
            expanded=False,
        )
        text = r.render(data)
        lines = text.plain.splitlines()
        expected_hdr = "▸ ● bash  $ echo hi  · 4s  (Esc×2 interrupt)"  # noqa: RUF001
        assert lines[0] == expected_hdr
        assert lines[1:] == ["  step 3", "  step 4", "  step 5"]
        assert "⏳" not in text.plain
        assert "step 1" not in text.plain


class TestToolFormatters:
    def test_format_duration_scales_ms_seconds_and_minutes(self) -> None:
        assert format_duration(0.042) == "42ms"
        assert format_duration(1.24) == "1.2s"
        assert format_duration(75.0) == "1m15s"

    def test_tail_non_empty_lines_skips_blank_rows(self) -> None:
        assert tail_non_empty_lines("a\n\n  \nb\nc\nd\n", 3) == ["b", "c", "d"]
        assert tail_non_empty_lines("", 3) == []

    def test_extract_duration_prefers_metadata_ms(self) -> None:
        got = extract_duration_s({"duration_ms": 250}, started_at=0.0)
        assert got == pytest.approx(0.25)
        assert extract_duration_s({"duration_ms": True}, started_at=None) is None


# ---------------------------------------------------------------------------
# Layer 2 — Registry dispatch (pure)
# ---------------------------------------------------------------------------


class TestToolViewRegistry:
    def test_unknown_tool_falls_back_to_default(self) -> None:
        reg = default_registry
        renderer = reg.get("unknown_tool_xyz")
        assert isinstance(renderer, DefaultRenderer)

    def test_bash_maps_to_bash_renderer(self) -> None:
        reg = default_registry
        renderer = reg.get("bash")
        assert isinstance(renderer, BashRenderer)

    def test_read_falls_back_to_default(self) -> None:
        reg = default_registry
        renderer = reg.get("read")
        assert isinstance(renderer, DefaultRenderer)

    def test_custom_registry_dispatch(self) -> None:
        reg = ToolViewRegistry()
        reg.set_default(DefaultRenderer())
        reg.register("bash", BashRenderer())
        assert isinstance(reg.get("bash"), BashRenderer)
        assert isinstance(reg.get("anything_else"), DefaultRenderer)

    def test_registry_no_default_raises(self) -> None:
        reg = ToolViewRegistry()
        with pytest.raises(KeyError):
            reg.get("missing")


# ---------------------------------------------------------------------------
# Layer 3 — truncate_preview helper (pure)
# ---------------------------------------------------------------------------


class TestTruncatePreview:
    def test_short_text_passthrough(self) -> None:
        text = "line 1\nline 2\nline 3"
        result = truncate_preview(text, max_lines=20)
        assert result == text

    def test_exact_max_lines_passthrough(self) -> None:
        lines = "\n".join(f"l{i}" for i in range(20))
        result = truncate_preview(lines, max_lines=20)
        assert result == lines

    def test_tail_with_count(self) -> None:
        lines = [f"line {i}" for i in range(25)]
        text = "\n".join(lines)
        result = truncate_preview(text, max_lines=20)
        assert result.startswith("…5 more lines\n")
        # Tail lines present
        assert "line 24" in result
        assert "line 5" in result
        # Head lines absent
        assert "line 0" not in result
        assert "line 4" not in result

    def test_custom_max_lines(self) -> None:
        lines = [f"x{i}" for i in range(10)]
        text = "\n".join(lines)
        result = truncate_preview(text, max_lines=5)
        assert "…5 more lines\n" in result
        assert "x9" in result
        assert "x0" not in result


# ---------------------------------------------------------------------------
# Layer 4 — ToolCallView driven directly (mounted into #transcript)
# ---------------------------------------------------------------------------


def _build_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SakeApp:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    return SakeApp(runtime=runtime)


async def _mount_view(pilot: Any, data: ToolCallViewData) -> ToolCallView:
    view = ToolCallView(data.tool_name)
    await pilot.app.query_one("#transcript").mount(view)
    view.update(data)
    await pilot.pause()
    return view


def _finish_data(view: ToolCallView, **kwargs: Any) -> ToolCallViewData:
    base: dict[str, Any] = {
        "tool_name": view.data.tool_name,
        "arguments": view.data.arguments,
        "phase": "finish",
        "started_at": view.data.started_at,
    }
    base.update(kwargs)
    return ToolCallViewData(**base)


@pytest.mark.asyncio
async def test_start_creates_pending_view_in_map(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """start phase: view created, added to _tool_views, has status-pending."""
    app = _build_app(tmp_path, monkeypatch)

    async with app.run_test(size=(80, 24)) as pilot:
        event = ToolEvent(
            phase="start",
            tool_call_id="call-a",
            tool_name="read",
            arguments={"path": "/tmp/test.py"},
        )
        await pilot.app._on_tool_event(event)
        await pilot.pause()

        assert "call-a" in pilot.app._tool_views
        view = pilot.app._tool_views["call-a"]
        assert isinstance(view, ToolCallView)
        assert view.has_class("status-pending")
        assert view.data.status == "pending"
        assert view.data.tool_name == "read"


@pytest.mark.asyncio
async def test_finish_ok_switches_to_success_and_pops_map(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """update(finish/ok) → status-success; widget stays mounted."""
    app = _build_app(tmp_path, monkeypatch)

    async with app.run_test(size=(80, 24)) as pilot:
        view = await _mount_view(
            pilot,
            ToolCallViewData(
                tool_name="bash",
                arguments={"cmd": "ls"},
                phase="start",
                status="pending",
                started_at=time.monotonic(),
            ),
        )
        assert view.has_class("status-pending")

        view.update(
            _finish_data(
                view,
                status="success",
                content="file1.py\nfile2.py",
                metadata={"exit_code": 0, "duration_ms": 42},
            )
        )
        await pilot.pause()

        assert view.has_class("status-success")
        assert view.data.status == "success"
        assert view.data.phase == "finish"
        assert view.data.content == "file1.py\nfile2.py"


@pytest.mark.asyncio
async def test_finish_error_switches_to_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """update(finish/error) → status-error."""
    app = _build_app(tmp_path, monkeypatch)

    async with app.run_test(size=(80, 24)) as pilot:
        view = await _mount_view(
            pilot,
            ToolCallViewData(
                tool_name="bash",
                arguments={"cmd": "bad-cmd"},
                phase="start",
                status="pending",
                started_at=time.monotonic(),
            ),
        )
        view.update(
            _finish_data(
                view,
                status="error",
                content="command not found",
                metadata={"exit_code": 127},
            )
        )
        await pilot.pause()

        assert view.has_class("status-error")
        assert view.data.status == "error"


@pytest.mark.asyncio
async def test_two_updates_accumulate_then_finish_overwrites(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cumulative update snapshots replace content; finish overwrites it."""
    app = _build_app(tmp_path, monkeypatch)

    async with app.run_test(size=(80, 24)) as pilot:
        view = await _mount_view(
            pilot,
            ToolCallViewData(
                tool_name="bash",
                arguments={"cmd": "npm test"},
                phase="start",
                status="pending",
                started_at=time.monotonic(),
            ),
        )
        view.update(replace(view.data, phase="update", content="stdout snapshot\n"))
        await pilot.pause()
        assert view.data.content == "stdout snapshot\n"

        view.update(
            replace(
                view.data,
                phase="update",
                content="stdout snapshot\nstderr snapshot\n",
            )
        )
        await pilot.pause()
        assert view.data.content == "stdout snapshot\nstderr snapshot\n"

        view.update(
            _finish_data(
                view,
                status="success",
                content="formatted final output",
                metadata={"exit_code": 0},
            )
        )
        await pilot.pause()

        assert view.data.phase == "finish"
        assert view.data.content == "formatted final output"


@pytest.mark.asyncio
async def test_click_toggles_tool_call_view_expand_and_chevron(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Direct mouse click toggles expand state and switches ▸/▾ chevron."""
    app = _build_app(tmp_path, monkeypatch)

    async with app.run_test(size=(80, 24)) as pilot:
        view = await _mount_view(
            pilot,
            ToolCallViewData(
                tool_name="read",
                arguments={"path": "CLAUDE.md"},
                phase="finish",
                status="success",
                content="line 1\nline 2",
                metadata={"duration_ms": 42},
                duration_s=0.042,
                started_at=time.monotonic(),
            ),
        )
        assert view.expanded is False
        assert str(view._Static__content).startswith("▸ ✓ read  CLAUDE.md")
        assert "42ms" in str(view._Static__content)

        await pilot.click(view)
        await pilot.pause()
        assert view.expanded is True
        assert str(view._Static__content).startswith("▾ ✓ read  CLAUDE.md")
        assert "line 1\nline 2" in str(view._Static__content)

        await pilot.click(view)
        await pilot.pause()
        assert view.expanded is False
        assert str(view._Static__content).startswith("▸ ✓ read  CLAUDE.md")


@pytest.mark.asyncio
async def test_pending_timer_runs_and_cleans_up_on_finish_and_unmount(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pending tools run a live timer, keep started_at on update, and cancel cleanly."""
    app = _build_app(tmp_path, monkeypatch)

    async with app.run_test(size=(80, 24)) as pilot:
        started_at = time.monotonic()
        view = await _mount_view(
            pilot,
            ToolCallViewData(
                tool_name="bash",
                arguments={"cmd": "pytest"},
                phase="start",
                status="pending",
                started_at=started_at,
            ),
        )
        assert view.data.started_at == started_at
        assert view._elapsed_timer is not None

        view.update(replace(view.data, phase="update", content="a\nb\nc\nd\n"))
        await pilot.pause()
        assert view.data.started_at == started_at
        rendered = str(view._Static__content)
        assert "  b\n  c\n  d" in rendered
        assert "  a\n" not in rendered

        view.update(
            _finish_data(
                view,
                status="success",
                content="done",
                metadata={"exit_code": 0},
                duration_s=0.5,
            )
        )
        await pilot.pause()
        assert view._elapsed_timer is None
        assert view.data.duration_s is not None

        # Unmounting a still-pending view cancels its timer with zero leaks.
        pending_view = await _mount_view(
            pilot,
            ToolCallViewData(
                tool_name="bash",
                arguments={"cmd": "sleep 5"},
                phase="start",
                status="pending",
                started_at=time.monotonic(),
            ),
        )
        assert pending_view._elapsed_timer is not None
        await pending_view.remove()
        await pilot.pause()
        assert pending_view._elapsed_timer is None


def test_tool_call_view_css_uses_left_rail_and_interactive_states() -> None:
    css = ToolCallView.DEFAULT_CSS
    assert "background: $success 12%" not in css
    assert "border-left: thick $success;" in css
    assert "border-left: thick $warning;" in css
    assert "border-left: thick $error;" in css
    assert "ToolCallView:hover" in css
    assert "ToolCallView:focus" in css


def test_run_code_effect_lines_show_only_possible_changes() -> None:
    from sake.app.tui.tool_views.run_code import effect_lines

    states = ["completed", "unknown", "denied"]
    effects = [{"tool": "write", "target": f"{s}.py", "state": s} for s in states]
    assert effect_lines({"codemode_effects": effects}) == [
        "write completed.py · completed",
        "write unknown.py · unknown",
    ]
    assert effect_lines({"codemode_effects": effects[:1] * 10})[-1] == "…2 more calls"
    assert effect_lines({}) == []

"""Workspace sidebar layout, focus routing, and slimmed chrome bars."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from sake.agent.harness.ask import Choice, Question
from sake.app.build import build_app_runtime
from sake.app.tui import SakeApp
from sake.app.tui.key_hints import KeyHintBar
from sake.app.tui.screens.modals.shortcuts import render_shortcuts_text
from sake.app.tui.session_bar import SessionBar, SessionBarData, build_session_bar_data
from sake.app.tui.statusbar import StatusBar, StatusBarData
from sake.app.tui.ui_sync import SHORTCUTS_HELP
from sake.app.tui.views.dock import DockView
from sake.app.tui.views.sidebar.layout import compute_sidebar_layout
from sake.app.tui.views.sidebar.rows import flatten_tasks
from sake.app.tui.views.sidebar.workspace import TaskRow, WorkspaceSidebar
from sake.app.tui.widgets import Composer
from sake.session import FileTapeStore


def _app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SakeApp:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    return SakeApp(runtime=runtime)


def _sidebar(app: Any) -> WorkspaceSidebar:
    return app.query_one("#sidebar", WorkspaceSidebar)


def _plain(widget: Any) -> str:
    return str(widget.render())


async def _add_tasks(app: Any, *summaries: str) -> None:
    for summary in summaries:
        await app.submit_text(f"/task add {summary}")


@pytest.mark.parametrize(
    ("mode", "width", "expected"),
    [
        ("hidden", 200, (False, False, 0, False)),
        ("hidden", 79, (False, False, 0, False)),
        ("overview", 200, (True, False, 40, False)),
        ("overview", 112, (True, False, 32, False)),
        ("overview", 111, (True, True, 40, False)),
        ("overview", 80, (True, True, 40, False)),
        ("overview", 79, (True, True, None, True)),
        ("expanded", 200, (True, False, 100, False)),
        ("expanded", 160, (True, False, 80, False)),
        ("expanded", 159, (True, False, 63, False)),
        ("expanded", 134, (True, False, 54, False)),
        ("expanded", 133, (True, True, 79, False)),
        ("expanded", 80, (True, True, 60, False)),
        ("expanded", 79, (True, True, None, True)),
    ],
)
def test_compute_sidebar_layout_breakpoints(
    mode: Any, width: int, expected: tuple[bool, bool, int | None, bool]
) -> None:
    layout = compute_sidebar_layout(mode, width)
    assert (layout.visible, layout.overlay, layout.width, layout.full_body) == expected


@pytest.mark.asyncio
async def test_dock_spans_full_width_and_dom_parents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(tmp_path, monkeypatch)
    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause()
        dock = app.query_one("#dock", DockView)
        body = app.query_one("#body")
        main_col = app.query_one("#main-col")
        sidebar = _sidebar(app)
        transcript = app.query_one("#transcript")
        tree = app.query_one("#task-tree")
        assert dock.parent is body.parent
        assert dock.size.width == app.size.width == 120
        assert main_col.parent is body
        assert sidebar.parent is body
        assert transcript.parent is main_col
        assert sidebar in list(tree.ancestors_with_self)
        assert sidebar.display is False

        await pilot.press("f2")
        await pilot.pause()
        assert sidebar.display is True
        assert dock.size.width == 120
        assert sidebar.sidebar_layout is not None
        assert sidebar.sidebar_layout.width == 40
        assert main_col.size.width == 80


@pytest.mark.asyncio
async def test_sidebar_overlay_keeps_dock_and_transcript_full_width(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(tmp_path, monkeypatch)
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        await pilot.press("f2")
        await pilot.pause()
        sidebar = _sidebar(app)
        assert sidebar.display is True
        assert sidebar.sidebar_layout is not None and sidebar.sidebar_layout.overlay
        assert app.query_one("#main-col").size.width == 100
        assert app.query_one("#dock", DockView).size.width == 100
        assert app.query_one("#session-bar").display is True


@pytest.mark.asyncio
async def test_tasks_never_open_sidebar_and_refresh_keeps_detail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(tmp_path, monkeypatch)
    async with app.run_test(size=(140, 30)) as pilot:
        await pilot.pause()
        composer = app.query_one("#prompt-input", Composer)
        await _add_tasks(app, "first task", "second task")
        sidebar = _sidebar(app)
        assert sidebar.display is False
        assert sidebar.mode == "hidden"
        assert app.focused is composer

        await pilot.press("f2")
        await pilot.pause()
        assert app.focused is not composer
        await pilot.press("down")
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        assert sidebar.page == "detail"
        assert sidebar.mode == "expanded"
        detail = _plain(app.query_one("#sidebar-detail-text"))
        assert "T2" in detail and "second task" in detail
        assert "T2" in _plain(app.query_one("#sidebar-title"))

        await pilot.click("#prompt-input")
        await pilot.pause()
        await _add_tasks(app, "third task")
        assert sidebar.page == "detail"
        assert sidebar.display is True
        assert app.focused is composer


@pytest.mark.asyncio
async def test_sidebar_keyboard_escape_and_f6_focus_cycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(tmp_path, monkeypatch)
    async with app.run_test(size=(140, 30)) as pilot:
        await pilot.pause()
        await _add_tasks(app, "alpha", "beta")
        composer = app.query_one("#prompt-input", Composer)
        await pilot.press("f2")
        await pilot.pause()
        focused = app.focused
        assert isinstance(focused, TaskRow) and focused.task_id == "T1"

        await pilot.press("down")
        await pilot.pause()
        focused = app.focused
        assert isinstance(focused, TaskRow) and focused.task_id == "T2"
        await pilot.press("up")
        await pilot.pause()

        await pilot.press("enter")
        await pilot.pause()
        assert _sidebar(app).page == "detail"
        assert "Esc 返回" in _plain(app.query_one("#sidebar-hints"))

        await pilot.press("escape")
        await pilot.pause()
        sidebar = _sidebar(app)
        assert sidebar.page == "overview"
        assert sidebar.mode == "overview"
        assert sidebar.display is True
        assert "Enter 打开" in _plain(app.query_one("#sidebar-hints"))

        await pilot.press("escape")
        await pilot.pause()
        assert sidebar.display is True
        assert app.focused is composer

        await pilot.press("f6")
        await pilot.pause()
        assert isinstance(app.focused, TaskRow)
        await pilot.press("f6")
        await pilot.pause()
        assert app.focused is composer


@pytest.mark.asyncio
async def test_click_task_row_opens_detail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(tmp_path, monkeypatch)
    async with app.run_test(size=(140, 30)) as pilot:
        await pilot.pause()
        await _add_tasks(app, "clickable task")
        await pilot.press("f2")
        await pilot.pause()
        await pilot.click(TaskRow)
        await pilot.pause()
        sidebar = _sidebar(app)
        assert sidebar.page == "detail"
        assert "clickable task" in _plain(app.query_one("#sidebar-detail-text"))


@pytest.mark.asyncio
async def test_collapse_button_and_sidebar_command_preserve_draft(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(tmp_path, monkeypatch)
    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause()
        await _add_tasks(app, "draft task")
        composer = app.query_one("#prompt-input", Composer)
        composer.text = "line one\nline two"
        composer.move_cursor((0, 4))

        await pilot.press("f2")
        await pilot.pause()
        assert _sidebar(app).display is True
        assert composer.text == "line one\nline two"

        await pilot.click("#sidebar-collapse")
        await pilot.pause()
        assert _sidebar(app).display is False
        assert app.focused is composer
        assert composer.text == "line one\nline two"
        assert composer.cursor_location == (0, 4)

        await app.submit_text("/sidebar open")
        await pilot.pause()
        assert _sidebar(app).display is True
        await app.submit_text("/sidebar close")
        await pilot.pause()
        assert _sidebar(app).display is False
        assert app.focused is composer
        assert composer.text == "line one\nline two"
        assert composer.cursor_location == (0, 4)


@pytest.mark.asyncio
async def test_sidebar_empty_state_count_and_header(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(tmp_path, monkeypatch)
    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause()
        await pilot.press("f2")
        await pilot.pause()
        sidebar = _sidebar(app)
        assert sidebar.display is True
        assert app.query_one("#sidebar-empty").display is True
        assert _plain(app.query_one("#sidebar-title")) == "Workspace"
        assert app.query_one("#task-tree").display is False
        labels = [str(button.render()) for button in sidebar.query("#sidebar-collapse")]
        assert labels and "+" not in labels[0]

        await pilot.press("f2")
        await pilot.pause()
        await _add_tasks(app, "one", "two")
        runtime = app.runtime
        assert runtime is not None
        runtime.tasks.apply("complete", id="T1")
        runtime.tasks.apply("abandon", id="T2")
        app.controller._refresh_task_tree()
        await pilot.pause()
        assert _plain(app.query_one("#task-count")) == "1/2 完成 · 1 放弃"
        assert app.query_one("#sidebar-empty").display is False


@pytest.mark.asyncio
async def test_resize_preserves_transcript_scroll_and_detail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(tmp_path, monkeypatch)
    async with app.run_test(size=(160, 24)) as pilot:
        await pilot.pause()
        for index in range(30):
            await app._append_message("system", f"line {index}")
        await _add_tasks(app, "resizable task")
        transcript = app.query_one("#transcript")
        await pilot.pause()
        transcript.scroll_to(y=6, animate=False, immediate=True)
        await pilot.pause()
        scroll_y = transcript.scroll_y
        assert scroll_y > 0

        await pilot.press("f2")
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        assert _sidebar(app).page == "detail"

        for width in (79, 80, 111, 112, 133, 134, 160):
            await pilot.resize_terminal(width, 24)
            await pilot.pause()
            assert transcript.scroll_y == scroll_y
            assert _sidebar(app).page == "detail"
            assert "resizable task" in _plain(app.query_one("#sidebar-detail-text"))

        await pilot.resize_terminal(120, 18)
        await pilot.pause()
        assert transcript.scroll_y == scroll_y
        assert _sidebar(app).page == "detail"


@pytest.mark.asyncio
async def test_switching_session_resets_and_restores_sidebar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(tmp_path, monkeypatch)
    async with app.run_test(size=(140, 30)) as pilot:
        await pilot.pause()
        await _add_tasks(app, "session task")
        first_id = app.active_session_id
        assert first_id is not None
        await pilot.press("f2")
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        assert _sidebar(app).page == "detail"

        await app.submit_text("/new")
        await pilot.pause()
        sidebar = _sidebar(app)
        assert sidebar.mode == "hidden"
        assert sidebar.page == "overview"
        assert sidebar.display is False

        await app.submit_text(f"/resume {first_id}")
        await pilot.pause()
        assert sidebar.mode == "expanded"
        assert sidebar.page == "detail"
        assert "session task" in _plain(app.query_one("#sidebar-detail-text"))


@pytest.mark.asyncio
async def test_approval_escape_wins_over_sidebar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(tmp_path, monkeypatch)
    async with app.run_test(size=(140, 30)) as pilot:
        await pilot.pause()
        await _add_tasks(app, "approval task")
        await pilot.press("f2")
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        sidebar = _sidebar(app)
        assert sidebar.page == "detail"

        dock = app.query_one("#dock", DockView)
        question = Question(
            prompt="Allow tool `bash`?\n\nls",
            options=[
                Choice(label="once", value="once"),
                Choice(label="deny", value="deny"),
            ],
        )
        task = asyncio.create_task(dock.approval_panel.ask_approval(question))
        await pilot.pause()
        assert dock.approval_panel.is_open
        sidebar.focus_sidebar()
        await pilot.pause()
        await pilot.press("escape")
        await pilot.pause()
        value, cancelled = await task
        assert cancelled is True
        assert value == "deny"
        assert sidebar.page == "detail"


def test_session_bar_title_and_short_model() -> None:
    titled = SessionBar.build_text(
        SessionBarData(
            project="proj", title="My Title", model="opencode-go/muse-ember-1.1"
        ),
        120,
    ).plain
    assert "✦ sake   proj / My Title" in titled
    assert "muse-ember-1.1" in titled
    assert "opencode-go" not in titled
    assert "/model" not in titled

    untitled = SessionBar.build_text(
        SessionBarData(project="proj", model="opencode-go/muse-ember-1.1"), 120
    ).plain
    assert "✦ sake   proj" in untitled
    assert " / " not in untitled

    narrow = SessionBar.build_text(
        SessionBarData(
            project="proj",
            title="a very long session title here",
            model="opencode-go/muse-ember-1.1",
        ),
        40,
    )
    assert narrow.cell_len <= 40
    assert "proj" in narrow.plain
    assert "muse-ember-1.1" in narrow.plain
    assert "…" in narrow.plain

    tight_title = SessionBar.build_text(
        SessionBarData(project="proj", title="Hi", model=None), 18
    ).plain
    assert "/ Hi" in tight_title

    runtime = SimpleNamespace(
        record=SimpleNamespace(meta=SimpleNamespace(cwd="/tmp/proj", title="  Hi  ")),
        model="provider/model-x",
    )
    assert build_session_bar_data(runtime).title == "Hi"
    runtime.record.meta.title = "   "
    assert build_session_bar_data(runtime).title is None


def test_status_bar_context_rules_and_narrow_degradation() -> None:
    fresh = StatusBar._build_text(StatusBarData(pwd="~"), 120).plain
    assert "ctx" not in fresh and "0%" not in fresh
    assert "pwd" not in fresh and "~" not in fresh
    assert fresh == ""

    known = StatusBar._build_text(
        StatusBarData(pwd="~", ctx_pct=42.4, ctx_used=48_000, token_in=1_000, cost=1.0),
        120,
    ).plain
    assert "ctx 42%" in known
    assert "▰" not in known and "↑" not in known and "$" not in known

    unknown = StatusBar._build_text(
        StatusBarData(pwd="~", ctx_used=107_000, ctx_pct=None, ctx_window=None), 120
    ).plain
    assert "ctx 107k" in unknown

    running = StatusBar._build_text(
        StatusBarData(pwd="~", turn_state="running", ctx_pct=90.0), 120
    ).plain
    assert running == "ctx 90%"

    narrow = StatusBar._build_text(
        StatusBarData(
            pwd="~/some/long/path",
            branch="feature/branch",
            permission_mode="auto",
            ctx_pct=90.0,
        ),
        30,
    )
    assert narrow.cell_len <= 30
    assert "feature/bra" in narrow.plain
    assert "ctx 90%" in narrow.plain


def test_key_hint_bar_visibility_by_state() -> None:
    idle = KeyHintBar("idle")
    assert idle.display is True
    hints = idle.build_text("idle", 120)
    assert hints.plain == "Shift+Tab Mode  ? Shortcuts"

    warn = KeyHintBar("idle", context_warn=True)
    assert warn.display is True
    assert "/compact" in warn.build_text("idle", 120, context_warn=True).plain

    running = KeyHintBar("running")
    assert running.display is True
    assert "Esc Esc Stop" in running.build_text("running", 120).plain

    suggestion_bar = KeyHintBar("idle")
    suggestion_bar.set_suggestion(True)
    assert suggestion_bar.display is True


def test_shortcut_help_lists_sidebar_keys() -> None:
    assert "F2" in render_shortcuts_text(100).plain
    assert "F6" in render_shortcuts_text(100).plain
    assert "F2" in SHORTCUTS_HELP
    assert "F6" in SHORTCUTS_HELP


def _focused_row(app: Any) -> TaskRow | None:
    focused = app.focused
    return focused if isinstance(focused, TaskRow) else None


@pytest.mark.asyncio
async def test_sidebar_tab_cycles_locally_and_shift_tab_keeps_permission_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(tmp_path, monkeypatch)
    async with app.run_test(size=(140, 30)) as pilot:
        await pilot.pause()
        await _add_tasks(app, "alpha", "beta")
        runtime = app.runtime
        assert runtime is not None
        mode_before = str(runtime.get_effective_permission_mode())
        composer = app.query_one("#prompt-input", Composer)
        await pilot.press("f2")
        await pilot.pause()
        first = _focused_row(app)
        assert first is not None and first.task_id == "T1"

        await pilot.press("tab")
        await pilot.pause()
        second = _focused_row(app)
        assert second is not None and second.task_id == "T2"
        assert app.focused is not composer

        await pilot.press("shift+tab")
        await pilot.pause()
        assert isinstance(app.focused, TaskRow) and app.focused.task_id == "T1"
        assert str(runtime.get_effective_permission_mode()) == mode_before

        for _ in range(3):
            await pilot.press("tab")
            await pilot.pause()
            assert app.focused is not composer
            assert _inside_sidebar(app)
        assert str(runtime.get_effective_permission_mode()) == mode_before


def _inside_sidebar(app: Any) -> bool:
    focused = app.focused
    return focused is not None and any(
        isinstance(widget, WorkspaceSidebar) for widget in focused.ancestors_with_self
    )


@pytest.mark.asyncio
async def test_background_refresh_keeps_focus_on_same_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(tmp_path, monkeypatch)
    async with app.run_test(size=(140, 30)) as pilot:
        await pilot.pause()
        await _add_tasks(app, "alpha", "beta")
        await pilot.press("f2")
        await pilot.pause()
        await pilot.press("down")
        await pilot.pause()
        row_before = _focused_row(app)
        assert row_before is not None and row_before.task_id == "T2"

        runtime = app.runtime
        assert runtime is not None
        runtime.tasks.apply("complete", id="T1")
        runtime.tasks.apply("rename", id="T2", summary="beta renamed")
        app.controller._refresh_task_tree()
        await pilot.pause()

        assert app.focused is row_before
        assert "beta renamed" in _plain(row_before)


@pytest.mark.asyncio
async def test_selection_moves_in_tree_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(tmp_path, monkeypatch)
    async with app.run_test(size=(140, 30)) as pilot:
        await pilot.pause()
        await app.submit_text("/task add parent")
        await pilot.pause()
        await app.submit_text("/task add second root")
        await pilot.pause()
        await app.submit_text("/task add child --parent T1")
        await pilot.pause()
        sidebar = _sidebar(app)
        assert app.runtime is not None
        ordered = [task.id for task, _ in flatten_tasks(app.runtime.tasks.tasks)]
        assert ordered == ["T1", "T1.1", "T2"]

        await pilot.press("f2")
        await pilot.pause()
        assert _focused_row(app).task_id == "T1"  # type: ignore[union-attr]
        await pilot.press("down")
        await pilot.pause()
        assert _focused_row(app).task_id == "T1.1"  # type: ignore[union-attr]
        assert sidebar.selected_task_id == "T1.1"
        await pilot.press("down")
        await pilot.pause()
        assert _focused_row(app).task_id == "T2"  # type: ignore[union-attr]
        await pilot.press("up")
        await pilot.pause()
        assert _focused_row(app).task_id == "T1.1"  # type: ignore[union-attr]


@pytest.mark.asyncio
async def test_detail_focus_and_scrolling_do_not_switch_task_or_transcript(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(tmp_path, monkeypatch)
    async with app.run_test(size=(140, 20)) as pilot:
        await pilot.pause()
        for index in range(30):
            await app._append_message("system", f"line {index}")
        await _add_tasks(app, "word " * 120)
        transcript = app.query_one("#transcript")
        await pilot.pause()
        transcript.scroll_to(y=6, animate=False, immediate=True)
        await pilot.pause()
        transcript_y = transcript.scroll_y
        assert transcript_y == 6

        await pilot.press("f2")
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        sidebar = _sidebar(app)
        assert sidebar.page == "detail"
        assert app.focused is not None and app.focused.id == "sidebar-detail"
        selected_before = sidebar.selected_task_id
        scroll = app.query_one("#sidebar-scroll")
        assert scroll.max_scroll_y > 0

        await pilot.press("f6")
        await pilot.pause()
        composer = app.query_one("#prompt-input", Composer)
        assert app.focused is composer
        await pilot.press("f6")
        await pilot.pause()
        assert app.focused is not None and app.focused.id == "sidebar-detail"

        await pilot.press("down")
        await pilot.pause()
        assert scroll.scroll_y > 0
        assert sidebar.selected_task_id == selected_before
        assert transcript.scroll_y == transcript_y

        await pilot.press("pagedown")
        await pilot.pause()
        assert sidebar.selected_task_id == selected_before
        assert transcript.scroll_y == transcript_y

        await pilot.press("f2")
        await pilot.pause()
        assert sidebar.display is False
        await pilot.press("f2")
        await pilot.pause()
        assert sidebar.page == "detail"
        assert app.focused is not None and app.focused.id == "sidebar-detail"


@pytest.mark.asyncio
async def test_small_height_sidebar_scrolls_fifth_task_into_view(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(tmp_path, monkeypatch)
    async with app.run_test(size=(120, 18)) as pilot:
        await pilot.pause()
        await _add_tasks(app, "one", "two", "three", "four", "five")
        await pilot.press("f2")
        await pilot.pause()
        for _ in range(3):
            await pilot.press("down")
            await pilot.pause()
        row = _focused_row(app)
        assert row is not None and row.task_id == "T4"
        sidebar = _sidebar(app)
        assert row.region.y >= sidebar.region.y
        assert (
            row.region.y + row.region.height <= sidebar.region.y + sidebar.region.height
        )


@pytest.mark.asyncio
async def test_new_session_clears_sidebar_title_and_detail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(tmp_path, monkeypatch)
    async with app.run_test(size=(140, 30)) as pilot:
        await pilot.pause()
        await _add_tasks(app, "alpha secret task")
        await pilot.press("f2")
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        assert "alpha" in _plain(app.query_one("#sidebar-title"))

        await app.submit_text("/new")
        await pilot.pause()
        await pilot.press("f2")
        await pilot.pause()
        assert _plain(app.query_one("#sidebar-title")) == "Workspace"
        assert "alpha" not in _plain(app.query_one("#sidebar-detail-text"))
        assert _sidebar(app).page == "overview"


@pytest.mark.asyncio
async def test_f2_f6_blocked_by_approval_and_modal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(tmp_path, monkeypatch)
    async with app.run_test(size=(140, 30)) as pilot:
        await pilot.pause()
        await _add_tasks(app, "gated task")
        await pilot.press("f2")
        await pilot.pause()
        sidebar = _sidebar(app)
        assert sidebar.display is True

        dock = app.query_one("#dock", DockView)
        question = Question(
            prompt="Allow tool `bash`?\n\nls",
            options=[
                Choice(label="once", value="once"),
                Choice(label="deny", value="deny"),
            ],
        )
        task = asyncio.create_task(dock.approval_panel.ask_approval(question))
        await pilot.pause()
        assert dock.approval_panel.is_open
        focused_before = app.focused
        await pilot.press("f2")
        await pilot.pause()
        assert sidebar.display is True and sidebar.page == "overview"
        assert app.focused is focused_before
        await pilot.press("f6")
        await pilot.pause()
        assert app.focused is focused_before
        assert _inside_sidebar(app) is False

        await pilot.press("escape")
        await pilot.pause()
        await task

        await pilot.press("f1")
        await pilot.pause()
        from sake.app.tui.screens.modals.shortcuts import ShortcutsModal

        assert isinstance(app.screen, ShortcutsModal)
        modal_focused = app.focused
        await pilot.press("f2")
        await pilot.pause()
        assert isinstance(app.screen, ShortcutsModal)
        assert sidebar.display is True
        assert app.focused is modal_focused
        await pilot.press("f6")
        await pilot.pause()
        assert isinstance(app.screen, ShortcutsModal)
        assert app.focused is modal_focused


@pytest.mark.asyncio
async def test_typed_sidebar_command_opens_and_holds_focus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(tmp_path, monkeypatch)
    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause()
        await _add_tasks(app, "typed task")
        composer = app.query_one("#prompt-input", Composer)
        composer.focus()
        await pilot.pause()
        for char in "/sidebar":
            await pilot.press("slash" if char == "/" else char)
        await pilot.pause()
        assert composer.text == "/sidebar"
        await pilot.press("enter")
        await pilot.pause()
        await pilot.pause()
        sidebar = _sidebar(app)
        assert sidebar.display is True
        assert app.focused is not composer
        row = _focused_row(app)
        assert row is not None and row.task_id == "T1"
        assert composer.text == ""


@pytest.mark.asyncio
async def test_collapse_while_approval_open_returns_focus_to_panel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(tmp_path, monkeypatch)
    async with app.run_test(size=(140, 30)) as pilot:
        await pilot.pause()
        await _add_tasks(app, "collapse task")
        await pilot.press("f2")
        await pilot.pause()
        dock = app.query_one("#dock", DockView)
        question = Question(
            prompt="Allow tool `bash`?\n\nls",
            options=[
                Choice(label="once", value="once"),
                Choice(label="deny", value="deny"),
            ],
        )
        task = asyncio.create_task(dock.approval_panel.ask_approval(question))
        await pilot.pause()
        assert dock.approval_panel.is_open

        await pilot.click("#sidebar-collapse")
        await pilot.pause()
        assert _sidebar(app).display is False
        composer = app.query_one("#prompt-input", Composer)
        assert app.focused is not None
        assert app.focused is not composer
        assert app.focused is dock.approval_panel

        await pilot.press("escape")
        await pilot.pause()
        await task


def test_status_bar_narrow_keeps_extras_and_session_title_without_model() -> None:
    row = StatusBar._build_text(
        StatusBarData(
            pwd="~/proj",
            branch="main",
            git_dirty=True,
            bg_jobs=2,
            ctx_pct=10.0,
        ),
        80,
    ).plain
    assert "● dirty" in row
    assert "⚙ 2 bg" in row
    hints = KeyHintBar.build_text(
        "idle", 80, permission_mode="auto", mode_badge="COMPOSE"
    ).plain
    assert hints.startswith("Auto  COMPOSE  ")

    titled = SessionBar.build_text(
        SessionBarData(project="proj", title="Hi", model=None), 20
    ).plain
    assert "/ Hi" in titled


@pytest.mark.asyncio
async def test_shrinking_task_list_keeps_remaining_rows_rendered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(tmp_path, monkeypatch)
    async with app.run_test(size=(140, 30)) as pilot:
        await pilot.pause()
        await _add_tasks(app, "one", "two", "three")
        await pilot.press("f2")
        await pilot.pause()
        before = {row.task_id: row for row in _sidebar(app)._rows()}
        assert list(before) == ["T1", "T2", "T3"]

        runtime = app.runtime
        assert runtime is not None
        runtime.tasks.tasks = [t for t in runtime.tasks.tasks if t.id != "T2"]
        app.controller._refresh_task_tree()
        await pilot.pause()
        await pilot.pause()

        rows = _sidebar(app)._rows()
        assert [row.task_id for row in rows] == ["T1", "T3"]
        assert rows[0] is before["T1"] and rows[1] is before["T3"]
        assert "one" in _plain(rows[0]) and "three" in _plain(rows[1])
        container = app.query_one("#sidebar-task-rows")
        assert list(container.children) == rows


@pytest.mark.asyncio
async def test_chinese_rows_wrap_to_at_most_two_lines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(tmp_path, monkeypatch)
    async with app.run_test(size=(112, 30)) as pilot:
        await pilot.pause()
        await _add_tasks(app, "汉" * 80, "汉" * 80)
        await pilot.press("f2")
        await pilot.pause()
        rows = _sidebar(app)._rows()
        assert [row.size.height for row in rows] == [2, 1]

        await pilot.resize_terminal(79, 30)
        await pilot.pause()
        await pilot.pause()
        rows = _sidebar(app)._rows()
        assert [row.size.height for row in rows] == [2, 1]

        await pilot.resize_terminal(80, 30)
        await pilot.pause()
        await pilot.pause()
        rows = _sidebar(app)._rows()
        assert [row.size.height for row in rows] == [2, 1]


@pytest.mark.asyncio
async def test_resize_rerenders_rows_at_new_width(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(tmp_path, monkeypatch)
    async with app.run_test(size=(79, 30)) as pilot:
        await pilot.pause()
        await _add_tasks(app, "short", "a" * 69 + "汉" * 10)
        await pilot.press("f2")
        await pilot.pause()
        row = _sidebar(app)._rows()[1]
        plain_before = _plain(row)
        assert "汉" not in plain_before

        await pilot.resize_terminal(80, 30)
        await pilot.pause()
        await pilot.pause()
        assert _sidebar(app).sidebar_layout is not None
        assert _sidebar(app).sidebar_layout.width == 40
        row = _sidebar(app)._rows()[1]
        plain_after = _plain(row)
        assert len(plain_after) < len(plain_before)
        assert "汉" not in plain_after


@pytest.mark.asyncio
async def test_tab_to_row_syncs_selection_for_arrow_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(tmp_path, monkeypatch)
    async with app.run_test(size=(140, 30)) as pilot:
        await pilot.pause()
        await _add_tasks(app, "one", "two", "three")
        await pilot.press("f2")
        await pilot.pause()
        await pilot.press("tab")
        await pilot.pause()
        assert _focused_row(app).task_id == "T2"  # type: ignore[union-attr]
        assert _sidebar(app).selected_task_id == "T2"
        await pilot.press("down")
        await pilot.pause()
        assert _focused_row(app).task_id == "T3"  # type: ignore[union-attr]


@pytest.mark.asyncio
async def test_clicking_row_while_approval_open_keeps_approval_focus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(tmp_path, monkeypatch)
    async with app.run_test(size=(140, 30)) as pilot:
        await pilot.pause()
        await _add_tasks(app, "approval row task")
        await pilot.press("f2")
        await pilot.pause()
        dock = app.query_one("#dock", DockView)
        question = Question(
            prompt="Allow tool `bash`?\n\nls",
            options=[
                Choice(label="once", value="once"),
                Choice(label="deny", value="deny"),
            ],
        )
        task = asyncio.create_task(dock.approval_panel.ask_approval(question))
        await pilot.pause()
        assert dock.approval_panel.is_open

        await pilot.click(TaskRow)
        await pilot.pause()
        assert _sidebar(app).page == "overview"
        assert app.focused is dock.approval_panel
        await pilot.press("n")
        await pilot.pause()
        assert await task == ("deny", False)

        task = asyncio.create_task(dock.approval_panel.ask_approval(question))
        await pilot.pause()
        await pilot.click(TaskRow)
        await pilot.pause()
        assert app.focused is dock.approval_panel
        await pilot.press("y")
        await pilot.pause()
        assert await task == ("once", False)


@pytest.mark.asyncio
async def test_collapse_during_approval_edit_focuses_edit_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(tmp_path, monkeypatch)
    async with app.run_test(size=(140, 30)) as pilot:
        await pilot.pause()
        await _add_tasks(app, "edit task")
        await pilot.press("f2")
        await pilot.pause()
        dock = app.query_one("#dock", DockView)
        question = Question(
            prompt="Allow tool `bash`?\n\nls",
            options=[
                Choice(label="once", value="once"),
                Choice(label="deny", value="deny"),
            ],
        )
        task = asyncio.create_task(dock.approval_panel.ask_approval(question))
        await pilot.pause()
        await pilot.press("e")
        await pilot.pause()
        edit_input = app.query_one("#approval-edit-input")
        assert app.focused is edit_input

        await pilot.click("#sidebar-collapse")
        await pilot.pause()
        assert _sidebar(app).display is False
        assert app.focused is edit_input

        await pilot.press("escape")
        await pilot.pause()
        await pilot.press("n")
        await pilot.pause()
        await task


@pytest.mark.asyncio
async def test_detail_scrolls_at_low_height(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(tmp_path, monkeypatch)
    async with app.run_test(size=(120, 18)) as pilot:
        await pilot.pause()
        await _add_tasks(app, "word " * 150)
        await pilot.press("f2")
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        scroll = app.query_one("#sidebar-scroll")
        assert scroll.max_scroll_y > 0
        await pilot.press("down")
        await pilot.pause()
        assert scroll.scroll_y > 0


@pytest.mark.asyncio
async def test_switching_sessions_never_reuses_pending_row_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(tmp_path, monkeypatch)
    async with app.run_test(size=(140, 30)) as pilot:
        await pilot.pause()
        await _add_tasks(app, "Alpha session task")
        session_a = app.active_session_id
        assert session_a is not None
        await pilot.press("f2")
        await pilot.pause()
        rows = _sidebar(app)._rows()
        assert len(rows) == 1 and "Alpha" in _plain(rows[0])

        await app.submit_text("/new")
        await pilot.pause()
        await _add_tasks(app, "Beta session task")
        session_b = app.active_session_id
        assert session_b is not None and session_b != session_a
        await pilot.press("f2")
        await pilot.pause()
        rows = _sidebar(app)._rows()
        assert len(rows) == 1 and "Beta" in _plain(rows[0])
        assert "Alpha" not in _plain(rows[0])

        await pilot.resize_terminal(120, 30)
        await pilot.pause()
        rows = _sidebar(app)._rows()
        assert len(rows) == 1 and "Beta" in _plain(rows[0])

        await app.submit_text(f"/resume {session_a}")
        await pilot.pause()
        await pilot.pause()
        rows = _sidebar(app)._rows()
        assert len(rows) == 1 and "Alpha" in _plain(rows[0])
        assert "Beta" not in _plain(rows[0])

        await app.submit_text(f"/resume {session_b}")
        await pilot.pause()
        await pilot.pause()
        rows = _sidebar(app)._rows()
        assert len(rows) == 1 and "Beta" in _plain(rows[0])
        assert "Alpha" not in _plain(rows[0])


@pytest.mark.asyncio
async def test_many_long_chinese_rows_do_not_wrap_with_scrollbar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(tmp_path, monkeypatch)
    async with app.run_test(size=(120, 18)) as pilot:
        await pilot.pause()
        for _ in range(15):
            await _add_tasks(app, "汉" * 80)
        await pilot.press("f2")
        deadline = asyncio.get_running_loop().time() + 10.0
        scroll = app.query_one("#sidebar-scroll")
        rows = _sidebar(app)._rows()
        while asyncio.get_running_loop().time() < deadline:
            await pilot.pause()
            rows = _sidebar(app)._rows()
            if (
                scroll.max_scroll_y > 0
                and len(rows) == 15
                and rows[0].size.height <= 2
                and all(row.size.height == 1 for row in rows[1:])
            ):
                break
        assert scroll.max_scroll_y > 0
        assert len(rows) == 15
        assert rows[0].size.height <= 2
        assert all(row.size.height == 1 for row in rows[1:])

        await pilot.resize_terminal(112, 18)
        await pilot.pause()
        await pilot.pause()
        rows = _sidebar(app)._rows()
        assert all(row.size.height == 1 for row in rows[1:])

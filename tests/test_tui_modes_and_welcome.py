"""Integration and unit tests for P0-3 Shift+Tab, P1-2 narrow bars, and P1-1 welcome."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest
from rich.cells import cell_len

from sake.agent.harness.ask import Choice, Question
from sake.app.build import build_app_runtime
from sake.app.permission_mode import PermissionMode
from sake.app.tui import SakeApp, ui_sync
from sake.app.tui.blocks import WelcomeBox
from sake.app.tui.key_hints import KeyHintBar
from sake.app.tui.screens.modals.shortcuts import ShortcutsModal
from sake.app.tui.session_bar import SessionBar, SessionBarData
from sake.app.tui.statusbar import StatusBar, StatusBarData, build_status_data
from sake.app.tui.views import DockView
from sake.app.tui.welcome_view import (
    _mode_display,
    build_settled_welcome,
    collect_welcome_context,
)
from sake.session import FileTapeStore


def _make_app(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    trusted: bool | None = True,
    store: FileTapeStore | None = None,
) -> SakeApp:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("TERM", "xterm-256color")
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    tape_store = store or FileTapeStore(tmp_path / "sessions")
    runtime = build_app_runtime(ws, store=tape_store, trusted=trusted, interactive=True)
    return SakeApp(runtime=runtime, workspace=ws, store=tape_store, trusted=trusted)


@pytest.mark.asyncio
async def test_shift_tab_cycles_three_modes_and_keeps_composer_focus(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _make_app(tmp_path, monkeypatch, trusted=True)
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        dock = pilot.app.query_one("#dock", DockView)
        status = pilot.app.query_one("#status-line", StatusBar)
        assert pilot.app.focused is dock.composer
        assert app.runtime.permission_mode is PermissionMode.AUTO
        assert status._data.permission_mode == "auto"
        assert "Auto" in str(dock.key_hints.render())

        await pilot.press("shift+tab")
        await pilot.pause()
        assert app.runtime.permission_mode is PermissionMode.PLAN
        assert status._data.permission_mode == "plan"
        assert dock.key_hints._permission_mode == "plan"
        assert "Mode: Plan" in str(dock.key_hints.render())
        assert pilot.app.focused is dock.composer

        await pilot.press("shift+tab")
        await pilot.pause()
        assert app.runtime.permission_mode is PermissionMode.ASK
        assert status._data.permission_mode == "ask"
        assert dock.key_hints._permission_mode == "ask"
        dock.key_hints.clear_notice()
        assert "? Ask" in str(dock.key_hints.render())
        assert pilot.app.focused is dock.composer

        await pilot.press("shift+tab")
        await pilot.pause()
        assert app.runtime.permission_mode is PermissionMode.AUTO
        assert status._data.permission_mode == "auto"
        assert pilot.app.focused is dock.composer


@pytest.mark.asyncio
async def test_shift_tab_blocked_during_modal_and_picker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _make_app(tmp_path, monkeypatch, trusted=True)
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        await pilot.press("question_mark")
        await pilot.pause()
        assert isinstance(pilot.app.screen, ShortcutsModal)

        await pilot.press("shift+tab")
        await pilot.pause()
        assert app.runtime.permission_mode is PermissionMode.AUTO

        await pilot.press("escape")
        await pilot.pause()
        assert not isinstance(pilot.app.screen, ShortcutsModal)

        dock = pilot.app.query_one("#dock", DockView)
        question = Question(
            prompt="Pick",
            options=[
                Choice(label="One", value="one"),
                Choice(label="Two", value="two"),
            ],
        )
        task = asyncio.create_task(dock.dock_picker.ask_nullable(question))
        await pilot.pause()
        assert dock.dock_picker.is_open
        await pilot.press("shift+tab")
        await pilot.pause()
        assert app.runtime.permission_mode is PermissionMode.AUTO
        dock.dock_picker._focus_active_input()
        await pilot.press("escape")
        await asyncio.wait_for(task, timeout=2.0)

        approval_q = Question(
            prompt="Allow tool `bash`? ls",
            options=[
                Choice(label="Allow once", value="once"),
                Choice(label="Deny", value="deny"),
            ],
        )
        ap_task = asyncio.create_task(dock.approval_panel.ask_approval(approval_q))
        await pilot.pause()
        assert dock.approval_panel.is_open
        await pilot.press("shift+tab")
        await pilot.pause()
        assert app.runtime.permission_mode is PermissionMode.AUTO
        dock.approval_panel.cancel()
        await asyncio.wait_for(ap_task, timeout=2.0)


def _hint_line(data: StatusBarData) -> str:
    return KeyHintBar.build_text("idle", 40, permission_mode=data.permission_mode).plain


def test_untrusted_and_pending_trust_render_ro_and_ask(tmp_path: Path) -> None:
    ro_rt = build_app_runtime(
        tmp_path, store=FileTapeStore(tmp_path / "s1"), trusted=False, interactive=True
    )
    ro_data = build_status_data(ro_rt)
    assert ro_data.permission_mode == "ro"
    assert "RO" in _hint_line(ro_data)

    ask_rt = build_app_runtime(
        tmp_path, store=FileTapeStore(tmp_path / "s2"), trusted=None, interactive=True
    )
    ask_data = build_status_data(ask_rt)
    assert ask_data.permission_mode == "ask"
    assert "Auto" not in _hint_line(ask_data)
    assert "Ask" in _hint_line(ask_data)

    assert _mode_display(None, narrow=False) == "Ask"
    ctx_none = collect_welcome_context(
        SimpleNamespace(runtime=None, trusted=None, workspace=tmp_path)
    )
    assert ctx_none.mode == "ask"
    rendered_none = build_settled_welcome(
        "pour", ctx_none, accent="cyan", width=60, height=20
    ).plain
    assert "Auto" not in rendered_none
    assert "Ask" in rendered_none


@pytest.mark.asyncio
async def test_cycle_permission_mode_notice_reflects_effective_mode_when_pending_trust(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _make_app(tmp_path, monkeypatch, trusted=None)
    notices: list[str] = []
    app.notify = lambda message, **_kw: notices.append(str(message))  # type: ignore[method-assign]
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        app.runtime.set_permission_mode(PermissionMode.ASK)
        notices.clear()
        ui_sync.cycle_permission_mode_ui(app.controller)
        assert notices == []
        hints = pilot.app.query_one("#key-hints", KeyHintBar)
        assert str(hints.render()) == "Mode: auto (effective: ask)"


def test_narrow_40_cols_status_bar_and_session_bar() -> None:
    status_data = StatusBarData(
        pwd="~/software/myproject/python/mybot",
        branch="feat/ux",
        ctx_pct=12.0,
        cost=0.04,
        permission_mode="auto",
    )
    narrow = StatusBar._build_text(status_data, 38).plain
    assert cell_len(narrow) <= 38
    assert "\n" not in narrow
    assert "Auto" in _hint_line(status_data)
    assert "⎇ feat/ux" in narrow
    assert "ctx 12%" in narrow
    assert "$0.04" not in narrow
    assert "mybot" not in narrow

    plan_narrow = KeyHintBar.build_text("idle", 38, permission_mode="plan").plain
    assert plan_narrow.startswith("⏸ Plan")
    assert cell_len(plan_narrow) <= 38

    session_data = SessionBarData(
        project="mybot",
        session_label="Session #1",
        turn_number=2,
        model="anthropic/claude-opus-5-5",
        provider="Anthropic",
    )
    sbar_40 = SessionBar.build_text(session_data, 40).plain
    assert cell_len(sbar_40) <= 40
    assert "✦ sake" in sbar_40
    assert "claude-opus-5-5" in sbar_40
    assert "/model" not in sbar_40


@pytest.mark.asyncio
async def test_welcome_screen_responsive_layout_and_recent_sessions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = FileTapeStore(tmp_path / "sessions")
    ws = tmp_path / "ws"
    ws.mkdir()
    store.create(cwd=ws, title="Fix login timeout", model="glm-5.1")
    store.create(cwd=ws, title="Add diff renderer", model="glm-5.1")

    app_wide = _make_app(tmp_path, monkeypatch, trusted=True, store=store)
    async with app_wide.run_test(size=(100, 30)) as pilot:
        await pilot.pause(0.05)
        rendered = str(app_wide.query_one("#welcome", WelcomeBox).render())
        assert "▀" in rendered or "▄" in rendered
        assert "Auto" in rendered
        assert "Fix login timeout" in rendered
        assert "Add diff renderer" in rendered

    app_narrow = _make_app(tmp_path, monkeypatch, trusted=True, store=store)
    async with app_narrow.run_test(size=(40, 20)) as pilot:
        await pilot.pause(0.05)
        rendered_narrow = str(app_narrow.query_one("#welcome", WelcomeBox).render())
        assert "▀" not in rendered_narrow and "▄" not in rendered_narrow
        assert "s a k e" in rendered_narrow
        assert "Auto" in rendered_narrow
        assert "Add diff renderer" in rendered_narrow
        assert len(rendered_narrow.splitlines()) <= 9

"""Cross-workstream Pilot and command integration tests for the UX refactor."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from sake import auth, config
from sake.agent.runtime.tape import TapeEntryKind
from sake.app.build import build_app_runtime
from sake.app.commands import SlashCommandRouter
from sake.app.tui.app import SakeApp
from sake.app.tui.blocks import WelcomeBox
from sake.app.tui.session_bar import SessionBar
from sake.app.tui.statusbar import StatusBar, build_status_data
from sake.app.tui.tool_views import ToolCallView, ToolCallViewData
from sake.app.tui.ui_sync import sync_chrome
from sake.app.tui.widgets import COMPOSER_PLACEHOLDER, Composer
from sake.provider.client import ProviderClient
from sake.provider.types.completion_response import CompletionResponse
from sake.provider.types.message import Message
from sake.session import FileTapeStore


class _StubProvider(ProviderClient):
    def __init__(self, model: str = "qwen4-sc117-iq2xs") -> None:
        self._model = model

    async def create_chat_completion(
        self, messages: list[Any], model: str | None = None, **kwargs: Any
    ) -> CompletionResponse:
        resp = CompletionResponse()
        resp.choices[0].message = Message(role="assistant", content="ok")
        return resp

    async def stream_chat_completion(
        self, messages: list[Any], model: str | None = None, **kwargs: Any
    ):
        if False:
            yield None


def _seed_auth(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "sake_home"))
    auth_cfg = config.Auth(
        profiles={
            "local": config.Profile(
                provider="openai",
                base_url="http://127.0.0.1:11500/v1",
                api_key="local-key",
                models=["qwen4-sc117-iq2xs", "qwen4-fast"],
            )
        }
    )
    config.save_auth(auth_cfg)
    auth.select_model("local", "qwen4-sc117-iq2xs")


def _build_runtime(tmp_path: Path, model: str = "qwen4-sc117-iq2xs") -> Any:
    store = FileTapeStore(tmp_path / "sessions")
    runtime = build_app_runtime(tmp_path, store=store, provider=_StubProvider(model))
    runtime.switch_provider(_StubProvider(model), profile="local", model=model)
    return runtime, store


@pytest.mark.asyncio
async def test_provider_window_end_to_end_flows_into_statusbar_and_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed_auth(tmp_path, monkeypatch)
    runtime, _store = _build_runtime(tmp_path)
    router = SlashCommandRouter(runtime, ask_user=AsyncMock(return_value=""))

    before = build_status_data(runtime)
    assert before.ctx_window is None
    assert before.ctx_used is None
    assert before.ctx_pct is None

    res = await router.run("/provider window local 300k")
    assert "300k" in res.message

    runtime.record.tape.append(TapeEntryKind.USER, {"content": "inspect project"})
    after = build_status_data(runtime)
    assert after.ctx_window == 300_000
    assert after.ctx_pct is not None
    rendered = StatusBar._build_text(after, width=100).plain
    assert "ctx" in rendered and "%" in rendered
    assert "/200k" not in rendered
    assert "(auto)" not in rendered

    ctx_res = await router.run("/context")
    assert "300,000" in ctx_res.message


@pytest.mark.asyncio
async def test_changelog_command_returns_recent_changes(tmp_path: Path) -> None:
    runtime, _store = _build_runtime(tmp_path)
    router = SlashCommandRouter(runtime, ask_user=AsyncMock(return_value=""))
    res = await router.run("/changelog")
    assert "Recent changes:" in res.message or "No changelog entries" in res.message


@pytest.mark.asyncio
async def test_pilot_welcome_placeholder_ctrl_p_and_provider_add_wizard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed_auth(tmp_path, monkeypatch)
    store = FileTapeStore(tmp_path / "sessions")
    app = SakeApp(
        workspace=tmp_path,
        store=store,
        provider=_StubProvider(),
        trusted=True,
    )
    with patch("sake.auth.current_client", return_value=_StubProvider("qwen4-fast")):
        async with app.run_test(size=(110, 32)) as pilot:
            await app.workers.wait_for_complete()
            await pilot.pause(0.4)

            assert app.runtime is not None
            app.runtime.switch_provider(
                _StubProvider("qwen4-sc117-iq2xs"),
                profile="local",
                model="qwen4-sc117-iq2xs",
            )
            app.controller._show_welcome_banner()
            app.controller._status().update(build_status_data(app.runtime))
            sync_chrome(app.controller)
            await pilot.pause()

            welcome = app.query_one("#welcome", WelcomeBox)
            welcome_text = str(welcome.render())
            assert "s a k e" in welcome_text
            assert "乾杯 · cheers" in welcome_text
            assert "Poured" not in welcome_text
            assert "## [Unreleased]" not in welcome_text

            composer = app.query_one("#prompt-input", Composer)
            assert composer.placeholder == COMPOSER_PLACEHOLDER

            status_bar = app.query_one("#status-line", StatusBar)
            status_text = str(status_bar.render())
            assert "(auto)" not in status_text
            assert "/200k" not in status_text
            session_bar = app.query_one("#session-bar", SessionBar)
            assert "qwen4-sc117-iq2xs" in str(session_bar.render())

            await pilot.press("ctrl+p")
            await pilot.pause()
            sync_chrome(app.controller)
            await pilot.pause()
            assert app.runtime.model == "qwen4-fast"
            assert "qwen4-fast" in str(session_bar.render())

            with patch.object(
                app.controller, "_login_wizard", new=AsyncMock()
            ) as mock_wizard:
                await app.controller._run_command("/provider add")
                mock_wizard.assert_awaited_once()

            tool_view = ToolCallView("bash")
            transcript = app.query_one("#transcript")
            await transcript.mount(tool_view)
            tool_view.update(
                ToolCallViewData(
                    tool_name="bash",
                    arguments={"cmd": "pytest -q"},
                    phase="update",
                    status="pending",
                    content="line 1\nline 2\nline 3\nline 4",
                )
            )
            await pilot.pause()
            collapsed_text = str(tool_view.render())
            assert "▸" in collapsed_text
            assert "line 4" in collapsed_text
            assert not tool_view.expanded

            tool_view.on_click()
            await pilot.pause()
            assert tool_view.expanded
            assert "▾" in str(tool_view.render())


@pytest.mark.skipif(
    sys.version_info < (3, 12),
    reason="asyncio.eager_task_factory was added in Python 3.12",
)
@pytest.mark.asyncio
async def test_model_picker_keeps_focus_and_arrow_nav_under_eager_task_factory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed_auth(tmp_path, monkeypatch)
    loop = asyncio.get_running_loop()
    previous_factory = loop.get_task_factory()
    loop.set_task_factory(asyncio.eager_task_factory)
    try:
        store = FileTapeStore(tmp_path / "sessions")
        app = SakeApp(
            workspace=tmp_path,
            store=store,
            provider=_StubProvider(),
            trusted=True,
        )
        with patch(
            "sake.auth.current_client", return_value=_StubProvider("qwen4-fast")
        ):
            async with app.run_test(size=(110, 32)) as pilot:
                await app.workers.wait_for_complete()
                await pilot.pause(0.2)
                for key in ("/", "m", "o", "d", "e", "l", "enter"):
                    await pilot.press(key)
                await pilot.pause(0.2)

                picker = app.query_one("#dock-picker")
                assert picker.styles.display == "block"
                assert app.focused is not None
                assert app.focused.id == "picker-filter-input"

                await pilot.press("down", "enter")
                await pilot.pause(0.2)
                assert app.runtime is not None
                assert app.runtime.model == "qwen4-fast"
                assert app.focused is not None
                assert app.focused.id == "prompt-input"
    finally:
        loop.set_task_factory(previous_factory)

"""Pilot integration tests for Composer input history (Up/Down)."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest

from sake import auth, config
from sake.app.build import build_app_runtime
from sake.app.tui import SakeApp
from sake.app.tui.live_sessions import create_and_switch_session, switch_session
from sake.app.tui.slash_complete import SlashAutocomplete
from sake.app.tui.views.dock import DockView
from sake.app.tui.widgets import Composer
from sake.provider.client import ProviderClient
from sake.provider.media import store_image_bytes
from sake.provider.types import (
    Choice,
    CompletionResponse,
    FinishReason,
    Message,
    Role,
    StreamEvent,
)
from sake.provider.types.provider_config import ProviderConfig
from sake.session import FileTapeStore


class _StubProvider(ProviderClient):
    def __init__(self, model: str = "stub-model") -> None:
        self._model = model
        self.config = ProviderConfig()

    def request_options(self, **_kwargs: Any) -> dict[str, Any]:
        return {}

    async def create_chat_completion(
        self, messages: list[Any], model: str | None = None, **kwargs: Any
    ) -> CompletionResponse:
        return CompletionResponse(
            choices=[
                Choice(
                    finish_reason=FinishReason.STOP,
                    message=Message(role=Role.ASSISTANT, content="ok"),
                )
            ]
        )

    async def stream_chat_completion(
        self, messages: list[Any], model: str | None = None, **kwargs: Any
    ) -> AsyncIterator[StreamEvent]:
        resp = await self.create_chat_completion(messages, model=model, **kwargs)
        yield StreamEvent(type="text_start")
        yield StreamEvent(type="text", delta="ok")
        yield StreamEvent(type="done", response=resp)


def _build_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SakeApp:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home" / ".sake"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    config.save_auth(
        config.Auth(
            profiles={
                "local": config.Profile(
                    provider="openai",
                    base_url="http://127.0.0.1:11500/v1",
                    api_key="stub-key",
                    models=["stub-model"],
                )
            }
        )
    )
    auth.select_model("local", "stub-model")
    provider = _StubProvider()
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=provider,
    )
    runtime.switch_provider(provider, profile="local", model="stub-model")
    return SakeApp(runtime=runtime, trusted=True)


async def _wait_idle(app: SakeApp) -> None:
    for _ in range(100):
        await asyncio.sleep(0.01)
        if app.host is not None and app.active_session_id is not None:
            status = app.host.snapshot(app.active_session_id).status.value
            if status not in ("running", "waiting"):
                return


@pytest.mark.asyncio
async def test_single_line_history_recall_and_draft_restore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        composer = pilot.app.query_one("#prompt-input", Composer)

        await pilot.press(*"first")
        await pilot.press("enter")
        await _wait_idle(pilot.app)
        await pilot.pause()

        await pilot.press(*"second")
        await pilot.press("enter")
        await _wait_idle(pilot.app)
        await pilot.pause()

        await pilot.press(*"draft")
        await pilot.pause()
        assert composer.text == "draft"

        await pilot.press("up")
        await pilot.pause()
        assert composer.text == "second"
        assert composer.cursor_location == (0, len("second"))

        await pilot.press("up")
        await pilot.pause()
        assert composer.text == "first"

        await pilot.press("up")
        await pilot.pause()
        assert composer.text == "first"

        await pilot.press("down")
        await pilot.pause()
        assert composer.text == "second"

        await pilot.press("down")
        await pilot.pause()
        assert composer.text == "draft"
        assert composer.cursor_location == (0, len("draft"))

        await pilot.press("up")
        await pilot.pause()
        assert composer.text == "second"
        assert composer._input_history.browsing is True

        await pilot.press("enter")
        await _wait_idle(pilot.app)
        await pilot.pause()
        assert composer.text == ""
        assert composer._input_history.browsing is False


@pytest.mark.asyncio
async def test_multiline_draft_and_recalled_multiline_cursor_navigation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        pilot.app.runtime.record.tape.append_user("older-one")
        pilot.app.runtime.record.tape.append_user("multi-a\nmulti-b")
        composer = pilot.app.query_one("#prompt-input", Composer)

        await pilot.press(*"draft-1")
        await pilot.press("ctrl+j")
        await pilot.press(*"draft-2")
        await pilot.pause()
        assert composer.cursor_location == (1, len("draft-2"))

        await pilot.press("up")
        await pilot.pause()
        assert composer.text == "draft-1\ndraft-2"
        assert composer.cursor_location[0] == 0

        await pilot.press("up")
        await pilot.pause()
        assert composer.text == "multi-a\nmulti-b"
        assert composer.cursor_location == (1, len("multi-b"))

        await pilot.press("up")
        await pilot.pause()
        assert composer.text == "multi-a\nmulti-b"
        assert composer.cursor_location[0] == 0

        await pilot.press("up")
        await pilot.pause()
        assert composer.text == "older-one"


@pytest.mark.asyncio
async def test_soft_wrapped_line_navigates_visually_before_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test(size=(30, 24)) as pilot:
        await pilot.pause()
        pilot.app.runtime.record.tape.append_user("previous-entry")
        long_entry = "entry " * 12
        pilot.app.runtime.record.tape.append_user(long_entry)
        composer = pilot.app.query_one("#prompt-input", Composer)

        long_draft = "word " * 12
        composer.text = long_draft
        composer.move_cursor(composer.document.end)
        await pilot.pause()
        assert not composer.navigator.is_first_wrapped_line(composer.cursor_location)

        await pilot.press("up")
        await pilot.pause()
        assert composer.text == long_draft

        while not composer.navigator.is_first_wrapped_line(composer.cursor_location):
            await pilot.press("up")
            await pilot.pause()
            assert composer.text == long_draft

        await pilot.press("up")
        await pilot.pause()
        assert composer.text == long_entry
        assert composer.navigator.is_last_wrapped_line(composer.cursor_location)

        await pilot.press("up")
        await pilot.pause()
        assert composer.text == long_entry
        assert not composer.navigator.is_last_wrapped_line(composer.cursor_location)

        await pilot.press("down")
        await pilot.pause()
        assert composer.text == long_entry
        while not composer.navigator.is_last_wrapped_line(composer.cursor_location):
            await pilot.press("down")
            await pilot.pause()
            assert composer.text == long_entry

        await pilot.press("down")
        await pilot.pause()
        assert composer.text == long_draft

        # Non-empty selection yields Up/Down to TextArea instead of history.
        composer.select_all()
        await pilot.pause()
        assert not composer.selection.is_empty
        await pilot.press("up")
        await pilot.pause()
        assert composer.text == long_draft


@pytest.mark.asyncio
async def test_slash_dropdown_takes_precedence_over_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        pilot.app.runtime.record.tape.append_user("prior prompt")
        composer = pilot.app.query_one("#prompt-input", Composer)
        ac = pilot.app.query_one("#slash-complete", SlashAutocomplete)

        await pilot.press(*"/")
        await pilot.pause()
        assert ac.display is True
        initial_index = ac.highlighted

        await pilot.press("down")
        await pilot.pause()
        assert composer.text == "/"
        assert ac.highlighted != initial_index

        await pilot.press("up")
        await pilot.pause()
        assert composer.text == "/"
        assert ac.highlighted == initial_index


@pytest.mark.asyncio
async def test_session_switch_follows_active_tape_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        first_id = pilot.app.active_session_id
        assert first_id is not None
        pilot.app.runtime.record.tape.append_user("session-one-msg")
        composer = pilot.app.query_one("#prompt-input", Composer)

        await pilot.press("up")
        await pilot.pause()
        assert composer.text == "session-one-msg"

        await create_and_switch_session(pilot.app.controller)
        await pilot.pause()
        pilot.app.runtime.record.tape.append_user("session-two-msg")

        await pilot.press("up")
        await pilot.pause()
        assert composer.text == "session-two-msg"

        await switch_session(pilot.app.controller, first_id)
        await pilot.pause()
        await pilot.press("up")
        await pilot.pause()
        assert composer.text == "session-one-msg"


@pytest.mark.asyncio
async def test_editing_recalled_entry_turns_it_into_new_draft(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        pilot.app.runtime.record.tape.append_user("first")
        pilot.app.runtime.record.tape.append_user("second")
        composer = pilot.app.query_one("#prompt-input", Composer)

        await pilot.press("up")
        await pilot.pause()
        assert composer.text == "second"

        await pilot.press(*" edited")
        await pilot.pause()
        assert composer.text == "second edited"
        assert composer._input_history.browsing is False

        await pilot.press("up")
        await pilot.pause()
        assert composer.text == "second"

        await pilot.press("down")
        await pilot.pause()
        assert composer.text == "second edited"


@pytest.mark.asyncio
async def test_history_works_while_running_or_thinking_and_preserves_attachments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        pilot.app.runtime.record.tape.append_user("from-tape")
        dock = pilot.app.query_one("#dock", DockView)
        composer = dock.composer
        img_bytes = (
            b"\x89PNG\r\n\x1a\n"
            b"\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00"
            b"\x1f\x15\xc4\x89\x00\x00\x00\x00IEND\xaeB`\x82"
        )
        attachment = store_image_bytes(
            img_bytes, media_type="image/png", name="clip.png"
        )
        dock.attachment_bar.add(attachment)
        composer.suggestion = "stale suggestion"
        dock.apply_turn_state("running")
        await pilot.pause()

        await pilot.press("up")
        await pilot.pause()
        assert composer.text == "from-tape"
        assert composer.suggestion == ""
        assert dock.attachment_bar.attachments == (attachment,)

        dock.apply_turn_state("thinking")
        await pilot.pause()
        await pilot.press("down")
        await pilot.pause()
        assert composer.text == ""
        assert dock.attachment_bar.attachments == (attachment,)


@pytest.mark.asyncio
async def test_ctrl_c_and_empty_history_preserve_focus_and_reset_browse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        composer = pilot.app.query_one("#prompt-input", Composer)

        await pilot.press(*"draft")
        await pilot.pause()
        await pilot.press("up")
        await pilot.pause()
        assert composer.text == "draft"
        assert composer.cursor_location == (0, len("draft"))
        assert pilot.app.focused is composer

        pilot.app.runtime.record.tape.append_user("saved-msg")
        await pilot.press("up")
        await pilot.pause()
        assert composer.text == "saved-msg"
        assert composer._input_history.browsing is True

        await pilot.app.action_ctrl_c()
        await pilot.pause()
        assert composer.text == ""
        assert composer._input_history.browsing is False

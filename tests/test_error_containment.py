"""An unexpected error is reported; it never ends the app or loses a turn."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, ClassVar

import pytest
from textual.screen import ModalScreen

from sake.agent.loop import LoopStatus
from sake.agent.runtime import TapeEntryKind
from sake.app.build import build_app_runtime
from sake.app.tui import SakeApp
from sake.app.tui.turn_state import TurnState
from sake.app.tui.widgets import Composer
from sake.provider.exceptions import AuthError
from sake.session import FileTapeStore
from tests.test_inline_app_and_picker import FakeRenderer, make_app
from tests.test_tui import FakeProvider, _response


class NoSummaryProvider(FakeProvider):
    """Streams turns normally but rejects every compaction request."""

    async def create_chat_completion(self, *_args: Any, **_kwargs: Any) -> Any:
        raise AuthError("403 model is not ticked")


def _runtime(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: Any) -> Any:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    return build_app_runtime(
        tmp_path, store=FileTapeStore(tmp_path / "sessions"), provider=provider
    )


def _failures(runtime: Any) -> list[dict[str, Any]]:
    return [
        entry.payload["data"]
        for entry in runtime.session.tape.entries
        if entry.kind == TapeEntryKind.EVENT
        and entry.payload.get("type") == "compaction.failed"
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("trigger", ["idle", "preflight"])
async def test_failed_auto_compaction_keeps_the_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, trigger: str
) -> None:
    runtime = _runtime(
        tmp_path, monkeypatch, NoSummaryProvider([_response("done")] * 8)
    )
    for index in range(6):
        await runtime.submit_user(f"question {index}")
    if trigger == "idle":
        runtime.session.config.idle_compact_at_tokens = 1
    else:
        runtime.session.config.idle_compact_at_tokens = 0
        monkeypatch.setattr(runtime, "_context_window", lambda: 1)

    result = await runtime.submit_user("one more")

    assert result.status is LoopStatus.COMPLETED
    assert result.assistant_text == "done"
    assert [(f["trigger"], f["error_type"]) for f in _failures(runtime)] == [
        (trigger, "AuthError")
    ]
    assert not any(
        entry.kind == TapeEntryKind.COMPACTION for entry in runtime.session.tape.entries
    )


def _take_contained_error(app: SakeApp) -> Exception | None:
    """Return the recorded error and stop ``run_test`` from re-raising it."""
    error, app._exception = app._exception, None
    app._exception_event.clear()
    return error


@pytest.mark.asyncio
async def test_crashed_turn_becomes_a_failed_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _runtime(tmp_path, monkeypatch, FakeProvider([_response("done")]))
    app = SakeApp(runtime=runtime)
    async with app.run_test(size=(90, 24)) as pilot:
        await pilot.pause()
        submit_user = runtime.submit_user

        async def crash(*_args: Any, **_kwargs: Any) -> Any:
            raise AuthError("403 model is not ticked")

        monkeypatch.setattr(runtime, "submit_user", crash)
        app._run_turn("hello")
        await app.workers.wait_for_complete()
        await pilot.pause()

        machine = app._transcript.state_machine
        assert app.is_running
        assert machine.state is TurnState.FAILED
        assert "AuthError: 403" in machine.current_turn.failed_error
        spinner = app._active_spinner
        assert spinner is not None
        assert spinner._transient is True
        assert spinner._data.shinobi_state == "fail"

        monkeypatch.setattr(runtime, "submit_user", submit_user)
        app._run_turn("again")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert machine.state is TurnState.DONE
        assert app._active_spinner is None


@pytest.mark.asyncio
async def test_crashed_command_and_key_handler_leave_the_app_usable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _runtime(tmp_path, monkeypatch, FakeProvider([]))
    app = SakeApp(runtime=runtime)
    async with app.run_test(size=(90, 24)) as pilot:
        await pilot.pause()

        async def broken_command(_text: str) -> Any:
            raise RuntimeError("command [broke]")

        monkeypatch.setattr(app.router, "run", broken_command)
        app._run_turn("/status")
        await asyncio.wait_for(app._exception_event.wait(), timeout=5)
        assert "command [broke]" in str(_take_contained_error(app))

        composer = app.query_one("#prompt-input", Composer)
        composer.focus()
        original = Composer._on_key

        async def broken_key(_self: Composer, _event: Any) -> None:
            raise RuntimeError("key handler broke")

        monkeypatch.setattr(Composer, "_on_key", broken_key)
        app.simulate_key("x")
        await asyncio.wait_for(app._exception_event.wait(), timeout=5)
        assert "key handler broke" in str(_take_contained_error(app))

        monkeypatch.setattr(Composer, "_on_key", original)
        await pilot.press("o", "k")
        assert composer.text == "ok"
        assert app.is_running


class BrokenModal(ModalScreen[None]):
    BINDINGS: ClassVar[list[Any]] = [("escape", "dismiss", "Close")]

    def on_mount(self) -> None:
        raise RuntimeError("modal broke")


@pytest.mark.asyncio
async def test_modal_that_crashes_on_mount_can_still_be_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _runtime(tmp_path, monkeypatch, FakeProvider([]))
    app = SakeApp(runtime=runtime)
    async with app.run_test(size=(90, 24)) as pilot:
        await pilot.pause()
        await app.push_screen(BrokenModal())
        assert "modal broke" in str(_take_contained_error(app))

        await pilot.press("escape")
        await pilot.pause()
        assert len(app.screen_stack) == 1


@pytest.mark.asyncio
async def test_inline_loop_survives_a_crashed_submission(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    renderer = FakeRenderer()
    app = make_app(renderer=renderer)
    lines = iter(["boom", "/quit"])
    seen: list[str] = []

    async def read() -> str:
        return next(lines)

    async def handle(text: str) -> bool:
        seen.append(text)
        if text == "boom":
            raise AuthError("403 model is not ticked")
        return True

    monkeypatch.setattr(app, "_read", read)
    monkeypatch.setattr(app, "handle_submission", handle)
    await app.run_async()

    assert seen == ["boom", "/quit"]
    assert renderer.last("print_error") == "AuthError: 403 model is not ticked"

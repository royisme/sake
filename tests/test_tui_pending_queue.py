"""Regression tests for B1: PendingQueueBar and EventBus steering.injected rendering."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest

from sake.agent.runtime.events import RuntimeEvent
from sake.app.build import build_app_runtime
from sake.app.tui import SakeApp, ui_sync
from sake.app.tui.live_sessions import switch_session
from sake.app.tui.pending_queue_bar import PendingQueueBar
from sake.app.tui.widgets import AssistantMessageView, MessageView
from sake.provider.types import (
    Choice,
    CompletionResponse,
    FinishReason,
    Message,
    MessageInput,
    Role,
    StreamEvent,
)
from sake.provider.types.provider_config import ProviderConfig
from sake.session import FileTapeStore


def _response(content: str) -> CompletionResponse:
    return CompletionResponse(
        choices=[
            Choice(
                finish_reason=FinishReason.STOP,
                message=Message(role=Role.ASSISTANT, content=content),
            )
        ]
    )


class _GatedProvider:
    def __init__(self, responses: list[str], gate: asyncio.Event) -> None:
        self.responses = list(responses)
        self.gate = gate
        self.started = asyncio.Event()
        self.calls = 0
        self.config = ProviderConfig()

    async def create_chat_completion(
        self,
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> CompletionResponse:
        return _response(self.responses.pop(0))

    async def stream_chat_completion(
        self,
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamEvent]:
        self.calls += 1
        if self.calls == 1:
            self.started.set()
            await self.gate.wait()
        reply = self.responses.pop(0)
        yield StreamEvent(type="text_start")
        yield StreamEvent(type="text", delta=reply)
        yield StreamEvent(type="done", response=_response(reply))

    def request_options(self, **_kwargs: Any) -> dict[str, Any]:
        return {}


def _build_app(
    tmp_path: Path,
    *,
    provider: Any = None,
    store: FileTapeStore | None = None,
    session_id: str | None = None,
) -> SakeApp:
    runtime = build_app_runtime(
        tmp_path,
        store=store or FileTapeStore(tmp_path / "sessions"),
        provider=provider,
        session_id=session_id,
    )
    return SakeApp(runtime=runtime)


def _user_messages(app: SakeApp) -> list[str]:
    return [v.text for v in app.query("MessageView.user") if isinstance(v, MessageView)]


def _role_tags(app: SakeApp) -> list[str]:
    return [str(w._Static__content) for w in app.query(".role-tag")]


@pytest.mark.asyncio
async def test_follow_up_mid_run_shows_pending_bar_and_renders_on_injection(
    tmp_path: Path,
) -> None:
    gate = asyncio.Event()
    provider = _GatedProvider(["first reply", "follow-up reply"], gate)
    app = _build_app(tmp_path, provider=provider)

    async with app.run_test(size=(100, 24)) as pilot:
        await pilot.pause()
        first = asyncio.create_task(app.controller._submit_user_turn("first prompt"))
        await provider.started.wait()
        await pilot.pause()

        await app.controller._submit_user_turn("follow-up prompt")
        await pilot.pause()

        bar = app.query_one("#pending-queue-bar", PendingQueueBar)
        assert bar.display is True
        assert [item.raw_text for item in bar.items] == ["follow-up prompt"]
        assert "follow-up prompt" not in _user_messages(app)

        gate.set()
        await asyncio.wait_for(first, timeout=5.0)
        await pilot.pause()

        assert app.runtime.session.bus.errors == []
        assert bar.display is False
        assert bar.items == ()
        assert _user_messages(app) == ["first prompt", "follow-up prompt"]
        assert [v.source for v in app.query(AssistantMessageView)] == [
            "first reply",
            "follow-up reply",
        ]
        assert "› you" in _role_tags(app)  # noqa: RUF001
        assert "› you · auto" not in _role_tags(app)  # noqa: RUF001


@pytest.mark.asyncio
async def test_steer_mid_run_shows_steer_tag_and_renders_on_injection(
    tmp_path: Path,
) -> None:
    gate = asyncio.Event()
    provider = _GatedProvider(["first reply", "steered reply"], gate)
    app = _build_app(tmp_path, provider=provider)

    async with app.run_test(size=(100, 24)) as pilot:
        await pilot.pause()
        assert app.turns is not None
        app.turns.steer_when_busy = True

        first = asyncio.create_task(app.controller._submit_user_turn("first prompt"))
        await provider.started.wait()
        await pilot.pause()

        await app.controller._submit_user_turn("steer now")
        await pilot.pause()

        bar = app.query_one("#pending-queue-bar", PendingQueueBar)
        assert bar.display is True
        assert bar.items[0].mode == "steer"
        assert "steer: steer now" in str(bar.render())

        gate.set()
        await asyncio.wait_for(first, timeout=5.0)
        await pilot.pause()

        assert app.runtime.session.bus.errors == []
        assert bar.display is False
        assert _user_messages(app) == ["first prompt", "steer now"]
        assert [v.source for v in app.query(AssistantMessageView)] == [
            "first reply",
            "steered reply",
        ]


@pytest.mark.asyncio
async def test_pre_stop_nudge_does_not_pop_pending_user_item_and_marks_auto(
    tmp_path: Path,
) -> None:
    app = _build_app(tmp_path)

    async with app.run_test(size=(100, 24)) as pilot:
        await pilot.pause()
        dock = app.controller._dock()
        app.runtime.follow_up("user queued msg")
        dock.sync_pending_from_runtime(app.runtime)
        bar = dock.pending_queue
        assert bar.display is True

        app.runtime.record.tape.append_user("incomplete task nudge")
        await app.runtime.session.bus.emit(
            RuntimeEvent(
                type="steering.injected",
                data={"turn": 2, "count": 1, "source": "pre_stop"},
            )
        )
        await pilot.pause()

        assert app.runtime.session.bus.errors == []
        assert bar.display is True
        assert [item.raw_text for item in bar.items] == ["user queued msg"]
        assert _user_messages(app) == ["incomplete task nudge"]
        assert "› you · auto" in _role_tags(app)  # noqa: RUF001


@pytest.mark.asyncio
async def test_external_enqueue_syncs_pending_bar_and_non_pre_stop_omits_auto_badge(
    tmp_path: Path,
) -> None:
    app = _build_app(tmp_path)

    async with app.run_test(size=(100, 24)) as pilot:
        await pilot.pause()
        dock = app.controller._dock()
        bar = dock.pending_queue
        assert bar.display is False

        app.runtime.follow_up("queued from another frontend")
        app.runtime.record.tape.append_user("steered from another frontend")
        await app.runtime.session.bus.emit(
            RuntimeEvent(
                type="steering.injected",
                data={"turn": 2, "count": 1, "source": "steering"},
            )
        )
        await pilot.pause()

        assert app.runtime.session.bus.errors == []
        assert bar.display is True
        assert [item.raw_text for item in bar.items] == ["queued from another frontend"]
        assert _user_messages(app) == ["steered from another frontend"]
        assert "› you" in _role_tags(app)  # noqa: RUF001
        assert "› you · auto" not in _role_tags(app)  # noqa: RUF001


@pytest.mark.asyncio
async def test_abort_turn_preserves_pending_queue_bar(
    tmp_path: Path,
) -> None:
    gate = asyncio.Event()
    provider = _GatedProvider(["never finished"], gate)
    app = _build_app(tmp_path, provider=provider)

    async with app.run_test(size=(100, 24)) as pilot:
        await pilot.pause()
        first = asyncio.create_task(app.controller._submit_user_turn("first prompt"))
        await provider.started.wait()
        await pilot.pause()

        await app.controller._submit_user_turn("keep after cancel")
        await pilot.pause()

        await app.controller._abort_turn()
        await asyncio.wait_for(first, timeout=5.0)
        await pilot.pause()

        bar = app.query_one("#pending-queue-bar", PendingQueueBar)
        assert bar.display is True
        assert [item.raw_text for item in bar.items] == ["keep after cancel"]


@pytest.mark.asyncio
async def test_switch_session_unbinds_old_event_bus_listener(
    tmp_path: Path,
) -> None:
    store = FileTapeStore(tmp_path / "sessions")
    first = store.create(cwd=tmp_path, title="first")
    second = store.create(cwd=tmp_path, title="second")
    app = _build_app(tmp_path, store=store, session_id=first.meta.id)

    async with app.run_test(size=(100, 24)) as pilot:
        await pilot.pause()
        old_runtime = app.runtime
        assert old_runtime is not None

        await switch_session(app.controller, second.meta.id)
        await pilot.pause()

        old_runtime.record.tape.append_user("stale session injection")
        await old_runtime.session.bus.emit(
            RuntimeEvent(type="steering.injected", data={"turn": 2, "count": 1})
        )
        await pilot.pause()

        assert old_runtime.session.bus.errors == []
        assert "stale session injection" not in _user_messages(app)

        app.runtime.record.tape.append_user("active session injection")
        await app.runtime.session.bus.emit(
            RuntimeEvent(type="steering.injected", data={"turn": 2, "count": 1})
        )
        await pilot.pause()

        assert app.runtime.session.bus.errors == []
        assert _user_messages(app) == ["active session injection"]


@pytest.mark.asyncio
async def test_reload_rebinds_tui_bus_for_steering_injected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    app = _build_app(tmp_path)

    async with app.run_test(size=(100, 24)) as pilot:
        await pilot.pause()
        old_bus = app.runtime.session.bus

        await app.submit_text("/reload")
        await pilot.pause()

        new_bus = app.runtime.session.bus
        assert new_bus is not old_bus
        assert (
            app.runtime.session.stream_sinks.count(app.controller._on_stream_event) == 1
        )
        assert (
            app.runtime.session.tool_event_sinks.count(app.controller._on_tool_event)
            == 1
        )

        app.runtime.record.tape.append_user("stale bus injection")
        await old_bus.emit(
            RuntimeEvent(type="steering.injected", data={"turn": 2, "count": 1})
        )
        await pilot.pause()
        assert "stale bus injection" not in _user_messages(app)

        dock = app.controller._dock()
        app.runtime.follow_up("queued after reload")
        dock.sync_pending_from_runtime(app.runtime)
        bar = dock.pending_queue
        assert bar.display is True

        app.runtime.follow_up_queue.clear()
        app.runtime.record.tape.append_user("queued after reload")
        await new_bus.emit(
            RuntimeEvent(
                type="steering.injected",
                data={"turn": 2, "count": 1, "source": "follow_up"},
            )
        )
        await pilot.pause()

        assert new_bus.errors == []
        assert bar.display is False
        assert bar.items == ()
        assert "queued after reload" in _user_messages(app)


@pytest.mark.asyncio
async def test_replace_record_rebinds_tui_bus_for_steering_injected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    store = FileTapeStore(tmp_path / "sessions")
    app = _build_app(tmp_path, store=store)

    async with app.run_test(size=(100, 24)) as pilot:
        await pilot.pause()
        old_bus = app.runtime.session.bus

        replacement = store.create(cwd=tmp_path, title="rewound")
        app.runtime.replace_record(replacement)
        ui_sync.sync_chrome(app.controller)
        await pilot.pause()

        new_bus = app.runtime.session.bus
        assert new_bus is not old_bus
        assert (
            app.runtime.session.stream_sinks.count(app.controller._on_stream_event) == 1
        )
        assert (
            app.runtime.session.tool_event_sinks.count(app.controller._on_tool_event)
            == 1
        )

        old_bus.errors.clear()
        await old_bus.emit(
            RuntimeEvent(type="steering.injected", data={"turn": 2, "count": 1})
        )
        await pilot.pause()
        assert _user_messages(app) == []

        dock = app.controller._dock()
        app.runtime.follow_up("queued after replace")
        dock.sync_pending_from_runtime(app.runtime)
        bar = dock.pending_queue
        assert bar.display is True

        app.runtime.follow_up_queue.clear()
        app.runtime.record.tape.append_user("queued after replace")
        await new_bus.emit(
            RuntimeEvent(
                type="steering.injected",
                data={"turn": 2, "count": 1, "source": "steering"},
            )
        )
        await pilot.pause()

        assert new_bus.errors == []
        assert bar.display is False
        assert bar.items == ()
        assert _user_messages(app) == ["queued after replace"]

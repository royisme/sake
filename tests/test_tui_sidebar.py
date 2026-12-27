"""Right sidebar (#sidebar / #run-summary) visibility rules."""

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest

from sake.app.build import build_app_runtime
from sake.app.tui import SakeApp
from sake.app.tui.blocks import TaskTree
from sake.app.tui.views.sidebar.task import run_summary_wanted
from sake.host import HostRunSnapshot, HostRunStatus, HostTurnResult
from sake.provider.types import (
    Choice,
    CompletionResponse,
    Message,
    MessageInput,
    Role,
    StreamEvent,
)
from sake.provider.types.provider_config import ProviderConfig
from sake.session import FileTapeStore

WIDE = (100, 40)
NARROW = (60, 30)


class EchoProvider:
    def __init__(self) -> None:
        self.config = ProviderConfig()

    async def create_chat_completion(
        self,
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> CompletionResponse:
        return _response()

    async def stream_chat_completion(
        self,
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamEvent]:
        yield StreamEvent(type="text", delta="done")
        yield StreamEvent(type="done", response=_response())

    def request_options(self, **_kwargs: Any) -> dict[str, Any]:
        return {}


def _response() -> CompletionResponse:
    return CompletionResponse(
        choices=[
            Choice(
                finish_reason="stop",
                message=Message(role=Role.ASSISTANT, content="done"),
            ),
        ],
    )


def _snapshot(status: HostRunStatus, **fields: Any) -> HostRunSnapshot:
    return HostRunSnapshot(session_id="s1", status=status, **fields)


def _sidebar(app: SakeApp) -> tuple[bool, bool]:
    return (app.query_one("#sidebar").display, app.query_one("#run-summary").display)


@pytest.mark.parametrize(
    ("snapshot", "wanted"),
    [
        (
            _snapshot(
                HostRunStatus.RUNNING, reason="user_submission", cycle=1, max_cycles=1
            ),
            False,
        ),
        (_snapshot(HostRunStatus.RUNNING), False),
        (_snapshot(HostRunStatus.RUNNING, reason=""), False),
        (_snapshot(HostRunStatus.RUNNING, cycle=2, max_cycles=6), True),
        (_snapshot(HostRunStatus.RUNNING, queue_depth=1), True),
        (_snapshot(HostRunStatus.RUNNING, current_task_id="T3"), True),
        (_snapshot(HostRunStatus.RUNNING, reason="swarm_wake"), True),
        (_snapshot(HostRunStatus.RUNNING, reason="goal_cycle", max_cycles=6), True),
        (_snapshot(HostRunStatus.IDLE), False),
        (_snapshot(HostRunStatus.COMPLETED, reason="normal_completion"), False),
        *[
            (_snapshot(status, reason="user_submission"), True)
            for status in (
                HostRunStatus.PAUSED,
                HostRunStatus.WAITING,
                HostRunStatus.FAILED,
                HostRunStatus.CANCELLED,
            )
        ],
    ],
)
def test_run_summary_wanted_only_for_supervised_runs(
    snapshot: HostRunSnapshot,
    wanted: bool,
) -> None:
    assert run_summary_wanted(snapshot) is wanted


@pytest.mark.asyncio
async def test_single_turn_chat_keeps_sidebar_hidden_during_and_after_turn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=EchoProvider(),
    )
    app = SakeApp(runtime=runtime)

    async with app.run_test(size=WIDE) as pilot:
        await pilot.pause()
        app = pilot.app
        seen: list[tuple[HostRunSnapshot, tuple[bool, bool]]] = []
        refresh = app.controller._refresh_task_tree

        def record() -> None:
            refresh()
            sid = app.active_session_id
            assert sid is not None
            seen.append((app.host.snapshot(sid), _sidebar(app)))

        monkeypatch.setattr(app.controller, "_refresh_task_tree", record)

        await app.submit_text("hi")

        assert len(seen) == 1
        assert seen[-1][0].status is HostRunStatus.COMPLETED
        assert all(shown == (False, False) for _, shown in seen)
        assert _sidebar(app) == (False, False)


@pytest.mark.asyncio
async def test_paused_run_summary_waits_for_user_to_open_sidebar(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=EchoProvider(),
    )
    app = SakeApp(runtime=runtime)

    async with app.run_test(size=WIDE) as pilot:
        await pilot.pause()
        app = pilot.app
        sid = app.active_session_id
        assert sid is not None
        started = asyncio.Event()

        async def block(_ctx: object) -> HostTurnResult:
            started.set()
            await asyncio.Event().wait()
            raise AssertionError("unreachable")

        await app.host.submit(sid, "work", on_turn=block)
        await started.wait()
        app._refresh_task_tree()
        assert _sidebar(app) == (False, False)

        await app.submit_text("/run pause")
        assert app.host.snapshot(sid).status is HostRunStatus.PAUSED
        assert _sidebar(app) == (False, True)
        assert "paused" in str(app.query_one("#run-summary").content)

        await pilot.press("f2")
        await pilot.pause()
        assert _sidebar(app) == (True, True)

        await app.submit_text("/run cancel")
        assert app.host.snapshot(sid).status is HostRunStatus.CANCELLED
        assert _sidebar(app) == (True, True)

        await app.submit_text("hi")
        assert app.host.snapshot(sid).status is HostRunStatus.COMPLETED
        assert _sidebar(app) == (True, False)


@pytest.mark.asyncio
async def test_task_tree_sidebar_opens_on_demand_at_any_width(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    app = SakeApp(runtime=runtime)

    async with app.run_test(size=WIDE) as pilot:
        await pilot.app.submit_text("/task add wire the feature")
        await pilot.pause()
        tree = pilot.app.query_one("#task-tree", TaskTree)
        assert "wire the feature" in tree._build_text()
        sidebar = pilot.app.query_one("#sidebar")
        assert sidebar.display is False

        await pilot.press("f2")
        await pilot.pause()
        assert sidebar.display is True

        await pilot.resize_terminal(*NARROW)
        await pilot.pause()
        assert sidebar.display is True

        await pilot.resize_terminal(*WIDE)
        await pilot.pause()
        assert sidebar.display is True

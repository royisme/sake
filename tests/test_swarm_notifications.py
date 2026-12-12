"""Neutral async SwarmNotification delivery: one push, no leaks, no stale UI.

Black-box only: ``SwarmService.notifier`` / ``NotificationHub``, the board,
``SwarmService.inspect_readonly``, and the TUI's observable transcript. Waits
are event-driven and bounded by ``_within``.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import suppress
from pathlib import Path
from typing import Any

import pytest

from sake.agent.loop import LoopConfig
from sake.agent.loop.types import RetryConfig
from sake.app.build import build_app_runtime
from sake.app.swarm_builder import swarm_dir
from sake.app.tui.app import SakeApp
from sake.app.tui.widgets import MessageView
from sake.host import AgentHost, HostConfig
from sake.provider.types import (
    ChatCompletionMessageToolCall,
    Choice,
    CompletionResponse,
    FinishReason,
    Function,
    Message,
    Role,
    StreamEvent,
)
from sake.provider.types.provider_config import ProviderConfig
from sake.session import FileTapeStore
from sake.swarm.notifications import (
    NotificationKind,
    SwarmNotification,
    SwarmNotifier,
)
from sake.swarm.service import SwarmService

TIMEOUT = 5.0
SECRET = "sk-QA-SECRET-ARGV"


async def _within(coro: Any, timeout: float = TIMEOUT) -> Any:
    """Liveness guard: a delivery hang is a failure, never a wait."""
    return await asyncio.wait_for(coro, timeout)


@pytest.fixture(autouse=True)
def _isolate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))


class NoteSink:
    """Collects notifications and signals the count it was asked to expect."""

    def __init__(self) -> None:
        self.notes: list[SwarmNotification] = []
        self._expected: dict[int, asyncio.Event] = {}

    def expect(self, count: int) -> asyncio.Event:
        event = asyncio.Event()
        if len(self.notes) >= count:
            event.set()
        else:
            self._expected[count] = event
        return event

    async def __call__(self, notification: SwarmNotification) -> None:
        self.notes.append(notification)
        for count, event in list(self._expected.items()):
            if len(self.notes) >= count:
                event.set()
                del self._expected[count]

    def kinds(self) -> list[str]:
        return [note.kind for note in self.notes]


def _text_response(text: str = "done") -> CompletionResponse:
    return CompletionResponse(
        choices=[
            Choice(
                finish_reason=FinishReason.STOP,
                message=Message(role=Role.ASSISTANT, content=text),
            )
        ]
    )


def _tool_response(*calls: ChatCompletionMessageToolCall) -> CompletionResponse:
    return CompletionResponse(
        choices=[
            Choice(
                finish_reason=FinishReason.TOOL_CALLS,
                message=Message(
                    role=Role.ASSISTANT, content="", tool_calls=list(calls)
                ),
            )
        ]
    )


class WorkerProvider:
    """Scripted per-turn answers; an optional gate holds the worker's turn."""

    def __init__(
        self, responses: list[CompletionResponse], gate: asyncio.Event
    ) -> None:
        self.config = ProviderConfig()
        self.responses = list(responses)
        self.gate = gate
        self.started = asyncio.Event()

    def request_options(self, **_kwargs: Any) -> dict[str, Any]:
        return {}

    async def create_chat_completion(
        self, _messages: Any, model: str | None = None, **kwargs: Any
    ) -> CompletionResponse:
        return self.responses.pop(0)

    async def stream_chat_completion(
        self, _messages: Any, model: str | None = None, **kwargs: Any
    ) -> AsyncIterator[StreamEvent]:
        self.started.set()
        await self.gate.wait()
        yield StreamEvent(type="text", delta="")
        yield StreamEvent(type="done", response=self.responses.pop(0))


def _factory(workspace: Path, **kwargs: Any) -> Any:
    session = build_app_runtime(workspace, **kwargs)
    session.loop_config = LoopConfig(
        max_steps=4, stream=False, provider_retry=RetryConfig(max_attempts=1)
    )
    return session


class Env:
    """A real host + persisted swarm whose workers run scripted turns."""

    def __init__(self, root: Path, host: AgentHost, service: SwarmService) -> None:
        self.root = root
        self.host = host
        self.service = service

    async def add(self, name: str, brief: str = "do it") -> Any:
        return await _within(self.service.add(name, brief))

    async def close(self) -> None:
        with suppress(Exception):
            await _within(self.service.stop())
        with suppress(Exception):
            await _within(self.host.stop())


async def _env(
    root: Path,
    *,
    responses: list[CompletionResponse] | None = None,
    gate: asyncio.Event | None = None,
    persisted: bool = True,
    owner_sid: str = "c-qa",
) -> tuple[Env, WorkerProvider]:
    gate = gate if gate is not None else asyncio.Event()
    provider = WorkerProvider(responses or [_text_response()], gate)
    host = AgentHost(
        workspace=root,
        store=FileTapeStore(root / "sessions"),
        session_factory=_factory,
        provider=provider,
        config=HostConfig(max_active_runs=1),
    )
    await _within(host.start())
    host.open_session(owner_sid)
    service = SwarmService(
        host,
        swarm_id=owner_sid,
        coordinator_sid=owner_sid,
        swarm_dir=swarm_dir(root, owner_sid) if persisted else None,
    )
    if persisted:
        await _within(service.start())
    host.services.append(service)
    return Env(root, host, service), provider


# --- exactly-once async delivery ------------------------------------------


@pytest.mark.asyncio
async def test_worker_finish_after_inbound_returns_emits_one_notification(
    tmp_path: Path,
) -> None:
    gate = asyncio.Event()
    env, _provider = await _env(tmp_path, gate=gate)
    sink = NoteSink()
    unsubscribe = env.service.notifier.subscribe(sink)
    try:
        added = sink.expect(1)
        member = await env.add("w1")
        assert member.name == "w1"
        await _within(added.wait())
        assert [note.kind for note in sink.notes] == [
            NotificationKind.MEMBER_ADDED.value
        ], "member_added must be pushed without waiting for the worker"

        finished = sink.expect(2)
        gate.set()
        await _within(finished.wait())
        await _within(env.service.join())

        assert sink.kinds() == [
            NotificationKind.MEMBER_ADDED.value,
            NotificationKind.WORKER_FINISHED.value,
        ]
        notice = sink.notes[-1]
        assert (notice.swarm_id, notice.owner_sid) == ("c-qa", "c-qa")
        assert notice.member_sid == member.session_id
        assert notice.member_name == "w1"
        assert notice.seq > sink.notes[0].seq, "seq must be monotonic"
        assert "w1" in notice.summary
    finally:
        unsubscribe()
        gate.set()
        await env.close()


@pytest.mark.asyncio
async def test_notification_replay_is_deduped() -> None:
    notifier = SwarmNotifier("sw", "c-qa")
    sink = NoteSink()
    unsubscribe = notifier.subscribe(sink)
    original = SwarmNotification(
        swarm_id="sw",
        owner_sid="c-qa",
        member_sid="w1-sid",
        seq=1,
        kind=NotificationKind.MEMBER_ADDED.value,
        summary="worker w1 added",
        member_name="w1",
    )
    delivered = notifier.hub.emit(original)
    try:
        assert delivered is True
        await _within(notifier.join())
        replay = SwarmNotification(
            swarm_id="sw",
            owner_sid="c-qa",
            member_sid="w1-sid",
            seq=1,
            kind=NotificationKind.MEMBER_ADDED.value,
            summary="worker w1 added",
            member_name="w1",
        )
        assert replay.dedup_key == original.dedup_key
        assert notifier.hub.emit(replay) is False, "replay was delivered twice"
        await _within(notifier.join())
        assert len(sink.notes) == 1
    finally:
        unsubscribe()
        await notifier.close()


@pytest.mark.asyncio
async def test_bystander_owner_receives_zero_notifications(tmp_path: Path) -> None:
    gate = asyncio.Event()
    owner_env, owner_provider = await _env(
        tmp_path / "owner", gate=gate, owner_sid="c-owner"
    )
    bystander_env, _ = await _env(
        tmp_path / "bystander", gate=asyncio.Event(), owner_sid="c-bystander"
    )
    owner_sink, bystander_sink = NoteSink(), NoteSink()
    unsub_owner = owner_env.service.notifier.subscribe(owner_sink)
    unsub_bystander = bystander_env.service.notifier.subscribe(bystander_sink)
    try:
        added = owner_sink.expect(1)
        await owner_env.add("w1")
        await _within(added.wait())

        assert owner_sink.notes, "owner got no notification"
        assert bystander_sink.notes == [], "bystander chat received a private summary"
    finally:
        unsub_owner()
        unsub_bystander()
        gate.set()
        owner_provider.gate.set()
        await owner_env.close()
        await bystander_env.close()


# --- privacy: no tokens or raw tool arguments outside the worker tape ------


@pytest.mark.asyncio
async def test_notification_and_board_carry_no_private_tool_arguments(
    tmp_path: Path,
) -> None:
    secret_path = f"{SECRET}.txt"
    (tmp_path / secret_path).write_text("classified\n", encoding="utf-8")
    gate = asyncio.Event()
    gate.set()
    read_call = ChatCompletionMessageToolCall(
        id="call_secret",
        type="function",
        function=Function(name="read", arguments=f'{{"path": "{secret_path}"}}'),
    )
    env, _ = await _env(
        tmp_path,
        responses=[_tool_response(read_call), _text_response("read it")],
        gate=gate,
    )
    sink = NoteSink()
    unsubscribe = env.service.notifier.subscribe(sink)
    try:
        finished = sink.expect(2)
        member = await env.add("w1")
        await _within(finished.wait())
        await _within(env.service.join())

        board_text = "\n".join(message.text for message in env.service.board.messages)
        summaries = "\n".join(note.summary for note in sink.notes)
        assert SECRET not in board_text, "tool arguments leaked onto the public board"
        assert SECRET not in summaries, "tool arguments leaked into notifications"

        tape = env.host.open_session(member.session_id).record.tape.lineage()
        tape_text = "".join(entry.model_dump_json() for entry in tape)
        assert SECRET in tape_text, "raw arguments must stay on the worker tape"
        assert "classified" in tape_text
    finally:
        unsubscribe()
        gate.set()
        await env.close()


# --- reconnect consistency -------------------------------------------------


@pytest.mark.asyncio
async def test_board_and_notifications_agree_after_reconnect(tmp_path: Path) -> None:
    gate = asyncio.Event()
    env, _ = await _env(tmp_path, gate=gate)
    sink = NoteSink()
    unsubscribe = env.service.notifier.subscribe(sink)
    try:
        finished = sink.expect(2)
        await env.add("w1", "summarize the release")
        gate.set()
        await _within(finished.wait())
        await _within(env.service.join())

        before = env.service.board.messages
        directory = swarm_dir(tmp_path, "c-qa")
        snapshot = SwarmService.inspect_readonly(directory)
        assert [(m.seq, m.sender, m.text) for m in snapshot.messages] == [
            (m.seq, m.sender, m.text) for m in before
        ]
        final_seq = max(m.seq for m in before)
        assert sink.notes[-1].seq >= 1
        assert final_seq >= 1, "board must persist the delivered turn"

        await _within(env.service.stop())
        after = SwarmService.inspect_readonly(directory)
        assert [(m.seq, m.sender, m.text) for m in after.messages] == [
            (m.seq, m.sender, m.text) for m in before
        ]
        assert {m.name: m.state for m in after.members} == {
            m.name: m.state for m in snapshot.members
        }
    finally:
        unsubscribe()
        gate.set()
        await env.close()


# --- shutdown and frontend lifecycle -------------------------------------


@pytest.mark.asyncio
async def test_stop_cancels_inflight_notification_delivery(tmp_path: Path) -> None:
    env, _ = await _env(tmp_path, persisted=False)
    started = asyncio.Event()

    async def slow_sink(_notification: SwarmNotification) -> None:
        started.set()
        await asyncio.Event().wait()

    unsubscribe = env.service.notifier.subscribe(slow_sink)
    try:
        assert env.service.notifier.hub.emit(
            SwarmNotification(
                swarm_id="c-qa",
                owner_sid="c-qa",
                member_sid="w1-sid",
                seq=1,
                kind=NotificationKind.MEMBER_ADDED.value,
                summary="worker w1 added",
                member_name="w1",
            )
        )
        await _within(started.wait())

        await _within(env.service.stop())
        assert env.service.notifier.hub.closed is True
        assert (
            env.service.notifier.hub.emit(
                SwarmNotification(
                    swarm_id="c-qa",
                    owner_sid="c-qa",
                    member_sid="w2-sid",
                    seq=2,
                    kind=NotificationKind.MEMBER_KILLED.value,
                    summary="late",
                    member_name="w2",
                )
            )
            is False
        )
    finally:
        unsubscribe()
        await env.close()


@pytest.mark.asyncio
async def test_tui_owner_view_shows_summary_and_survives_a_new_app(
    tmp_path: Path,
) -> None:
    env, _ = await _env(tmp_path, persisted=False)
    first = SakeApp(runtime=env.host.open_session("c-qa"), host=env.host)
    try:
        async with first.run_test() as pilot:
            await pilot.pause()
            assert env.service.notifier.hub.emit(_member_added("w1", seq=1))
            await _within(env.service.notifier.join())
            await pilot.pause()
            visible = [view.text for view in pilot.app.query(MessageView)]
            assert any("worker w1 added" in text for text in visible)

        assert env.service.notifier.hub.emit(_member_added("w2", seq=2))
        await _within(env.service.notifier.join())

        second = SakeApp(runtime=env.host.open_session("c-qa"), host=env.host)
        async with second.run_test() as pilot:
            await pilot.pause()
            assert env.service.notifier.hub.emit(_member_added("w3", seq=3))
            await _within(env.service.notifier.join())
            await pilot.pause()
            visible = [view.text for view in pilot.app.query(MessageView)]
            assert any("worker w3 added" in text for text in visible)
    finally:
        await env.close()


@pytest.mark.asyncio
async def test_closed_tui_app_is_not_targeted_by_later_notifications(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    env, _ = await _env(tmp_path, persisted=False)
    app = SakeApp(runtime=env.host.open_session("c-qa"), host=env.host)
    try:
        async with app.run_test() as pilot:
            await pilot.pause()

        caplog.set_level(logging.ERROR)
        assert env.service.notifier.hub.emit(_member_added("w9", seq=9))
        await _within(env.service.notifier.join())

        failures = [record for record in caplog.records if record.exc_info]
        assert failures == [], (
            "closed TUI app still received notifications: "
            f"{[record.getMessage() for record in failures]}"
        )
    finally:
        await env.close()


def _member_added(member: str, *, seq: int) -> SwarmNotification:
    return SwarmNotification(
        swarm_id="c-qa",
        owner_sid="c-qa",
        member_sid=f"{member}-sid",
        seq=seq,
        kind=NotificationKind.MEMBER_ADDED.value,
        summary=f"worker {member} added",
        member_name=member,
    )

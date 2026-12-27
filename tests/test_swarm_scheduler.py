"""Swarm serialized scheduler: parking state machine and wake arbitration."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from sake.agent.harness import AdmissionDecision, Goal
from sake.agent.loop import LoopConfig, LoopStatus
from sake.agent.loop.types import RetryConfig
from sake.agent.runtime.tape import TapeEntryKind
from sake.agent.tools import (
    ToolDefinition,
    ToolExecutionError,
    ToolOutput,
    ToolPermission,
    ToolSideEffect,
)
from sake.app.build import build_app_runtime
from sake.host import (
    AgentHost,
    HostConfig,
    HostRunStatus,
    HostTurnContext,
    HostTurnResult,
)
from sake.host.context import current_session_id
from sake.host.continuation import GOAL_CONTINUATION_PROMPT
from sake.host.state import HostReason
from sake.host.types import Source
from sake.provider.exceptions import LlmError
from sake.provider.types import (
    ChatCompletionMessageToolCall,
    Choice,
    CompletionResponse,
    FinishReason,
    Function,
    Message,
    Role,
)
from sake.provider.types.provider_config import ProviderConfig
from sake.session import FileTapeStore
from sake.swarm import MemberState, SwarmBoardError, SwarmLimitError, SwarmService

COORDINATOR = "coordinator-sid"


class Probe:
    """Ordered event log with awaitable signals (no polling, no sleeping)."""

    def __init__(self) -> None:
        self.events: list[str] = []
        self._signals: dict[str, asyncio.Event] = {}

    def record(self, name: str) -> None:
        self.events.append(name)
        self._signals.setdefault(name, asyncio.Event()).set()

    async def expect(self, name: str, timeout: float = 5.0) -> None:
        await asyncio.wait_for(
            self._signals.setdefault(name, asyncio.Event()).wait(), timeout
        )

    def index(self, name: str) -> int:
        return self.events.index(name)


class _Provider:
    """Scripted provider routed by the host session bound to the current task."""

    def __init__(self, probe: Probe) -> None:
        self.probe = probe
        self.config = ProviderConfig()
        self.scripts: dict[str, list[Any]] = {}
        self.gates: dict[str, asyncio.Event] = {}
        self.calls: dict[str, int] = {}
        self._service: SwarmService | None = None

    def bind(self, service: SwarmService) -> None:
        self._service = service

    def script(self, target: str, *items: Any) -> None:
        self.scripts[target] = list(items)

    def call_count(self, target: str) -> int:
        return self.calls.get(target, 0)

    def request_options(self, **_kwargs: Any) -> dict[str, Any]:
        return {}

    def _target(self, session_id: str | None) -> str:
        if session_id in self.scripts:
            return str(session_id)
        if self._service is not None and session_id is not None:
            for member in self._service.roster.members():
                if member.session_id == session_id and member.name in self.scripts:
                    return member.name
        return str(session_id)

    async def create_chat_completion(
        self,
        messages: Any,
        model: str | None = None,
        **kwargs: Any,
    ) -> CompletionResponse:
        target = self._target(current_session_id())
        self.calls[target] = self.calls.get(target, 0) + 1
        self.probe.record(f"{target}:call")
        gate = self.gates.get(target)
        if gate is not None:
            await gate.wait()
        items = self.scripts.get(target) or []
        assert items, f"no scripted provider response for {target!r}"
        item = items.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    async def stream_chat_completion(
        self,
        messages: Any,
        model: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[Any]:
        raise AssertionError("swarm scheduler tests run with stream=False")
        yield  # pragma: no cover


class _WaitArgs(BaseModel):
    since: int = 0
    mentions_only: bool = True


class _PostArgs(BaseModel):
    text: str = ""


class _EmptyArgs(BaseModel):
    pass


@dataclass
class _Tools:
    """Test-side adapters over the public ``SwarmService`` scheduling surface."""

    probe: Probe
    service: SwarmService | None = None
    hold: asyncio.Event = field(default_factory=asyncio.Event)
    holding: asyncio.Event = field(default_factory=asyncio.Event)

    def member(self) -> Any:
        session_id = current_session_id()
        assert self.service is not None
        for member in self.service.roster.members():
            if member.session_id == session_id:
                return member
        raise AssertionError(f"no swarm member for session {session_id!r}")

    async def park(self, args: _WaitArgs) -> ToolOutput:
        assert self.service is not None
        member = self.member()
        messages, terminate = await self.service.park_member(
            member.name, args.since, args.mentions_only
        )
        self.probe.record(f"{member.name}:{'park' if terminate else 'deliver'}")
        body = "\n".join(f"[#{m.seq}] {m.sender}: {m.text}" for m in messages)
        return ToolOutput(
            content=body or "Parking on board.",
            metadata={"seqs": [m.seq for m in messages]},
            terminate=terminate,
        )

    async def post(self, args: _PostArgs) -> ToolOutput:
        assert self.service is not None
        member = self.member()
        message = await self.service.post(member.name, args.text)
        return ToolOutput(content=f"posted #{message.seq}")

    async def held(self, args: _EmptyArgs) -> ToolOutput:
        self.holding.set()
        await self.hold.wait()
        return ToolOutput(content="held")

    async def ok(self, args: _EmptyArgs) -> ToolOutput:
        return ToolOutput(content="ok")

    async def boom(self, args: _EmptyArgs) -> ToolOutput:
        raise ToolExecutionError("sibling failed")

    async def boom_fatal(self, args: _EmptyArgs) -> ToolOutput:
        raise ToolExecutionError("fatal sibling", fatal=True)

    def definitions(self) -> list[ToolDefinition]:
        specs = [
            ("swarm_wait", _WaitArgs, self.park, ToolSideEffect.READ),
            ("post_message", _PostArgs, self.post, ToolSideEffect.WRITE),
            ("hold", _EmptyArgs, self.held, ToolSideEffect.READ),
            ("noop_ok", _EmptyArgs, self.ok, ToolSideEffect.READ),
            ("boom_error", _EmptyArgs, self.boom, ToolSideEffect.READ),
            ("boom_fatal", _EmptyArgs, self.boom_fatal, ToolSideEffect.READ),
        ]
        return [
            ToolDefinition(
                name=name,
                description=name,
                input_model=model,
                handler=handler,
                side_effect=side_effect,
                permission=ToolPermission.READ_WORKSPACE,
            )
            for name, model, handler, side_effect in specs
        ]


@dataclass
class _Harness:
    host: AgentHost
    service: SwarmService
    provider: _Provider
    tools: _Tools

    @property
    def probe(self) -> Probe:
        return self.tools.probe

    async def close(self) -> None:
        self.tools.hold.set()
        for gate in self.provider.gates.values():
            gate.set()
        await self.service.stop()
        await self.host.stop()
        leftovers = [
            task
            for task in asyncio.all_tasks()
            if task.get_name().startswith(("swarm-wake-", "host-turn-"))
        ]
        assert not leftovers


@pytest.fixture(autouse=True)
def _config_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))


def _text(content: str = "done") -> CompletionResponse:
    return CompletionResponse(
        choices=[
            Choice(
                finish_reason=FinishReason.STOP,
                message=Message(role=Role.ASSISTANT, content=content),
            ),
        ],
    )


def _calls(*specs: tuple[str, str]) -> CompletionResponse:
    return CompletionResponse(
        choices=[
            Choice(
                finish_reason=FinishReason.TOOL_CALLS,
                message=Message(
                    role=Role.ASSISTANT,
                    content="",
                    tool_calls=[
                        ChatCompletionMessageToolCall(
                            id=f"call-{name}-{index}",
                            type="function",
                            function=Function(name=name, arguments=arguments),
                        )
                        for index, (name, arguments) in enumerate(specs)
                    ],
                ),
            ),
        ],
    )


def _ping() -> CompletionResponse:
    return _calls(
        ("post_message", json.dumps({"text": "@all ping"})),
        ("swarm_wait", "{}"),
    )


async def _build(
    tmp_path: Path,
    *,
    steps: int = 6,
    max_workers: int = 8,
    max_auto_wakes: int = 8,
    max_goal_cycles: int = 6,
) -> _Harness:
    probe = Probe()
    provider = _Provider(probe)
    tools = _Tools(probe)
    store = FileTapeStore(tmp_path / "sessions")

    def factory(workspace: Path, **kwargs: Any) -> Any:
        session = build_app_runtime(workspace, trusted=True, **kwargs)
        for definition in tools.definitions():
            session.session.tools.register(definition)
        session.loop_config = LoopConfig(
            max_steps=steps,
            stream=False,
            provider_retry=RetryConfig(max_attempts=1),
        )
        return session

    host = AgentHost(
        workspace=tmp_path,
        store=store,
        session_factory=factory,
        config=HostConfig(max_active_runs=1, max_goal_cycles=max_goal_cycles),
        provider=provider,
    )
    await host.start()
    service = SwarmService(
        host,
        swarm_id="swarm-1",
        coordinator_sid=COORDINATOR,
        max_workers_per_swarm=max_workers,
        max_auto_wakes_per_turn=max_auto_wakes,
    )
    tools.service = service
    provider.bind(service)
    return _Harness(host, service, provider, tools)


def _session(harness: _Harness, session_id: str) -> Any:
    return harness.host.open_session(session_id)


def _state_events(harness: _Harness, session_id: str) -> list[tuple[str, str]]:
    return [
        (entry.payload["data"]["status"], entry.payload["data"]["reason"])
        for entry in _session(harness, session_id).record.tape.entries
        if entry.kind_value == TapeEntryKind.EVENT.value
        and entry.payload.get("type") == "host.run_state"
    ]


def _user_texts(harness: _Harness, session_id: str) -> list[str]:
    return [
        entry.payload["content"]
        for entry in _session(harness, session_id).record.tape.entries
        if entry.kind_value == TapeEntryKind.USER.value
    ]


def _tool_results(harness: _Harness, session_id: str) -> list[dict[str, Any]]:
    return [
        entry.payload
        for entry in _session(harness, session_id).record.tape.entries
        if entry.kind_value == TapeEntryKind.TOOL_RESULT.value
    ]


def _add_member(harness: _Harness, name: str, session_id: str) -> None:
    harness.host.open_session(session_id)
    harness.service.roster.add(name, session_id)


async def _submit(
    harness: _Harness,
    session_id: str,
    text: str,
    *,
    source: Source = Source.USER,
) -> Any:
    async def on_turn(ctx: HostTurnContext) -> HostTurnResult | None:
        if ctx.decision is not AdmissionDecision.PROCESS:
            return None
        return HostTurnResult(
            loop_result=await _session(harness, session_id).submit_user(text)
        )

    return await harness.host.submit(session_id, text, on_turn=on_turn, source=source)


async def _settle(harness: _Harness, timeout: float = 5.0) -> None:
    """Await every wake task, including chains spawned while waiting."""
    async with asyncio.timeout(timeout):
        while True:
            await harness.service.join()
            waking = [
                task
                for task in asyncio.all_tasks()
                if task.get_name().startswith("swarm-wake-")
            ]
            if not waking:
                return
            await asyncio.wait(waking)


async def test_message_before_wait_delivers_without_restarting(tmp_path: Path) -> None:
    harness = await _build(tmp_path)
    try:
        member = await harness.service.add("backend", "brief")
        harness.provider.script(
            "backend", _calls(("swarm_wait", '{"since": 2}')), _text()
        )
        gate = asyncio.Event()
        harness.provider.gates["backend"] = gate
        await harness.service.post("coordinator", "@backend start")
        await harness.probe.expect("backend:call")
        await harness.service.post("coordinator", "@backend early")
        del harness.provider.gates["backend"]
        gate.set()
        await _settle(harness, 5)

        assert harness.service.roster.member_state("backend") is MemberState.STOPPED
        assert harness.service.roster.require("backend").stop_reason == "natural_return"
        assert harness.provider.call_count("backend") == 2
        running = [
            event
            for event in _state_events(harness, member.session_id)
            if event[0] == HostRunStatus.RUNNING.value
        ]
        assert running == [(HostRunStatus.RUNNING.value, HostReason.SWARM_WAKE.value)]
        parks = [
            result
            for result in _tool_results(harness, member.session_id)
            if result["tool_name"] == "swarm_wait"
        ]
        assert parks[0]["terminate"] is False
        assert "[#3] coordinator: @backend early" in parks[0]["content"]
    finally:
        await harness.close()


async def test_message_during_parking_starts_exactly_one_new_process(
    tmp_path: Path,
) -> None:
    harness = await _build(tmp_path)
    try:
        harness.provider.script(
            "backend",
            _calls(("swarm_wait", '{"since": 1}'), ("hold", "{}")),
            _calls(("swarm_wait", '{"since": 2}')),
        )
        member = await harness.service.add("backend", "brief")
        await harness.probe.expect("backend:park")
        assert harness.service.roster.member_state("backend") is MemberState.PARKING

        mid = await harness.service.post("coordinator", "@backend mid")
        assert harness.provider.call_count("backend") == 1
        assert harness.service.roster.require("backend").pending_seqs == [mid.seq]

        harness.tools.hold.set()
        await _settle(harness, 5)

        assert harness.provider.call_count("backend") == 2
        assert harness.service.roster.member_state("backend") is MemberState.WAITING
        running = [
            event
            for event in _state_events(harness, member.session_id)
            if event[0] == HostRunStatus.RUNNING.value
        ]
        assert len(running) == 2
        texts = _user_texts(harness, member.session_id)
        assert sum(text.count(f"[#{mid.seq}]") for text in texts) == 1
    finally:
        await harness.close()


async def test_parked_member_releases_capacity_and_makes_no_idle_calls(
    tmp_path: Path,
) -> None:
    harness = await _build(tmp_path)
    try:
        harness.provider.script(
            "backend",
            _calls(("swarm_wait", '{"since": 1}')),
            _calls(("swarm_wait", '{"since": 2}')),
        )
        harness.provider.script(COORDINATOR, _text("main turn"))
        await harness.service.add("backend", "brief")
        await _settle(harness, 5)
        assert harness.service.roster.member_state("backend") is MemberState.WAITING
        parked_calls = harness.provider.call_count("backend")

        async with asyncio.timeout(5):
            submission = await _submit(harness, COORDINATOR, "hello")
            assert await submission.wait() is not None
        assert harness.probe.index("backend:park") < harness.probe.index(
            f"{COORDINATOR}:call"
        )

        await harness.service.post("coordinator", "@backend again")
        await _settle(harness, 5)
        assert harness.provider.call_count("backend") == parked_calls + 1
        assert harness.provider.call_count(COORDINATOR) == 1
        assert harness.service.roster.member_state("backend") is MemberState.WAITING
    finally:
        await harness.close()


@pytest.mark.parametrize(
    ("mode", "expected_reason", "host_status", "host_reason"),
    [
        ("fatal", "error", HostRunStatus.FAILED, HostReason.TOOL_ERROR),
        ("error", "tool_error", HostRunStatus.COMPLETED, HostReason.NORMAL_COMPLETION),
        (
            "natural",
            "natural_return",
            HostRunStatus.COMPLETED,
            HostReason.NORMAL_COMPLETION,
        ),
        (
            "provider_error",
            "error",
            HostRunStatus.PAUSED,
            HostReason.PROVIDER_ERROR,
        ),
    ],
)
async def test_parking_requires_a_clean_terminate(
    tmp_path: Path,
    mode: str,
    expected_reason: str,
    host_status: HostRunStatus,
    host_reason: HostReason,
) -> None:
    harness = await _build(tmp_path)
    try:
        member = await harness.service.add("backend", "brief")
        scripts: dict[str, list[Any]] = {
            "fatal": [_calls(("swarm_wait", '{"since": 2}'), ("boom_fatal", "{}"))],
            "error": [_calls(("swarm_wait", '{"since": 2}'), ("boom_error", "{}"))],
            "natural": [_text("finished")],
            "provider_error": [LlmError("provider down")],
        }
        harness.provider.script("backend", *scripts[mode])
        await harness.service.post("coordinator", "@backend start")
        await _settle(harness, 5)

        assert harness.service.roster.member_state("backend") is MemberState.STOPPED
        assert harness.service.roster.require("backend").stop_reason == expected_reason
        assert all(
            status != HostRunStatus.WAITING.value
            for status, _reason in _state_events(harness, member.session_id)
        )
        snapshot = harness.host.snapshot(member.session_id)
        assert snapshot.status is host_status
        assert snapshot.reason == host_reason.value
    finally:
        await harness.close()


async def test_cancel_stops_the_member_with_an_explicit_reason(tmp_path: Path) -> None:
    harness = await _build(tmp_path)
    try:
        member = await harness.service.add("backend", "brief")
        harness.provider.script("backend", _text("never"))
        gate = asyncio.Event()
        harness.provider.gates["backend"] = gate
        await harness.service.post("coordinator", "@backend start")
        await harness.probe.expect("backend:call")
        await harness.host.cancel(member.session_id)
        gate.set()
        await _settle(harness, 5)

        assert harness.service.roster.member_state("backend") is MemberState.STOPPED
        assert harness.service.roster.require("backend").stop_reason == "cancelled"
        assert (
            harness.host.snapshot(member.session_id).status is HostRunStatus.CANCELLED
        )
    finally:
        await harness.close()


async def test_add_posts_one_brief_and_never_double_starts(tmp_path: Path) -> None:
    harness = await _build(tmp_path)
    try:
        harness.service.roster.add("qa", "qa-sid")
        gate = asyncio.Event()
        harness.provider.gates["backend"] = gate
        harness.provider.script(
            "backend", _calls(("swarm_wait", '{"since": 0}')), _text()
        )
        harness.provider.script(COORDINATOR, _text("ok"))

        member = await asyncio.wait_for(harness.service.add("backend", "brief"), 5)
        brief = harness.service.board.messages[-1]
        assert [message.seq for message in harness.service.board.messages] == [1]
        assert harness.service.board.recipients(brief) == ["backend"]
        try:
            await harness.probe.expect("backend:call", timeout=2)
        except TimeoutError:
            pytest.fail("add posted a brief that never woke the worker")

        t2 = await harness.service.post("qa", "@backend t2")
        t3 = await harness.service.post("qa", "@all t3")
        await harness.service.post("backend", "@backend self")
        del harness.provider.gates["backend"]
        gate.set()
        await _settle(harness, 5)

        assert _user_texts(harness, member.session_id)[0] == (
            "[#1] coordinator: @backend brief"
        )
        parked = [
            result
            for result in _tool_results(harness, member.session_id)
            if result["tool_name"] == "swarm_wait"
        ][-1]
        assert (
            parked["content"] == f"[#{t2.seq}] qa: @backend t2\n[#{t3.seq}] qa: @all t3"
        )
        assert "self" not in parked["content"]
        running = [
            event
            for event in _state_events(harness, member.session_id)
            if event[0] == HostRunStatus.RUNNING.value
        ]
        assert running == [(HostRunStatus.RUNNING.value, HostReason.SWARM_WAKE.value)]
    finally:
        await harness.close()


async def test_swarm_source_stops_at_max_steps_without_goal_continuation(
    tmp_path: Path,
) -> None:
    harness = await _build(tmp_path, steps=1, max_goal_cycles=2)
    try:
        session = harness.host.open_session(COORDINATOR)
        session.goal = Goal(objective="ship it")
        harness.provider.script(
            COORDINATOR, *[_calls(("noop_ok", "{}")) for _ in range(6)]
        )

        submission = await _submit(harness, COORDINATOR, "loop", source=Source.SWARM)
        result = await submission.wait()

        assert result is not None
        assert result.loop_result.status is LoopStatus.MAX_STEPS
        assert harness.provider.call_count(COORDINATOR) == 1
        assert GOAL_CONTINUATION_PROMPT not in _user_texts(harness, COORDINATOR)
        running = [
            event
            for event in _state_events(harness, COORDINATOR)
            if event[0] == HostRunStatus.RUNNING.value
        ]
        assert running == [(HostRunStatus.RUNNING.value, HostReason.SWARM_WAKE.value)]

        harness.provider.script(
            COORDINATOR, *[_calls(("noop_ok", "{}")) for _ in range(6)]
        )
        control = await _submit(harness, COORDINATOR, "loop", source=Source.USER)
        await control.wait()
        assert harness.provider.call_count(COORDINATOR) >= 3
        assert GOAL_CONTINUATION_PROMPT in _user_texts(harness, COORDINATOR)
    finally:
        await harness.close()


async def test_swarm_provider_error_is_not_masked(tmp_path: Path) -> None:
    harness = await _build(tmp_path)
    try:
        harness.host.open_session(COORDINATOR)
        harness.provider.script(COORDINATOR, LlmError("provider down"))
        submission = await _submit(harness, COORDINATOR, "hi", source=Source.SWARM)
        result = await submission.wait()

        assert result is not None
        assert result.loop_result.status is LoopStatus.PROVIDER_ERROR
        snapshot = harness.host.snapshot(COORDINATOR)
        assert snapshot.status is HostRunStatus.PAUSED
        assert snapshot.reason == HostReason.PROVIDER_ERROR.value
    finally:
        await harness.close()


async def test_broadcast_wakes_members_one_process_at_a_time(tmp_path: Path) -> None:
    harness = await _build(tmp_path)
    try:
        _add_member(harness, "backend", "backend-sid")
        _add_member(harness, "qa", "qa-sid")
        harness.provider.script("backend", _calls(("swarm_wait", "{}")))
        harness.provider.script("qa", _calls(("swarm_wait", "{}")))
        harness.provider.script(COORDINATOR, _text("ok"))

        await harness.service.post("coordinator", "@all go")
        await _settle(harness, 10)

        assert harness.service.roster.member_state("backend") is MemberState.WAITING
        assert harness.service.roster.member_state("qa") is MemberState.WAITING
        assert harness.probe.index("backend:park") < harness.probe.index("qa:call") or (
            harness.probe.index("qa:park") < harness.probe.index("backend:call")
        )
    finally:
        await harness.close()


async def test_worker_cap_rejects_extra_members(tmp_path: Path) -> None:
    harness = await _build(tmp_path, max_workers=2)
    try:
        await harness.service.add("w-one", "brief")
        await harness.service.add("w-two", "brief")
        with pytest.raises(SwarmLimitError):
            await harness.service.add("w-three", "brief")
        assert harness.service.roster.live_worker_count() == 2
        assert harness.service.roster.get("w-three") is None
    finally:
        await harness.close()


async def test_at_all_ping_pong_trips_the_storm_guard(tmp_path: Path) -> None:
    harness = await _build(tmp_path, max_auto_wakes=2)
    try:
        _add_member(harness, "alpha", "alpha-sid")
        _add_member(harness, "beta", "beta-sid")
        harness.provider.script("alpha", *[_ping() for _ in range(4)])
        harness.provider.script("beta", *[_ping() for _ in range(4)])
        harness.provider.script(COORDINATOR, *[_text("ok") for _ in range(4)])

        await harness.service.post("alpha", "@all ping")
        await _settle(harness, 10)

        guarded = [
            member.name
            for member in harness.service.roster.members()
            if member.stop_reason == "storm_guard"
        ]
        assert guarded
        assert sum(harness.provider.calls.values()) <= 8
    finally:
        await harness.close()


async def test_sparse_read_does_not_advance_the_sequential_cursor(
    tmp_path: Path,
) -> None:
    harness = await _build(tmp_path)
    try:
        _add_member(harness, "backend", "backend-sid")
        for index in range(5):
            await harness.service.post("coordinator", f"note {index}")
        member = harness.service.roster.require("backend")

        assert [
            m.seq for m in await harness.service.read_board("backend", seqs=[2, 4])
        ] == [
            2,
            4,
        ]
        assert member.last_read_seq == 0

        await harness.service.read_board("backend", since=0, limit=100)
        assert member.last_read_seq == 5

        await harness.service.read_board("backend", seqs=[1, 3])
        assert member.last_read_seq == 5
        assert [
            m.seq for m in await harness.service.read_board("backend", since=5)
        ] == []
    finally:
        await harness.close()


async def test_default_read_returns_the_latest_window(tmp_path: Path) -> None:
    harness = await _build(tmp_path)
    try:
        _add_member(harness, "backend", "backend-sid")
        for index in range(5):
            await harness.service.post("coordinator", f"note {index}")

        assert [
            message.seq
            for message in await harness.service.read_board("backend", limit=3)
        ] == [3, 4, 5]
        with pytest.raises(SwarmBoardError):
            await harness.service.read_board("backend", limit=0)
    finally:
        await harness.close()


async def test_state_changed_at_wall_clock_kill_and_legacy_load(tmp_path: Path) -> None:
    import time as _time

    from sake.swarm.scheduler import WakeRunner
    from sake.swarm.types import SwarmMember as _Member

    harness = await _build(tmp_path)
    try:
        session_id = harness.host.open_session(None).record.meta.id
        _add_member(harness, "backend", session_id)
        member = harness.service.roster.require("backend")
        assert abs(member.state_changed_at - _time.time()) < 5

        stale = _time.time() - 3600
        member.state_changed_at = stale
        killed = await harness.service.kill("backend")
        assert killed.state is MemberState.KILLED
        assert killed.state_changed_at > stale + 3500
        assert abs(killed.state_changed_at - _time.time()) < 5

        legacy = _Member.model_validate(
            {
                "name": "w1",
                "swarm_id": "s1",
                "owner_session_id": "owner",
                "session_id": "sess",
                "state_changed_at": 12345.5,
            }
        )
        assert legacy.state_changed_at == 12345.5
        runner = WakeRunner(harness.service)
        runner._advance(legacy, MemberState.WORKING)
        assert abs(legacy.state_changed_at - _time.time()) < 5
    finally:
        await harness.close()

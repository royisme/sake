"""Swarm recovery, lease, human arbiter, and model-switch contracts (Card 1-B)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from pydantic import BaseModel

from sake.agent.loop import LoopConfig
from sake.agent.loop.types import RetryConfig
from sake.agent.runtime.tape import TapeEntryKind
from sake.agent.tools import (
    ToolDefinition,
    ToolOutput,
    ToolPermission,
    ToolSideEffect,
)
from sake.app.build import build_app_runtime
from sake.host import AgentHost, HostConfig, HostRunStatus
from sake.host.context import current_session_id
from sake.host.state import HostReason
from sake.provider.client import ProviderClient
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
from sake.swarm import MemberState, SwarmBoardError, SwarmMemberError, SwarmService
from sake.swarm.models import ResolvedModel
from sake.swarm.persistence import SwarmSnapshot
from sake.swarm.types import SwarmLockError

COORDINATOR = "coordinator-sid"
SWARM_ID = "s1"
WORK_MODEL = "m-work"


class _Probe:
    """Ordered event log with awaitable signals; no polling, no sleeping."""

    def __init__(self) -> None:
        self.events: list[str] = []
        self._signals: dict[str, asyncio.Event] = {}

    def record(self, name: str) -> None:
        self.events.append(name)
        self._signals.setdefault(name, asyncio.Event()).set()
        occurrence = self.events.count(name)
        self._signals.setdefault(f"{name}#{occurrence}", asyncio.Event()).set()

    async def expect(self, name: str, timeout: float = 5.0) -> None:
        await asyncio.wait_for(
            self._signals.setdefault(name, asyncio.Event()).wait(), timeout
        )

    def index(self, name: str) -> int:
        return self.events.index(name)


class _Provider:
    """Scripted provider; records ``(target, model)`` so a switch is visible."""

    def __init__(self, probe: _Probe, label: str) -> None:
        self.probe = probe
        self.label = label
        self.config = ProviderConfig()
        self.scripts: dict[str, list[Any]] = {}
        self.gates: dict[str, asyncio.Event] = {}
        self.calls: list[tuple[str, str | None]] = []
        self._service: SwarmService | None = None

    def bind(self, service: SwarmService) -> None:
        self._service = service

    def script(self, target: str, *items: Any) -> None:
        self.scripts[target] = list(items)

    def count(self, target: str) -> int:
        return sum(1 for name, _model in self.calls if name == target)

    def models(self, target: str) -> list[str | None]:
        return [model for name, model in self.calls if name == target]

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
        self.calls.append((target, model))
        self.probe.record(f"{self.label}:{target}:call")
        gate = self.gates.get(target)
        if gate is not None:
            await gate.wait()
        items = self.scripts.get(target) or []
        assert items, f"no scripted response for {target!r} on {self.label}"
        item = items.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    async def stream_chat_completion(
        self, *args: Any, **kwargs: Any
    ) -> AsyncIterator[Any]:
        raise AssertionError("swarm recovery tests run with stream=False")
        yield  # pragma: no cover


class _WaitArgs(BaseModel):
    since: int = 0
    mentions_only: bool = True


class _EmptyArgs(BaseModel):
    pass


class _Holder:
    """One gate that parks a turn inside a tool batch."""

    def __init__(self) -> None:
        self.gate = asyncio.Event()


class _Tools:
    """Test-side adapters over the public ``SwarmService`` scheduling surface."""

    def __init__(self, probe: _Probe, holder: _Holder) -> None:
        self.probe = probe
        self.holder = holder
        self.service: SwarmService | None = None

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

    async def held(self, args: _EmptyArgs) -> ToolOutput:
        await self.holder.gate.wait()
        return ToolOutput(content="held")

    def definitions(self) -> list[ToolDefinition]:
        specs = [
            ("swarm_wait", _WaitArgs, self.park, ToolSideEffect.READ),
            ("hold", _EmptyArgs, self.held, ToolSideEffect.READ),
        ]
        return [
            ToolDefinition(
                name=name,
                description=name,
                input_model=model,
                handler=handler,
                side_effect=effect,
                permission=ToolPermission.READ_WORKSPACE,
            )
            for name, model, handler, effect in specs
        ]


class _Harness:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.swarm_dir = root / "swarms" / SWARM_ID
        self.probe = _Probe()
        self.default = _Provider(self.probe, "default")
        self.work = _Provider(self.probe, "work")
        self.holder = _Holder()
        self.tools = _Tools(self.probe, self.holder)
        self.store = FileTapeStore(root / "sessions")
        self.host: AgentHost | None = None
        self.service: SwarmService | None = None
        self._closed = False

    def resolver(self, model_spec: str) -> ResolvedModel:
        profile, _, model = model_spec.partition("@")
        if profile != "work" or not model:
            raise ValueError(f"unknown model spec {model_spec!r}")
        return ResolvedModel(
            client=cast(ProviderClient, self.work),
            auth_profile="work",
            model_id=model,
            request_kwargs={},
        )

    def provider(self, label: str) -> _Provider:
        return {"default": self.default, "work": self.work}[label]

    def service_or_fail(self) -> SwarmService:
        assert self.service is not None
        return self.service

    def member(self, name: str) -> Any:
        return self.service_or_fail().roster.require(name)

    def texts(self, session_id: str) -> list[str]:
        assert self.host is not None
        return [
            entry.payload["content"]
            for entry in self.host.open_session(session_id).record.tape.entries
            if entry.kind_value == TapeEntryKind.USER.value
        ]

    def running(self, session_id: str) -> list[tuple[str, str]]:
        assert self.host is not None
        return [
            (entry.payload["data"]["status"], entry.payload["data"]["reason"])
            for entry in self.host.open_session(session_id).record.tape.entries
            if entry.kind_value == TapeEntryKind.EVENT.value
            and entry.payload.get("type") == "host.run_state"
        ]

    def model_changes(self, session_id: str) -> list[dict[str, Any]]:
        assert self.host is not None
        return [
            entry.payload
            for entry in self.host.open_session(session_id).record.tape.entries
            if entry.kind_value == TapeEntryKind.MODEL_CHANGE.value
        ]

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.holder.gate.set()
        for provider in (self.default, self.work):
            for gate in provider.gates.values():
                gate.set()
        assert self.service is not None and self.host is not None
        try:
            await self.service.stop()
        finally:
            await self.host.stop()


async def _open(root: Path) -> _Harness:
    h = _Harness(root)
    tools = h.tools

    def factory(workspace: Path, **kwargs: Any) -> Any:
        session = build_app_runtime(workspace, trusted=True, **kwargs)
        for definition in tools.definitions():
            session.session.tools.register(definition)
        session.loop_config = LoopConfig(
            max_steps=6,
            stream=False,
            provider_retry=RetryConfig(max_attempts=1),
        )
        return session

    h.host = AgentHost(
        workspace=root,
        store=h.store,
        session_factory=factory,
        config=HostConfig(max_active_runs=1),
        provider=cast(ProviderClient, h.default),
    )
    await h.host.start()
    h.host.open_session(COORDINATOR)
    h.service = SwarmService(
        h.host,
        swarm_id=SWARM_ID,
        coordinator_sid=COORDINATOR,
        swarm_dir=h.swarm_dir,
        model_resolver=h.resolver,
    )
    h.tools.service = h.service
    h.default.bind(h.service)
    h.work.bind(h.service)
    return h


async def _build(root: Path) -> _Harness:
    h = await _open(root)
    await h.service_or_fail().start()
    return h


async def _restart(
    h: _Harness, mutate: Callable[[Path], None] | None = None
) -> _Harness:
    await h.close()
    if mutate is not None:
        mutate(h.root)
    return await _build(h.root)


def _wake_tasks() -> list[asyncio.Task[Any]]:
    return [
        task
        for task in asyncio.all_tasks()
        if task.get_name().startswith("swarm-wake-")
    ]


async def _settle(
    h: _Harness,
    calls: dict[tuple[str, str], int] | None = None,
    timeout: float = 5.0,
) -> None:
    """Drain wake chains, then wait for the exact expected provider calls."""
    async with asyncio.timeout(timeout):
        while True:
            await h.service_or_fail().join()
            live = _wake_tasks()
            if live:
                await asyncio.wait(live)
                continue
            unmet = [
                (label, target, expected)
                for (label, target), expected in (calls or {}).items()
                if h.provider(label).count(target) < expected
            ]
            if not unmet:
                return
            label, target, expected = unmet[0]
            await h.probe.expect(f"{label}:{target}:call#{expected}")


def _assert_no_busy_spin(h: _Harness, calls: dict[tuple[str, str], int]) -> None:
    assert not _wake_tasks()
    for (label, target), expected in calls.items():
        assert h.provider(label).count(target) == expected


def _assert_no_worker_disruption(h: _Harness, name: str) -> None:
    statuses = [status for status, _reason in h.running(h.member(name).session_id)]
    assert HostRunStatus.PAUSED.value not in statuses
    assert HostRunStatus.CANCELLED.value not in statuses
    assert HostRunStatus.FAILED.value not in statuses


async def _human(h: _Harness, text: str) -> None:
    await h.service_or_fail().submit_user(text)


def _session(h: _Harness, session_id: str) -> Any:
    assert h.host is not None
    return h.host.open_session(session_id)


def _board_path(root: Path) -> Path:
    return root / "swarms" / SWARM_ID / "board.jsonl"


def _append_post(root: Path, sender: str, text: str, mentions: list[str]) -> None:
    """Append one durable board record without touching ``roster.json``."""
    board = _board_path(root)
    lines = board.read_text(encoding="utf-8").splitlines()
    record = json.loads(lines[-1])
    record.update(
        seq=int(record["seq"]) + 1,
        sender=sender,
        text=text,
        mentions=mentions,
    )
    board.write_text("\n".join([*lines, json.dumps(record)]) + "\n", encoding="utf-8")


def _corrupt_line(root: Path, index: int) -> None:
    board = _board_path(root)
    lines = board.read_text(encoding="utf-8").splitlines()
    lines[index] = '{"seq": 2, "sender":'
    board.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _park_script() -> CompletionResponse:
    return _calls(("swarm_wait", '{"since": 0}'))


@pytest.fixture(autouse=True)
def _config_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))


def _text(content: str = "done") -> CompletionResponse:
    return CompletionResponse(
        choices=[
            Choice(
                finish_reason=FinishReason.STOP,
                message=Message(role=Role.ASSISTANT, content=content),
            )
        ]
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
            )
        ]
    )


async def _parked_worker(h: _Harness, name: str = "backend") -> Any:
    h.default.script(name, _park_script())
    member = await h.service_or_fail().add(name, "brief")
    await _settle(h, {("default", name): 1})
    assert h.member(name).state is MemberState.WAITING
    return member


async def test_human_input_preempts_a_pending_board_wake(tmp_path: Path) -> None:
    h = await _build(tmp_path)
    try:
        h.default.script(COORDINATOR, _text("boot"), _text("human"), _text("board"))
        await _parked_worker(h)
        gate = asyncio.Event()
        h.default.gates[COORDINATOR] = gate
        await _human(h, "boot")
        await h.probe.expect(f"default:{COORDINATOR}:call#1")
        message = await h.service_or_fail().post("backend", "@coordinator board-1")
        assert h.default.count(COORDINATOR) == 1
        await _human(h, "human-1")
        assert h.default.count(COORDINATOR) == 1
        h.default.gates.pop(COORDINATOR).set()

        await _settle(h, {("default", COORDINATOR): 3, ("default", "backend"): 1})

        board_text = f"[#{message.seq}] backend: @coordinator board-1"
        assert h.texts(COORDINATOR) == ["boot", "human-1", board_text]
        reasons = [
            reason for status, reason in h.running(COORDINATOR) if status == "running"
        ]
        assert reasons == [
            HostReason.USER_SUBMISSION.value,
            HostReason.USER_SUBMISSION.value,
            HostReason.SWARM_WAKE.value,
        ]
        _assert_no_worker_disruption(h, "backend")
        _assert_no_busy_spin(
            h, {("default", COORDINATOR): 3, ("default", "backend"): 1}
        )
    finally:
        await h.close()


async def test_human_input_during_parking_runs_after_the_parking_turn(
    tmp_path: Path,
) -> None:
    h = await _build(tmp_path)
    try:
        h.default.script(
            COORDINATOR,
            _calls(("swarm_wait", '{"since": 0}'), ("hold", "{}")),
            _text("human"),
        )
        await _human(h, "boot")
        await h.probe.expect("coordinator:park")
        assert h.member("coordinator").state is MemberState.PARKING

        await _human(h, "human-1")
        assert h.default.count(COORDINATOR) == 1
        h.holder.gate.set()

        await _settle(h, {("default", COORDINATOR): 2})

        assert h.texts(COORDINATOR) == ["boot", "human-1"]
        assert (
            len(
                [status for status, _r in h.running(COORDINATOR) if status == "running"]
            )
            == 2
        )
        assert h.member("coordinator").state is MemberState.WAITING
        _assert_no_busy_spin(h, {("default", COORDINATOR): 2})
    finally:
        await h.close()


async def test_human_priority_at_full_capacity_keeps_the_board_wake(
    tmp_path: Path,
) -> None:
    h = await _build(tmp_path)
    try:
        h.default.script(COORDINATOR, _text("human"), _text("board"))
        await _parked_worker(h)
        gate = asyncio.Event()
        h.default.gates["backend"] = gate
        h.default.script("backend", _text("occupant"))
        await h.service_or_fail().post("coordinator", "@backend occupy")
        await h.probe.expect("default:backend:call#2")

        message = await h.service_or_fail().post("backend", "@coordinator board-1")
        await _human(h, "human-1")
        h.default.gates.pop("backend").set()
        await _settle(h, {("default", "backend"): 2})

        texts = h.texts(COORDINATOR)
        assert texts.count("human-1") == 1
        delivered = [text for text in texts if f"[#{message.seq}]" in text]
        assert delivered == [f"[#{message.seq}] backend: @coordinator board-1"], (
            "the queued Source.SWARM wake was dropped when the human "
            "preempted it; the board post must still be delivered exactly once"
        )
        assert texts.index("human-1") < texts.index(delivered[0])
        _assert_no_worker_disruption(h, "backend")
        assert h.default.count("backend") == 2
    finally:
        await h.close()


async def test_human_input_never_cancels_a_running_worker(tmp_path: Path) -> None:
    h = await _build(tmp_path)
    try:
        h.default.script(COORDINATOR, _text("ok"))
        member = await _parked_worker(h)
        gate = asyncio.Event()
        h.default.gates["backend"] = gate
        h.default.script("backend", _text("work"))
        await h.service_or_fail().post("coordinator", "@backend work")
        await h.probe.expect("default:backend:call#2")
        assert h.member("backend").state is MemberState.WORKING

        await _human(h, "human-1")
        assert h.member("backend").state is MemberState.WORKING
        assert h.default.count("backend") == 2

        h.default.gates.pop("backend").set()
        await _settle(h, {("default", COORDINATOR): 1, ("default", "backend"): 2})

        _assert_no_worker_disruption(h, "backend")
        assert h.texts(member.session_id) == [
            "[#1] coordinator: @backend brief",
            "[#2] coordinator: @backend work",
        ]
        _assert_no_busy_spin(
            h, {("default", COORDINATOR): 1, ("default", "backend"): 2}
        )
    finally:
        await h.close()


async def test_crash_between_board_append_and_roster_flush_recovers(
    tmp_path: Path,
) -> None:
    h = await _build(tmp_path)
    member = await _parked_worker(h)
    before = h.texts(member.session_id)
    delivered = h.member("backend").delivered_seq

    recovered = await _restart(
        h,
        lambda root: _append_post(
            root, "coordinator", "@backend recovered-1", ["backend"]
        ),
    )
    h = recovered
    try:
        restored = h.member("backend")
        assert restored.state is MemberState.STOPPED
        assert restored.stop_reason == "restarted"
        assert restored.delivered_seq == delivered
        assert restored.pending_seqs == [delivered + 1]
        assert h.texts(member.session_id) == before
        assert h.default.count("backend") == 0

        h.default.script("backend", _park_script())
        message = await h.service_or_fail().post("coordinator", "@backend next")
        await _settle(h, {("default", "backend"): 1})

        texts = h.texts(member.session_id)
        assert texts[0] == before[0]
        assert texts[1] == (
            f"[#{delivered + 1}] coordinator: @backend recovered-1\n"
            f"[#{message.seq}] coordinator: @backend next"
        )
        assert sum(text.count(f"[#{delivered + 1}]") for text in texts) == 1
        assert h.member("backend").state is MemberState.WAITING
    finally:
        await h.close()


async def test_restart_stops_members_and_never_revives_killed(
    tmp_path: Path,
) -> None:
    h = await _build(tmp_path)
    await _parked_worker(h)
    qa = await _parked_worker(h, "qa")
    await h.service_or_fail().kill("qa")
    assert h.member("qa").state is MemberState.KILLED
    qa_texts = h.texts(qa.session_id)

    h = await _restart(
        h, lambda root: _append_post(root, "coordinator", "@all go", ["all"])
    )
    try:
        assert h.member("backend").state is MemberState.STOPPED
        assert h.member("backend").stop_reason == "restarted"
        assert h.member("qa").state is MemberState.KILLED
        assert h.service_or_fail().roster.live_worker_count() == 1
        with pytest.raises(SwarmMemberError):
            h.service_or_fail().roster.add("qa", "other-sid")
        assert "qa" not in h.service_or_fail().board.recipients(
            h.service_or_fail().board.messages[-1]
        )

        h.default.script("backend", _park_script())
        await h.service_or_fail().post("coordinator", "@all after")
        await _settle(h, {("default", "backend"): 1})

        assert h.default.count("qa") == 0
        assert h.texts(qa.session_id) == qa_texts
        assert h.member("qa").state is MemberState.KILLED
    finally:
        await h.close()


async def test_stale_roster_tmp_is_ignored_on_load(tmp_path: Path) -> None:
    h = await _build(tmp_path)
    member = await _parked_worker(h)

    def mutate(root: Path) -> None:
        (root / "swarms" / SWARM_ID / "roster.json.tmp").write_text(
            '{"version": 1, "swarm_id": "bogus", "members": [', encoding="utf-8"
        )

    h = await _restart(h, mutate)
    try:
        roster = h.service_or_fail().roster
        assert roster.swarm_id == SWARM_ID
        assert h.member("backend").session_id == member.session_id
        assert h.member("backend").state is MemberState.STOPPED
        assert h.member("backend").stop_reason == "restarted"
    finally:
        await h.close()


async def test_truncated_trailing_board_line_is_tolerated(tmp_path: Path) -> None:
    h = await _build(tmp_path)
    await h.service_or_fail().post("coordinator", "one")
    await h.service_or_fail().post("coordinator", "two")

    def mutate(root: Path) -> None:
        board = _board_path(root)
        lines = board.read_text(encoding="utf-8").splitlines()
        board.write_text("\n".join([lines[0], lines[1][:15]]) + "\n", encoding="utf-8")

    h = await _restart(h, mutate)
    try:
        assert [m.seq for m in h.service_or_fail().board.messages] == [1]
        assert _board_path(h.root).read_text(encoding="utf-8").count("\n") == 1
        message = await h.service_or_fail().post("coordinator", "three")
        assert message.seq == 2
    finally:
        await h.close()


async def test_corrupt_middle_board_line_raises_typed_error(
    tmp_path: Path,
) -> None:
    h = await _build(tmp_path)
    for text in ("one", "two", "three"):
        await h.service_or_fail().post("coordinator", text)
    await h.close()
    original = _board_path(tmp_path).read_text(encoding="utf-8")
    _corrupt_line(tmp_path, 1)

    h = await _open(tmp_path)
    try:
        with pytest.raises(SwarmBoardError, match=r":2:"):
            await h.service_or_fail().start()

        _board_path(tmp_path).write_text(original, encoding="utf-8")
        await h.service_or_fail().start()
        assert [m.seq for m in h.service_or_fail().board.messages] == [1, 2, 3]
    finally:
        await h.close()


async def test_failed_start_releases_the_lease(tmp_path: Path) -> None:
    h = await _build(tmp_path)
    for text in ("one", "two", "three"):
        await h.service_or_fail().post("coordinator", text)
    await h.close()
    original = _board_path(tmp_path).read_text(encoding="utf-8")
    _corrupt_line(tmp_path, 1)

    h = await _open(tmp_path)
    rebuilt: SwarmService | None = None
    try:
        with pytest.raises(SwarmBoardError):
            await h.service_or_fail().start()
        _board_path(tmp_path).write_text(original, encoding="utf-8")

        rebuilt = _second(h)
        try:
            await rebuilt.start()
        except SwarmLockError as exc:
            pytest.fail(
                "a failed start() kept the swarm lease, so a rebuilt service "
                f"cannot retry until stop() is called: {exc}"
            )
        assert [m.seq for m in rebuilt.board.messages] == [1, 2, 3]
    finally:
        if rebuilt is not None:
            await rebuilt.stop()
        await h.close()


async def test_missing_worker_tape_stops_member_without_creating_a_tape(
    tmp_path: Path,
) -> None:
    h = await _build(tmp_path)
    member = await _parked_worker(h)
    tape = h.store.sessions_dir / f"{member.session_id}.jsonl"
    assert tape.exists()
    tape.unlink()

    h = await _restart(h)
    try:
        restored = h.member("backend")
        assert restored.state is MemberState.STOPPED
        assert restored.stop_reason == "missing_tape"
        assert restored.pending_seqs == []

        await h.service_or_fail().post("coordinator", "@backend wake?")
        await _settle(h)
        assert not tape.exists()
        assert h.default.count("backend") == 0
        assert h.member("backend").state is MemberState.STOPPED
    finally:
        await h.close()


def _second(h: _Harness) -> SwarmService:
    assert h.host is not None
    return SwarmService(
        h.host,
        swarm_id=SWARM_ID,
        coordinator_sid=COORDINATOR,
        swarm_dir=h.swarm_dir,
        model_resolver=h.resolver,
    )


async def test_second_service_write_raises_lock_error(tmp_path: Path) -> None:
    h = await _build(tmp_path)
    try:
        await h.service_or_fail().post("coordinator", "one")
        board = _board_path(tmp_path)
        before = board.read_bytes()
        second = _second(h)

        with pytest.raises(SwarmLockError):
            await second.post("coordinator", "second-write")
        assert board.read_bytes() == before

        with pytest.raises(SwarmLockError):
            await second.start()
    finally:
        await h.close()


async def test_readonly_view_sees_live_state_without_rewriting(
    tmp_path: Path,
) -> None:
    h = await _build(tmp_path)
    try:
        for text in ("one", "two"):
            await h.service_or_fail().post("coordinator", text)
        second = _second(h)
        with pytest.raises(SwarmLockError):
            await second.post("coordinator", "refused")
        assert [m.seq for m in await second.read_board("coordinator")] == [1, 2]

        await h.service_or_fail().post("coordinator", "three")
        snapshot: SwarmSnapshot = SwarmService.inspect_readonly(h.swarm_dir)
        assert snapshot.swarm_id == SWARM_ID
        assert [m.seq for m in snapshot.messages] == [1, 2, 3]
        assert [m.name for m in snapshot.members] == ["coordinator"]
        assert [m.seq for m in await _second(h).read_board("coordinator")] == [
            1,
            2,
            3,
        ]

        board = _board_path(tmp_path)
        lines = board.read_text(encoding="utf-8").splitlines()
        board.write_text("\n".join([lines[0], lines[1], lines[2][:15]]) + "\n")
        before = board.read_bytes()
        truncated = SwarmService.inspect_readonly(h.swarm_dir)
        assert [m.seq for m in truncated.messages] == [1, 2]
        assert board.read_bytes() == before
    finally:
        await h.close()


async def test_lock_release_allows_takeover(tmp_path: Path) -> None:
    h = await _build(tmp_path)
    second = _second(h)
    try:
        await h.service_or_fail().post("coordinator", "one")
        with pytest.raises(SwarmLockError):
            await second.start()

        await h.service_or_fail().stop()
        await second.start()
        message = await second.post("coordinator", "after")
        assert message.seq == 2
        assert [m.seq for m in second.board.messages] == [1, 2]
    finally:
        await second.stop()
        await h.close()


async def test_model_switch_applies_immediately_to_a_waiting_worker(
    tmp_path: Path,
) -> None:
    h = await _build(tmp_path)
    try:
        member = await _parked_worker(h)
        switched = await h.service_or_fail().switch_model(
            "backend", f"work@{WORK_MODEL}"
        )

        assert switched.state is MemberState.WAITING
        assert switched.resolved_auth_profile == "work"
        assert switched.resolved_model_id == WORK_MODEL
        session = _session(h, member.session_id)
        assert session.provider is h.work
        assert session.model == WORK_MODEL
        assert session.profile == "work"
        assert session.record.meta.model == WORK_MODEL
        assert [c["status"] for c in h.model_changes(member.session_id)] == ["applied"]

        h.work.script("backend", _park_script())
        await h.service_or_fail().post("coordinator", "@backend ping")
        await _settle(h, {("work", "backend"): 1})

        assert h.work.models("backend") == [WORK_MODEL]
        assert h.default.count("backend") == 1
        assert h.member("backend").state is MemberState.WAITING
    finally:
        await h.close()


@pytest.mark.parametrize("mode", ["working", "parking"])
async def test_model_switch_rejected_while_busy(tmp_path: Path, mode: str) -> None:
    h = await _build(tmp_path)
    try:
        if mode == "parking":
            h.default.script(
                "backend",
                _calls(("swarm_wait", '{"since": 0}'), ("hold", "{}")),
            )
            await h.service_or_fail().add("backend", "brief")
            await h.probe.expect("backend:park")
        else:
            await _parked_worker(h)
            gate = asyncio.Event()
            h.default.gates["backend"] = gate
            h.default.script("backend", _text("work"))
            await h.service_or_fail().post("coordinator", "@backend work")
            await h.probe.expect("default:backend:call#2")

        assert h.member("backend").state is (
            MemberState.PARKING if mode == "parking" else MemberState.WORKING
        )
        with pytest.raises(SwarmMemberError):
            await h.service_or_fail().switch_model("backend", f"work@{WORK_MODEL}")
        assert h.model_changes(h.member("backend").session_id) == []
        assert h.member("backend").resolved_model_id is None

        gate = h.default.gates.pop("backend", None)
        if gate is not None:
            gate.set()
        h.holder.gate.set()
        await _settle(h, {("default", "backend"): 1 if mode == "parking" else 2})
        assert h.member("backend").state is (
            MemberState.WAITING if mode == "parking" else MemberState.STOPPED
        )
    finally:
        await h.close()


async def test_invalid_model_switch_preserves_the_previous_model(
    tmp_path: Path,
) -> None:
    h = await _build(tmp_path)
    try:
        member = await _parked_worker(h)
        await h.service_or_fail().switch_model("backend", f"work@{WORK_MODEL}")
        with pytest.raises((SwarmMemberError, ValueError)):
            await h.service_or_fail().switch_model("backend", "bogus@nope")

        session = _session(h, member.session_id)
        assert session.provider is h.work
        assert session.model == WORK_MODEL
        assert h.member("backend").resolved_auth_profile == "work"
        assert h.member("backend").resolved_model_id == WORK_MODEL
        changes = h.model_changes(member.session_id)
        assert len(changes) == 1
        assert changes[0]["status"] == "applied"
    finally:
        await h.close()


async def test_switched_model_and_tape_identity_survive_restart(
    tmp_path: Path,
) -> None:
    h = await _build(tmp_path)
    member = await _parked_worker(h)
    tape = _session(h, member.session_id).record.path
    await h.service_or_fail().switch_model("backend", f"work@{WORK_MODEL}")
    history = h.model_changes(member.session_id)

    h = await _restart(h)
    try:
        restored = h.member("backend")
        assert restored.state is MemberState.STOPPED
        assert restored.stop_reason == "restarted"
        assert restored.requested_model == f"work@{WORK_MODEL}"
        assert restored.resolved_auth_profile == "work"
        assert restored.resolved_model_id == WORK_MODEL

        h.work.script("backend", _park_script())
        await h.service_or_fail().post("coordinator", "@backend after")
        await _settle(h, {("work", "backend"): 1})

        assert h.work.models("backend") == [WORK_MODEL]
        assert h.default.count("backend") == 0
        assert _session(h, member.session_id).record.path == tape
        assert _session(h, member.session_id).record.meta.id == member.session_id
        changes = h.model_changes(member.session_id)
        assert changes[: len(history)] == history
        assert {change["status"] for change in changes} == {"applied"}
        assert changes[-1]["model"] == WORK_MODEL
    finally:
        await h.close()


async def test_kill_during_a_live_wake_never_revives_the_worker(
    tmp_path: Path,
) -> None:
    h = await _build(tmp_path)
    try:
        member = await _parked_worker(h)
        gate = asyncio.Event()
        h.default.gates["backend"] = gate
        h.default.script("backend", _park_script())
        await h.service_or_fail().post("coordinator", "@backend again")
        await h.probe.expect("default:backend:call#2")

        killed = await h.service_or_fail().kill("backend")
        assert killed.state is MemberState.KILLED
        h.default.gates.pop("backend").set()
        await _settle(h)

        assert h.member("backend").state is MemberState.KILLED
        assert h.default.count("backend") == 2
        assert len(h.texts(member.session_id)) == 2

        await h.service_or_fail().post("coordinator", "@backend third")
        await _settle(h)
        assert h.default.count("backend") == 2
        assert h.member("backend").state is MemberState.KILLED
    finally:
        await h.close()


async def test_kill_before_a_queued_wake_runs_prevents_the_turn(
    tmp_path: Path,
) -> None:
    h = await _build(tmp_path)
    try:
        member = await _parked_worker(h)
        h.default.script(COORDINATOR, _text("occupy"))
        gate = asyncio.Event()
        h.default.gates[COORDINATOR] = gate
        await _human(h, "occupy")
        await h.probe.expect(f"default:{COORDINATOR}:call#1")

        await h.service_or_fail().post("coordinator", "@backend queued")
        await h.service_or_fail().kill("backend")
        h.default.gates.pop(COORDINATOR).set()
        await _settle(h)

        assert h.member("backend").state is MemberState.KILLED
        assert h.default.count("backend") == 1
        assert h.texts(member.session_id) == ["[#1] coordinator: @backend brief"]
    finally:
        await h.close()


class _ArbiterStub:
    def __init__(self, member: Any, host: Any) -> None:
        self._coordinator_name = "coordinator"
        self._stopping = False
        self._host = host
        self.roster = SimpleNamespace(require=lambda name: member)
        self._locks: dict[str, asyncio.Lock] = {}
        self.persists = 0
        self.rechecks = 0
        self._runner = SimpleNamespace(
            recheck_backlog=lambda m: setattr(self, "rechecks", self.rechecks + 1),
            turn_runner=lambda sid, text: None,
        )

    def _lock(self, name: str) -> asyncio.Lock:
        return self._locks.setdefault(name, asyncio.Lock())

    def _persist(self) -> None:
        self.persists += 1

    def _track(self, task: asyncio.Task[None]) -> None:
        pass


def _human_arbiter_parts() -> tuple[Any, Any]:
    from sake.swarm.arbiter import PendingInput

    member = SimpleNamespace(
        state=MemberState.WAITING, stop_reason="old", session_id="coord-sid"
    )
    return member, PendingInput(kind="human", text="hello", on_turn=lambda _ctx: None)


@pytest.mark.asyncio
async def test_arbiter_restores_coordinator_when_only_submission_cancelled() -> None:
    from sake.host import HostSubmission
    from sake.swarm.arbiter import CoordinatorArbiter

    member, item = _human_arbiter_parts()
    child = asyncio.create_task(asyncio.sleep(3600))
    child.cancel()

    class _Host:
        async def submit(self, *args: Any, **kwargs: Any) -> HostSubmission:
            return HostSubmission(child)

    svc = _ArbiterStub(member, _Host())
    arbiter = CoordinatorArbiter(svc)
    await arbiter._deliver(item)
    assert member.state is MemberState.WAITING
    assert member.stop_reason is None
    assert svc.persists >= 2
    assert svc.rechecks == 1
    assert arbiter._inflight is False


@pytest.mark.asyncio
async def test_arbiter_reraises_and_restores_when_caller_cancelled() -> None:
    from sake.host import HostSubmission
    from sake.swarm.arbiter import CoordinatorArbiter

    member, item = _human_arbiter_parts()
    child = asyncio.create_task(asyncio.sleep(3600))
    started = asyncio.Event()

    class _Host:
        async def submit(self, *args: Any, **kwargs: Any) -> HostSubmission:
            started.set()
            return HostSubmission(child)

    svc = _ArbiterStub(member, _Host())
    arbiter = CoordinatorArbiter(svc)
    task = asyncio.create_task(arbiter._deliver(item))
    await asyncio.wait_for(started.wait(), timeout=1.0)
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert member.state is MemberState.WAITING
    assert member.stop_reason is None
    assert svc.rechecks == 0
    await asyncio.gather(child, return_exceptions=True)

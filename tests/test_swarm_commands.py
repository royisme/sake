"""Swarm slash commands, reload lifecycle, session isolation, and server path."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from sake.agent.harness import auto_deny
from sake.agent.loop import LoopConfig
from sake.agent.loop.types import RetryConfig
from sake.agent.runtime.types import ToolPolicyRequest
from sake.agent.tools import ToolDefinition, ToolPermission, ToolSideEffect
from sake.app.build import build_app_runtime
from sake.app.commands import SlashCommandRouter
from sake.app.commands.effects import (
    ForkSessionEffect,
    NewSessionEffect,
    apply_headless_effect,
)
from sake.app.commands.types import CommandResult
from sake.app.permission_mode import PermissionMode, shared_permission_mode
from sake.app.swarm_builder import binding_for
from sake.host import AgentHost, HostConfig
from sake.profile import AgentProfile
from sake.provider.types import (
    Choice,
    CompletionResponse,
    FinishReason,
    Message,
    Role,
)
from sake.provider.types.provider_config import ProviderConfig
from sake.server.session import SessionManager
from sake.server.types import Envelope
from sake.session import FileTapeStore
from sake.swarm.tools import SWARM_TOOL_NAMES

SWARM_TOOL_SET = frozenset(SWARM_TOOL_NAMES)
BLOCKED = ("/new", "/clear", "/fork", "/profile qa", "/rewind 1")


class _NoArgs(BaseModel):
    pass


class _Provider:
    """Answers in order; the first call can be held by a gate."""

    def __init__(self) -> None:
        self.config = ProviderConfig()
        self.calls: list[list[Any]] = []
        self.entered = asyncio.Event()
        self.gate: asyncio.Event | None = None

    def request_options(self, **_kwargs: Any) -> dict[str, Any]:
        return {}

    async def create_chat_completion(
        self, messages: Any, model: str | None = None, **kwargs: Any
    ) -> CompletionResponse:
        self.calls.append(list(messages))
        self.entered.set()
        if self.gate is not None:
            await self.gate.wait()
        return CompletionResponse(
            choices=[
                Choice(
                    finish_reason=FinishReason.STOP,
                    message=Message(role=Role.ASSISTANT, content="done"),
                )
            ]
        )

    async def stream_chat_completion(self, *_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("swarm command tests run with stream=False")
        yield  # pragma: no cover


@dataclass
class _Harness:
    workspace: Path
    store: FileTapeStore
    host: AgentHost
    coordinator: Any
    router: SlashCommandRouter
    provider: _Provider
    session_id: str

    def tool_names(self) -> set[str]:
        return set(self.coordinator.session.tools.names())

    def swarm_tools(self) -> set[str]:
        return self.tool_names() & SWARM_TOOL_SET

    def our_swarm(self) -> ToolDefinition:
        return self.coordinator.session.tools.get("swarm")

    async def add_worker(self, name: str = "backend") -> str:
        tool = self.our_swarm()
        await tool.handler(tool.input_model(action="add", name=name, brief="work"))
        return _binding(self.coordinator).service.roster.require(name).session_id

    async def close(self) -> None:
        await self.host.stop()


def _binding(app: Any) -> Any:
    binding = binding_for(app)
    assert binding is not None
    return binding


def _swarm_profile(workspace: Path, tools: frozenset[str] | None) -> AgentProfile:
    return AgentProfile(name="qa", workspace=workspace, tools=tools)


async def _start(
    root: Path,
    *,
    tools: frozenset[str] | None = frozenset({"read", *SWARM_TOOL_SET}),
    provider: _Provider | None = None,
) -> _Harness:
    workspace = root / "proj"
    workspace.mkdir(parents=True, exist_ok=True)
    store = FileTapeStore(root / "sessions")
    profile = _swarm_profile(workspace, tools)
    fake = provider or _Provider()

    def factory(ws: Path, **kwargs: Any) -> Any:
        session = build_app_runtime(ws, profile=profile, **kwargs)
        session.loop_config = LoopConfig(
            max_steps=4, stream=False, provider_retry=RetryConfig(max_attempts=1)
        )
        return session

    host = AgentHost(
        workspace=workspace,
        store=store,
        session_factory=factory,
        provider=fake,
        config=HostConfig(max_active_runs=1),
    )
    await host.start()
    coordinator_id = f"c-{root.name}"
    coordinator = host.open_session(coordinator_id)
    router = SlashCommandRouter(
        coordinator, auto_deny, host=host, active_session_id=coordinator_id
    )
    return _Harness(workspace, store, host, coordinator, router, fake, coordinator_id)


# --- activation --------------------------------------------------------------


async def test_unactivated_session_has_no_swarm_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    harness = await _start(tmp_path)
    try:
        assert harness.swarm_tools() == set()
        assert "Swarm mode" not in harness.coordinator.session.config.system_prompt
    finally:
        await harness.close()


async def test_swarm_mounts_tools_without_a_profile_allowlist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    harness = await _start(tmp_path, tools=None)
    try:
        result = await harness.router.run("/swarm ship it")

        assert result.prompt == "ship it"
        assert harness.swarm_tools() == set(SWARM_TOOL_SET)
        assert "bash" in harness.tool_names()
        assert "Swarm mode" in harness.coordinator.session.config.system_prompt
    finally:
        await harness.close()


async def test_worker_follows_every_runtime_that_shares_the_owner_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    harness = await _start(tmp_path, tools=None)
    chat = harness.coordinator
    try:
        apply_headless_effect(
            chat, harness.host, CommandResult("", effect=NewSessionEffect())
        )
        new_id = chat.record.meta.id
        assert harness.host.get_session(new_id) is not chat
        await SlashCommandRouter(
            chat, auto_deny, host=harness.host, active_session_id=new_id
        ).run("/swarm ship it")
        service = _binding(chat).service
        member = await service.add("w1", "work")
        worker = harness.host.get_session(member.session_id)
        assert worker is not None

        request = ToolPolicyRequest(
            tool_call_id="c1",
            tool_name="write",
            side_effect=ToolSideEffect.WRITE,
            permission=ToolPermission.WRITE_WORKSPACE,
            arguments=_NoArgs(),
            workspace=harness.workspace,
        )

        async def worker_reason() -> str:
            return (await worker.session.executor.policy(request)).reason

        chat.set_permission_mode(PermissionMode.PLAN)
        assert "plan mode" in await worker_reason()

        # Either runtime can switch, even to the mode it already shows.
        cached = harness.host.get_session(new_id)
        assert cached is not None
        chat.set_permission_mode(PermissionMode.ASK)
        assert "plan mode" not in await worker_reason()
        cached.set_permission_mode(PermissionMode.PLAN)
        chat.set_permission_mode(PermissionMode.ASK)
        assert "plan mode" not in await worker_reason()
        chat.set_permission_mode(PermissionMode.ACCEPT_EDITS)
        assert (await worker.session.executor.policy(request)).allowed

        # With the cached copy evicted, the chat's own runtime still counts, and
        # opening the session again joins the chat's tape.
        harness.host._sessions.pop(new_id)
        chat.set_permission_mode(PermissionMode.PLAN)
        assert "plan mode" in await worker_reason()
        reopened = harness.host.open_session(new_id)
        assert reopened is not chat
        assert reopened.record.tape is chat.record.tape
        assert reopened.permission_mode is PermissionMode.PLAN
        chat.set_permission_mode(PermissionMode.ASK)
        assert "plan mode" not in await worker_reason()

        # Plan survives the eviction of the runtime that chose it.
        chat.set_permission_mode(PermissionMode.PLAN)
        harness.host._sessions.pop(harness.session_id)
        assert "plan mode" in await worker_reason()

        # A grant that was not restored on reopen is not passed on to workers.
        reopened.set_permission_mode(PermissionMode.ACCEPT_EDITS)
        reopened.reset_permission_mode()
        assert reopened.permission_mode is PermissionMode.AUTO
        assert shared_permission_mode([reopened]) is PermissionMode.ASK
        assert shared_permission_mode([]) is PermissionMode.ASK
    finally:
        await harness.close()


async def test_headless_fork_shares_one_tape_with_the_cached_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    harness = await _start(tmp_path)
    chat = harness.coordinator
    try:
        chat.session.tape.append_user("hello")
        apply_headless_effect(
            chat, harness.host, CommandResult("", effect=ForkSessionEffect())
        )
        cached = harness.host.get_session(chat.record.meta.id)
        assert cached is not None and cached is not chat
        assert cached.record.tape is chat.record.tape
    finally:
        await harness.close()


async def test_swarm_activation_is_idempotent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    harness = await _start(tmp_path)
    try:
        first = await harness.router.run("/swarm ship it")
        second = await harness.router.run("/swarm ship it again")

        assert first.prompt == "ship it"
        assert second.prompt == "ship it again"
        names = harness.coordinator.session.tools.names()
        assert names.count("swarm") == 1
        assert names.count("post_message") == 1
        service = _binding(harness.coordinator).service
        assert service.roster.live_worker_count() == 0
        assert harness.coordinator.session.config.system_prompt.count("Swarm mode") == 1
    finally:
        await harness.close()


async def test_reserved_subcommands_are_not_model_prompts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    harness = await _start(tmp_path)
    try:
        await harness.router.run("/swarm ship it")

        for line in ("/swarm status", "/swarm board"):
            result = await harness.router.run(line)
            assert result.prompt is None
            assert result.message

        usage = await harness.router.run("/swarm stop please")
        assert usage.prompt is None
        assert usage.message.lower().startswith("usage")

        goal = await harness.router.run("/swarm fix the flaky test")
        assert goal.prompt == "fix the flaky test"
    finally:
        await harness.close()


async def test_usage_and_idle_messages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    harness = await _start(tmp_path)
    try:
        bare = await harness.router.run("/swarm")
        assert bare.prompt is None
        assert "usage" in bare.message.lower()

        for line in ("/swarm status", "/swarm board", "/swarm stop"):
            result = await harness.router.run(line)
            assert result.prompt is None
            assert "no active swarm" in result.message.lower()
    finally:
        await harness.close()


# --- reload ------------------------------------------------------------------


async def test_reload_preserves_swarm_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    harness = await _start(tmp_path)
    try:
        await harness.router.run("/swarm ship it")
        await harness.add_worker()

        await harness.router.run("/reload")

        assert harness.swarm_tools() == set(SWARM_TOOL_SET)
        assert harness.coordinator.session.tools.names().count("swarm") == 1
        assert "Swarm mode" in harness.coordinator.session.config.system_prompt
        status = await harness.router.run("/swarm status")
        assert "backend" in status.message
    finally:
        await harness.close()


async def test_reload_never_grants_tools_outside_the_profile_allowlist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    narrow = frozenset({"read", "swarm", "post_message", "read_board", "swarm_wait"})
    harness = await _start(tmp_path, tools=narrow)
    try:
        assert not harness.tool_names() & {"bash", "write", "edit"}

        await harness.router.run("/swarm ship it")
        await harness.router.run("/reload")

        assert "swarm" in harness.tool_names()
        assert not harness.tool_names() & {"bash", "write", "edit"}
    finally:
        await harness.close()


async def test_swarm_never_mounts_tools_the_profile_excludes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    harness = await _start(tmp_path, tools=frozenset({"read", "swarm"}))
    try:
        await harness.router.run("/swarm ship it")

        assert harness.swarm_tools() <= {"swarm"}
        for name in ("post_message", "read_board", "swarm_wait"):
            assert name not in harness.tool_names()
        await harness.router.run("/reload")
        for name in ("post_message", "read_board", "swarm_wait"):
            assert name not in harness.tool_names()
    finally:
        await harness.close()


# --- stop --------------------------------------------------------------------


async def test_stop_unregisters_tools_and_unblocks_session_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    harness = await _start(tmp_path)
    try:
        await harness.router.run("/swarm ship it")
        await harness.add_worker()

        stopped = await harness.router.run("/swarm stop")
        assert "stopped" in stopped.message.lower()
        assert harness.swarm_tools() == set()
        assert "Swarm mode" not in harness.coordinator.session.config.system_prompt
        assert harness.host.services == []

        again = await harness.router.run("/swarm stop")
        assert "no active swarm" in again.message.lower()

        fresh = await harness.router.run("/new")
        assert harness.coordinator.record.meta.id != harness.session_id
        assert fresh.message
    finally:
        await harness.close()


# --- compose -----------------------------------------------------------------


async def test_compose_does_not_leak_into_the_board(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    harness = await _start(tmp_path)
    try:
        await harness.router.run("/swarm ship it")
        board_before = list(_binding(harness.coordinator).service.board.messages)

        composed = await harness.router.run("/compose write the docs")
        assert composed.prompt == "write the docs"

        board_after = _binding(harness.coordinator).service.board.messages
        assert board_after == board_before
        assert harness.coordinator.session.tools.names().count("swarm") == 1

        again = await harness.router.run("/swarm ship it twice")
        assert again.prompt == "ship it twice"
        assert harness.coordinator.session.config.system_prompt.count("Swarm mode") == 1
    finally:
        await harness.close()


# --- session isolation -------------------------------------------------------


async def test_internal_workers_are_hidden_from_session_listings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    harness = await _start(tmp_path)
    try:
        await harness.router.run("/swarm ship it")
        worker_id = await harness.add_worker()

        assert worker_id not in {meta.id for meta in harness.store.list()}
        newest = harness.store.newest()
        assert newest is not None and newest.id != worker_id
        assert worker_id not in {meta.id for meta in harness.store.list_sessions()}

        internal = {
            meta.id: meta
            for meta in harness.store.list(include_internal=True)
            if meta.internal
        }
        assert worker_id in internal
        assert internal[worker_id].swarm_id == harness.session_id
        assert internal[worker_id].owner_session_id == harness.session_id

        worker = harness.host.get_session(worker_id)
        assert worker is not None

        resumed = await harness.router.run(f"/resume {worker_id}")
        assert "internal" in resumed.message.lower() or "worker" in (
            resumed.message.lower()
        )
        assert harness.coordinator.record.meta.id == harness.session_id
    finally:
        await harness.close()


async def test_continue_reopens_the_user_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    harness = await _start(tmp_path)
    try:
        await harness.router.run("/swarm ship it")
        await harness.add_worker()

        rebuilt = build_app_runtime(
            harness.workspace, store=harness.store, continue_latest=True
        )
        assert rebuilt.record.meta.id == harness.session_id
        assert rebuilt.record.meta.internal is False
    finally:
        await harness.close()


def test_legacy_tape_without_isolation_fields_stays_visible(tmp_path: Path) -> None:
    store = FileTapeStore(tmp_path / "sessions")
    legacy = store.sessions_dir / "20200101-000000-abcd.jsonl"
    legacy.write_text(
        json.dumps(
            {
                "kind": "SESSION_META",
                "meta": {
                    "id": "20200101-000000-abcd",
                    "title": "Legacy",
                    "cwd": str(tmp_path),
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )

    meta = store.load("20200101-000000-abcd").meta

    assert meta.internal is False
    assert meta.swarm_id is None
    assert meta.owner_session_id is None
    assert "20200101-000000-abcd" in {m.id for m in store.list()}
    assert store.newest() is not None


# --- blocked commands --------------------------------------------------------


@pytest.mark.parametrize("line", BLOCKED)
async def test_session_commands_refuse_while_a_swarm_is_active(
    line: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    harness = await _start(tmp_path)
    try:
        await harness.router.run("/swarm ship it")
        session_before = harness.coordinator.record.meta.id
        entries_before = len(harness.coordinator.session.tape.entries)

        result = await harness.router.run(line)

        assert "/swarm stop" in result.message
        assert harness.coordinator.record.meta.id == session_before
        assert len(harness.coordinator.session.tape.entries) == entries_before

        await harness.router.run("/swarm stop")
        retried = await harness.router.run(line)
        assert "/swarm stop" not in retried.message
    finally:
        await harness.close()


# --- server dispatcher -------------------------------------------------------


def _server(harness: _Harness) -> SessionManager:
    async def dispatch(runtime: Any, text: str, _host: Any) -> Any:
        return await SlashCommandRouter(
            runtime,
            auto_deny,
            host=harness.host,
            active_session_id=runtime.record.meta.id,
        ).run(text)

    return SessionManager(
        harness.workspace,
        store=harness.store,
        session_factory=lambda ws, **kwargs: build_app_runtime(
            ws,
            profile=_swarm_profile(
                harness.workspace, frozenset({"read", *SWARM_TOOL_SET})
            ),
            **kwargs,
        ),
        command_dispatcher=dispatch,
        host=harness.host,
    )


def _user_texts(harness: _Harness, session_id: str) -> list[str]:
    session = harness.host.open_session(session_id)
    return [
        entry.payload["content"]
        for entry in session.record.tape.entries
        if entry.kind_value == "user"
    ]


async def test_server_swarm_status_never_calls_the_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    harness = await _start(tmp_path)
    try:
        manager = _server(harness)
        result = await manager.handle(
            Envelope(channel="acp", chat_id="c1", content="/swarm status")
        )

        assert result.command_result is not None
        assert "swarm" in result.command_result.message.lower()
        assert result.loop_result is None
        assert harness.provider.calls == []
        assert _user_texts(harness, result.admission.session_id) == []
    finally:
        await harness.close()


async def test_server_swarm_board_is_never_queued_as_model_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    provider = _Provider()
    provider.gate = asyncio.Event()
    harness = await _start(tmp_path, provider=provider)
    query: asyncio.Task[Any] | None = None
    try:
        await harness.router.run("/swarm ship it")
        manager = _server(harness)
        busy = asyncio.create_task(
            manager.handle(Envelope(channel="acp", chat_id="c1", content="hello"))
        )
        async with asyncio.timeout(10):
            await provider.entered.wait()

        query = asyncio.create_task(
            manager.handle(
                Envelope(channel="acp", chat_id="c1", content="/swarm board")
            )
        )
        done, _pending = await asyncio.wait({query}, timeout=2.0)
        assert done, "read-only /swarm board must answer while the session is busy"

        answered = query.result()
        assert answered.command_result is not None
        assert answered.command_result.message
        assert provider.calls and len(provider.calls) == 1

        provider.gate.set()
        async with asyncio.timeout(10):
            await busy

        session_id = answered.admission.session_id
        assert "/swarm board" not in _user_texts(harness, session_id)
        assert not any(
            "/swarm board" in str(getattr(message, "content", ""))
            for batch in provider.calls
            for message in batch
        )
    finally:
        if query is not None and not query.done():
            query.cancel()
            with pytest.raises(asyncio.CancelledError):
                await query
        if provider.gate is not None:
            provider.gate.set()
        await harness.close()

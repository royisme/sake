import asyncio
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import acp
import pytest
from acp import schema

from sake.agent.harness import AdmissionDecision, auto_deny
from sake.agent.loop import LoopStatus
from sake.app.build import build_app_runtime
from sake.app.commands import SlashCommandRouter
from sake.host import HostTurnResult
from sake.host.context import bind_session
from sake.host.types import Source
from sake.provider.exceptions import APIConnectionError
from sake.provider.types import (
    ChatCompletionMessageToolCall,
    Choice,
    CompletionResponse,
    FinishReason,
    Function,
    Message,
    MessageInput,
    Role,
    StreamError,
    StreamEvent,
)
from sake.server import (
    AcpChannel,
    Envelope,
    SessionManager,
)
from sake.server.render import render_loop_result, render_text
from sake.session import FileTapeStore


class FakeProvider:
    """Streams a fixed reply, mirroring tests/test_app_runtime.py."""

    def __init__(self, responses: list[CompletionResponse]) -> None:
        from sake.provider.types.provider_config import ProviderConfig

        self.responses = responses
        self.config = ProviderConfig()

    async def create_chat_completion(
        self,
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> CompletionResponse:
        return self.responses.pop(0)

    async def stream_chat_completion(
        self,
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamEvent]:
        yield StreamEvent(type="text", delta="hi there")
        yield StreamEvent(type="done", response=self.responses.pop(0))

    def request_options(self, **_kwargs: Any) -> dict[str, Any]:
        return {}


def _response(content: str) -> CompletionResponse:
    return CompletionResponse(
        choices=[
            Choice(
                finish_reason=FinishReason.STOP,
                message=Message(role=Role.ASSISTANT, content=content),
            ),
        ],
    )


def _tool_response(
    tool_call: ChatCompletionMessageToolCall,
) -> CompletionResponse:
    return CompletionResponse(
        choices=[
            Choice(
                finish_reason=FinishReason.TOOL_CALLS,
                message=Message(
                    role=Role.ASSISTANT,
                    content="using tool",
                    tool_calls=[tool_call],
                ),
            ),
        ],
    )


def _tool_call(
    call_id: str,
    name: str,
    arguments: str,
) -> ChatCompletionMessageToolCall:
    return ChatCompletionMessageToolCall(
        id=call_id,
        type="function",
        function=Function(name=name, arguments=arguments),
    )


async def _dispatch_command(runtime: Any, text: str, _host: Any) -> Any:
    """Test-side command dispatcher, mirroring what ``cli.py serve`` injects."""
    return await SlashCommandRouter(runtime, auto_deny).run(text)


def _manager(tmp_path: Path, replies: int = 1) -> SessionManager:
    return SessionManager(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=FakeProvider([_response("hi there") for _ in range(replies)]),
        session_factory=build_app_runtime,
        command_dispatcher=_dispatch_command,
    )


# --- render (pure) -----------------------------------------------------------


def test_render_text_drops_empty_and_tags_kind() -> None:
    inbound = Envelope(channel="acp", chat_id="c1", session_id="s1", content="x")
    assert render_text(inbound, "") == []
    out = render_text(inbound, "hello", kind="assistant")
    assert out[0].content == "hello"
    assert out[0].metadata == {"kind": "assistant"}
    assert out[0].session_id == "s1"


def test_render_loop_result_completed_vs_error() -> None:
    inbound = Envelope(channel="acp", chat_id="c1", content="x")
    from sake.agent.loop import LoopResult

    done = render_loop_result(
        inbound,
        LoopResult(status=LoopStatus.COMPLETED, steps=[], assistant_text="done"),
    )
    assert done[0].content == "done"
    err = render_loop_result(
        inbound,
        LoopResult(
            status=LoopStatus.PROVIDER_ERROR,
            steps=[],
            assistant_text="",
            error="boom",
        ),
    )
    assert err[0].content == "error: boom"
    assert err[0].metadata == {"kind": "error"}


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (LoopStatus.COMPLETED, "end_turn"),
        (LoopStatus.MAX_STEPS, "max_turn_requests"),
        (LoopStatus.CANCELLED, "cancelled"),
        (LoopStatus.PROVIDER_ERROR, "end_turn"),
        (LoopStatus.TOOL_ERROR, "end_turn"),
    ],
)
def test_stop_reason_maps_every_loop_status(status: LoopStatus, expected: str) -> None:
    """No status may report ``refusal``: a provider outage or tool crash is not
    the agent declining the request, and its error text is already streamed."""
    from sake.server.acp import _stop_reason

    assert _stop_reason(status) == expected
    assert _stop_reason(status) != "refusal"


# --- SessionManager turn pipeline -------------------------------------------


@pytest.mark.asyncio
async def test_resolve_session_defaults_to_profile_channel_chat(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    env = Envelope(channel="acp", chat_id="a/b", content="x")
    assert manager.resolve_session(env) == f"{tmp_path.name}:acp:a%2Fb"
    explicit = Envelope(channel="acp", chat_id="x", session_id="given", content="x")
    assert manager.resolve_session(explicit) == "given"


def test_resolve_session_keeps_slash_and_underscore_chats_distinct(
    tmp_path: Path,
) -> None:
    """``a/b`` and ``a_b`` must not collide into one tape/goal/run state."""
    manager = _manager(tmp_path)
    slash = manager.resolve_session(
        Envelope(channel="telegram", chat_id="a/b", content="x")
    )
    underscore = manager.resolve_session(
        Envelope(channel="telegram", chat_id="a_b", content="x")
    )
    assert slash != underscore
    assert slash == f"{tmp_path.name}:telegram:a%2Fb"


@pytest.mark.asyncio
async def test_handle_runs_turn_and_renders_assistant(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    result = await manager.handle(Envelope(channel="acp", chat_id="c1", content="yo"))
    assert result.admission.decision == AdmissionDecision.PROCESS
    assert result.loop_result is not None
    assert result.loop_result.status == LoopStatus.COMPLETED
    assert any("hi there" in e.content for e in result.envelopes)


@pytest.mark.asyncio
async def test_handle_exposes_loop_result_to_shared_host(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    captured: list[HostTurnResult] = []
    original_submit = manager.host.submit

    async def capture_submit(*args: Any, on_turn: Any, **kwargs: Any):
        async def capture(ctx: object) -> HostTurnResult:
            result = await on_turn(ctx)
            captured.append(result)
            return result

        return await original_submit(*args, on_turn=capture, **kwargs)

    manager.host.submit = capture_submit  # type: ignore[method-assign]

    result = await manager.handle(Envelope(channel="acp", chat_id="c1", content="yo"))

    assert result.loop_result is not None
    assert captured[0].loop_result is result.loop_result


@pytest.mark.asyncio
async def test_envelope_source_threads_to_host_turn_context(
    tmp_path: Path,
) -> None:
    """Envelope.source reaches HostTurnContext.source end-to-end (C-R Slice 1).

    The cron origin must propagate Envelope → SessionManager.handle → host.submit
    → HostTurnContext.source, so the turn body can gate reactions on it. Asserts
    the threading, not any downstream effect.
    """
    manager = _manager(tmp_path)
    seen: list[Source] = []
    original_submit = manager.host.submit

    async def capture_submit(*args: Any, on_turn: Any, **kwargs: Any):
        async def capture(ctx: object) -> HostTurnResult:
            seen.append(getattr(ctx, "source", None))
            return await on_turn(ctx)

        return await original_submit(*args, on_turn=capture, **kwargs)

    manager.host.submit = capture_submit  # type: ignore[method-assign]

    await manager.handle(
        Envelope(channel="acp", chat_id="c1", content="yo", source=Source.CRON)
    )

    assert seen == [Source.CRON]


@pytest.mark.asyncio
async def test_envelope_default_source_is_user(tmp_path: Path) -> None:
    """An Envelope built without an explicit source is user (back-compat)."""
    manager = _manager(tmp_path)
    seen: list[Source] = []
    original_submit = manager.host.submit

    async def capture_submit(*args: Any, on_turn: Any, **kwargs: Any):
        async def capture(ctx: object) -> HostTurnResult:
            seen.append(getattr(ctx, "source", None))
            return await on_turn(ctx)

        return await original_submit(*args, on_turn=capture, **kwargs)

    manager.host.submit = capture_submit  # type: ignore[method-assign]

    await manager.handle(Envelope(channel="acp", chat_id="c1", content="yo"))

    assert seen == [Source.USER]


@pytest.mark.asyncio
async def test_handle_empty_content_is_noop(tmp_path: Path) -> None:
    manager = _manager(tmp_path, replies=0)
    result = await manager.handle(Envelope(channel="acp", chat_id="c1", content="  "))
    assert result.envelopes == []
    assert result.loop_result is None


@pytest.mark.asyncio
async def test_handle_slash_command_renders_command_message(tmp_path: Path) -> None:
    manager = _manager(tmp_path, replies=0)
    result = await manager.handle(
        Envelope(channel="acp", chat_id="c1", content="/help")
    )
    assert result.command_result is not None
    assert result.envelopes  # the command emitted a message


# --- ACP JSON-RPC channel ----------------------------------------------------


class FakeClient:
    """Records outbound session updates; answers permission requests.

    Stands in for the SDK ``Client`` the connection would inject via
    ``on_connect``. ``outcome`` may be a ``RequestPermissionResponse`` or an
    async callable (e.g. one that hangs to exercise the timeout path).
    """

    def __init__(self, outcome: Any = None) -> None:
        self.updates: list[tuple[str, Any]] = []
        self.permission_requests: list[tuple[list[Any], str, Any]] = []
        self._outcome = outcome

    async def session_update(self, *, session_id: str, update: Any) -> None:
        self.updates.append((session_id, update))

    async def request_permission(
        self, *, options: list[Any], session_id: str, tool_call: Any
    ) -> Any:
        self.permission_requests.append((options, session_id, tool_call))
        if callable(self._outcome):
            return await self._outcome()
        return self._outcome


def _channel(tmp_path: Path, replies: int = 1, client: Any = None) -> AcpChannel:
    channel = AcpChannel(
        default_workspace=tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=FakeProvider([_response("hi there") for _ in range(replies)]),
        session_factory=build_app_runtime,
    )
    if client is not None:
        channel.agent.on_connect(client)
    return channel


def _selected(option_id: str) -> Any:
    return schema.RequestPermissionResponse(
        outcome=schema.AllowedOutcome(outcome="selected", option_id=option_id)
    )


@pytest.mark.asyncio
async def test_initialize_advertises_agent(tmp_path: Path) -> None:
    channel = _channel(tmp_path, replies=0)
    resp = await channel.agent.initialize(protocol_version=1)
    assert resp.protocol_version == 1
    assert resp.agent_info.name == "sake"
    assert resp.agent_capabilities.prompt_capabilities.embedded_context is True


# --- layering gate: server/ must not import sake.app at module top -----------
# The reverse dependency (server → app) was the front-end-structure.md pain.
# ``sake serve`` injects the composition root + command dispatcher instead.
# This guards against regressions by parsing the AST: function-local lazy
# imports (the fallback path) and docstring/comment mentions are allowed, but
# a top-level ``import sake.app`` / ``from sake.app import ...`` must fail.


def test_server_modules_have_no_top_level_sake_app_import() -> None:
    import ast
    from pathlib import Path as _Path

    server_dir = _Path(__file__).resolve().parents[1] / "src" / "sake" / "server"
    offenders: list[str] = []
    for src in sorted(server_dir.glob("*.py")):
        tree = ast.parse(src.read_text(), filename=str(src))
        for node in ast.iter_child_nodes(tree):  # module-top only
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "sake.app" or alias.name.startswith("sake.app."):
                        offenders.append(
                            f"{src.name}:{node.lineno} import {alias.name}"
                        )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod == "sake.app" or mod.startswith("sake.app."):
                    names = ", ".join(a.name for a in node.names)
                    offenders.append(
                        f"{src.name}:{node.lineno} from {mod} import {names}"
                    )
    assert not offenders, (
        "server/ must not import sake.app at module top:\n" + "\n".join(offenders)
    )


def test_importing_server_does_not_pull_in_textual() -> None:
    # Edge 2 regression: the ask contract (AskUser/auto_deny) lives in
    # agent/harness/ask.py, not app/ask.py, so importing the server for headless
    # `sake serve` must not drag the Textual UI framework into the process. If
    # this fails, something re-introduced a `sake.app.ask`-style import.
    import subprocess
    import sys

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sake.server.session, sys;"
            " sys.exit(1 if 'textual' in sys.modules else 0)",
        ],
        capture_output=True,
    )
    assert proc.returncode == 0, "importing sake.server.session loaded textual"


@pytest.mark.asyncio
async def test_new_session_requires_absolute_cwd(tmp_path: Path) -> None:
    channel = _channel(tmp_path, replies=0)
    with pytest.raises(acp.RequestError):
        await channel.agent.new_session(cwd="rel")
    ok = await channel.agent.new_session(cwd=str(tmp_path))
    assert ok.session_id


@pytest.mark.asyncio
async def test_prompt_streams_chunks_and_returns_stop_reason(tmp_path: Path) -> None:
    client = FakeClient()
    channel = _channel(tmp_path, replies=1, client=client)
    new = await channel.agent.new_session(cwd=str(tmp_path))
    resp = await channel.agent.prompt(
        prompt=[acp.schema.TextContentBlock(type="text", text="hello")],
        session_id=new.session_id,
    )
    assert resp.stop_reason == "end_turn"
    streamed = "".join(update.content.text for _, update in client.updates)
    assert "hi there" in streamed


# --- owner approval: ACP session/request_permission round-trip ----------------


def _approval_question():
    from sake.agent.harness.ask import Choice, Question

    return Question(
        prompt="Allow tool `bash`?",
        options=[
            Choice(label="Allow once", value="once"),
            Choice(label="Allow always", value="always"),
            Choice(label="Deny", value="deny"),
        ],
    )


@pytest.mark.asyncio
async def test_request_permission_round_trip_returns_selected(tmp_path: Path) -> None:
    client = FakeClient(outcome=_selected("always"))
    channel = _channel(tmp_path, replies=0, client=client)
    owner = (await channel.agent.new_session(cwd=str(tmp_path))).session_id

    with bind_session(owner):
        assert await channel.agent._ask_owner(_approval_question()) == "always"

    assert len(client.permission_requests) == 1, "the owner was never asked"
    options, session_id, _tool_call = client.permission_requests[0]
    assert session_id == owner
    assert [o.option_id for o in options] == ["once", "always", "deny"]


@pytest.mark.asyncio
async def test_request_permission_cancel_denies(tmp_path: Path) -> None:
    denied = schema.RequestPermissionResponse(
        outcome=schema.DeniedOutcome(outcome="cancelled")
    )
    client = FakeClient(outcome=denied)
    channel = _channel(tmp_path, replies=0, client=client)
    owner = (await channel.agent.new_session(cwd=str(tmp_path))).session_id

    with bind_session(owner):
        assert await channel.agent._ask_owner(_approval_question()) == "deny"
    assert len(client.permission_requests) == 1


@pytest.mark.asyncio
async def test_request_permission_timeout_denies(tmp_path: Path) -> None:
    async def _hang() -> Any:
        await asyncio.Event().wait()  # never resolves

    client = FakeClient(outcome=_hang)
    channel = AcpChannel(
        default_workspace=tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=FakeProvider([]),
        session_factory=build_app_runtime,
        permission_timeout=0.01,
    )
    channel.agent.on_connect(client)
    owner = (await channel.agent.new_session(cwd=str(tmp_path))).session_id

    # request_permission never returns -> wait_for times out -> auto_deny.
    with bind_session(owner):
        assert await channel.agent._ask_owner(_approval_question()) == "deny"
    assert len(client.permission_requests) == 1


@pytest.mark.asyncio
async def test_ask_owner_without_active_session_denies(tmp_path: Path) -> None:
    client = FakeClient(outcome=_selected("always"))
    channel = _channel(tmp_path, replies=0, client=client)
    # No ACP session was created and no session binding is active: there is no
    # owner to route to, so the prompt must fail closed without reaching a peer.
    assert await channel.agent._ask_owner(_approval_question()) == "deny"
    assert client.permission_requests == []


def test_acp_wires_ask_owner_into_manager(tmp_path: Path) -> None:
    channel = _channel(tmp_path, replies=0)
    manager = channel.agent._manager_for(tmp_path)
    assert manager.ask_user == channel.agent._ask_owner


@pytest.mark.asyncio
async def test_acp_runtime_tool_approval_uses_approval_request_event(
    tmp_path: Path,
) -> None:
    provider = FakeProvider(
        [
            _tool_response(
                _tool_call(
                    "call_1",
                    "write",
                    '{"path": "approved.txt", "content": "ok"}',
                )
            ),
            _response("done"),
        ]
    )
    client = FakeClient(outcome=_selected("once"))
    channel = AcpChannel(
        default_workspace=tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=provider,
        session_factory=build_app_runtime,
    )
    channel.agent.on_connect(client)
    new = await channel.agent.new_session(cwd=str(tmp_path))

    result = await channel.agent.prompt(
        prompt=[acp.schema.TextContentBlock(type="text", text="write it")],
        session_id=new.session_id,
    )

    assert result.stop_reason == "end_turn"
    assert client.permission_requests  # approval was requested via the client
    assert (tmp_path / "approved.txt").read_text(encoding="utf-8") == "ok"


def test_prompt_text_flattens_blocks() -> None:
    from sake.server.acp import _prompt_text

    text = _prompt_text(
        [
            {"type": "text", "text": "a"},
            {"type": "resource", "resource": {"uri": "file://x", "text": "body"}},
            {"type": "resource_link", "uri": "file://y", "name": "y"},
            {"type": "image"},  # ignored
        ]
    )
    assert "a" in text and "body" in text and "file://y" in text


@pytest.mark.asyncio
async def test_dispatch_sends_agent_message_chunk(tmp_path: Path) -> None:
    client = FakeClient()
    channel = _channel(tmp_path, replies=0, client=client)
    await channel.dispatch(
        Envelope(channel="acp", chat_id="s1", session_id="s1", content="ping")
    )
    _session_id, update = client.updates[0]
    assert update.session_update == "agent_message_chunk"
    assert update.content.text == "ping"
    # no session_id or empty content => nothing sent
    await channel.dispatch(Envelope(channel="acp", chat_id="x", content=""))
    assert len(client.updates) == 1


@pytest.mark.asyncio
async def test_acp_retry_starts_a_new_message_after_partial_text(
    tmp_path: Path,
) -> None:
    class RetryingProvider(FakeProvider):
        failed = False

        async def stream_chat_completion(
            self,
            messages: list[MessageInput],
            model: str | None = None,
            **kwargs: Any,
        ) -> AsyncIterator[StreamEvent]:
            if not self.failed:
                self.failed = True
                yield StreamEvent(type="text", delta="partial text")
                yield StreamEvent(
                    type="error",
                    error=StreamError.from_exception(
                        APIConnectionError("connection lost", retry_after_seconds=0)
                    ),
                )
                return
            async for event in super().stream_chat_completion(
                messages, model, **kwargs
            ):
                yield event

    client = FakeClient()
    channel = AcpChannel(
        default_workspace=tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=RetryingProvider([_response("hi there")]),
        session_factory=build_app_runtime,
    )
    channel.agent.on_connect(client)
    try:
        new = await channel.agent.new_session(cwd=str(tmp_path))
        result = await channel.agent.prompt(
            prompt=[schema.TextContentBlock(type="text", text="hello")],
            session_id=new.session_id,
            message_id="initial",
        )
    finally:
        await channel.stop()

    assert result.stop_reason == "end_turn"
    partial, notice, completed = [update for _, update in client.updates]
    assert partial.content.text == "partial text"
    assert partial.message_id == "initial"
    assert "Retrying" in notice.content.text
    assert completed.content.text == "hi there"
    assert len({partial.message_id, notice.message_id, completed.message_id}) == 3


@pytest.mark.asyncio
async def test_cancel_marks_session_cancelled(tmp_path: Path) -> None:
    channel = _channel(tmp_path, replies=1, client=FakeClient())
    new = await channel.agent.new_session(cwd=str(tmp_path))
    await channel.agent.cancel(new.session_id)
    resp = await channel.agent.prompt(
        prompt=[acp.schema.TextContentBlock(type="text", text="hello")],
        session_id=new.session_id,
    )
    assert resp.stop_reason == "cancelled"


# --- C-H1: SessionManager delegates to AgentHost -----------------------------
# Phase C-H1 makes the server the first consumer of the shared host. The
# SessionManager keeps Envelope routing + rendering but delegates session and
# TurnManager ownership to an injected AgentHost — no duplicate registry.


def _host_manager(tmp_path: Path, replies: int = 1) -> tuple[SessionManager, Any]:
    """Build a SessionManager backed by a real AgentHost over build_app_runtime."""
    from sake.app.build import build_app_runtime
    from sake.host import AgentHost, HostConfig

    store = FileTapeStore(tmp_path / "sessions")
    provider = FakeProvider([_response("hi there") for _ in range(replies)])
    host = AgentHost(
        workspace=tmp_path,
        store=store,
        provider=provider,
        session_factory=build_app_runtime,
        config=HostConfig(),
    )
    manager = SessionManager(
        tmp_path,
        store=store,
        provider=provider,
        host=host,
    )
    return manager, host


def test_session_manager_uses_injected_host(tmp_path: Path) -> None:
    manager, host = _host_manager(tmp_path)
    assert manager.host is host  # injected host retained


def test_session_manager_has_no_duplicate_registry(tmp_path: Path) -> None:
    # After delegation, SessionManager must not own its own _managers/_runtimes
    # dicts — the host owns session and TurnManager instances.
    manager = _manager(tmp_path)
    assert not hasattr(manager, "_managers")
    assert not hasattr(manager, "_runtimes")


@pytest.mark.asyncio
async def test_session_manager_routes_turn_through_host(tmp_path: Path) -> None:
    manager, host = _host_manager(tmp_path, replies=1)

    result = await manager.handle(
        Envelope(channel="acp", chat_id="c1", content="hello")
    )

    assert result.admission.decision == AdmissionDecision.PROCESS
    assert any("hi there" in e.content for e in result.envelopes)
    # The host, not SessionManager, now holds the loaded session.
    assert len(host.list_sessions()) == 1


def test_build_host_no_jobs_has_no_scheduler(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # C-S Slice 2: default (no configured jobs) → host carries no service.
    from sake import config

    monkeypatch.setattr(config, "effective_prefs", lambda _ws: config.Prefs())
    manager = _manager(tmp_path)
    assert manager.host.services == []


def test_build_host_configured_job_attaches_scheduler(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # C-S Slice 2: a configured job is wired onto the host as a Scheduler.
    from sake import config
    from sake.host.scheduler import Scheduler

    job = config.JobConfig(
        name="nudge",
        session_id="s1",
        prompt="continue",
        trigger="heartbeat",
        interval_seconds=60.0,
    )
    monkeypatch.setattr(
        config, "effective_prefs", lambda _ws: config.Prefs(scheduler_jobs=[job])
    )
    manager = SessionManager(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        session_factory=build_app_runtime,
    )
    assert len(manager.host.services) == 1
    assert isinstance(manager.host.services[0], Scheduler)


# --- C-P Slice 2 (b): SessionManager runs under one profile ------------------


def test_session_manager_profile_kwarg_sets_profile(tmp_path: Path) -> None:
    """Passing profile= kwarg overrides from_dir semantics."""
    from sake.profile import AgentProfile

    custom = AgentProfile(name="reviewer", workspace=tmp_path)
    manager = SessionManager(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        profile=custom,
        session_factory=build_app_runtime,
    )
    assert manager.profile is custom
    assert manager.profile.name == "reviewer"


def test_session_manager_no_profile_kwarg_uses_dir_name(tmp_path: Path) -> None:
    """Without profile= kwarg, SessionManager still namespaces by workspace dir name."""
    manager = SessionManager(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        session_factory=build_app_runtime,
    )
    assert manager.profile.name == tmp_path.name


def test_resolve_session_reflects_rich_profile_name(tmp_path: Path) -> None:
    """resolve_session namespaces by the profile name when profile= is passed."""
    from sake.profile import ProfileRegistry

    registry = ProfileRegistry.discover(tmp_path)
    reviewer = registry.get("reviewer")
    manager = SessionManager(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        profile=reviewer,
        session_factory=build_app_runtime,
    )
    env = Envelope(channel="acp", chat_id="chat1", content="hi")
    key = manager.resolve_session(env)
    assert key.startswith("reviewer:")


def test_session_manager_requires_session_factory(tmp_path: Path) -> None:
    """Without an injected session_factory (and no host), construction fails fast.

    Structural layering: the server must not resolve build_app_runtime via a
    lazy sake.app import — the composition root (cli.py serve) is required to
    inject it.
    """
    with pytest.raises(ValueError, match="session_factory is required"):
        SessionManager(tmp_path, store=FileTapeStore(tmp_path / "sessions"))


@pytest.mark.asyncio
async def test_session_manager_requires_command_dispatcher(tmp_path: Path) -> None:
    """Without an injected command_dispatcher, dispatching a slash command
    fails fast instead of resolving SlashCommandRouter via a lazy import."""
    manager = SessionManager(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=FakeProvider([]),
        session_factory=build_app_runtime,
    )
    with pytest.raises(ValueError, match="command_dispatcher is required"):
        await manager.handle(Envelope(channel="acp", chat_id="c1", content="/help"))


def test_session_manager_injected_factory_not_wrapped(tmp_path: Path) -> None:
    """An injected session_factory is NOT wrapped with functools.partial."""
    import functools

    def fake_factory(workspace, **kwargs):  # type: ignore[return]
        return None  # test double — never called in this test

    manager = SessionManager(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        session_factory=fake_factory,
    )
    # Injected factory is used as-is (not wrapped).
    assert manager.host.session_factory is fake_factory
    assert not isinstance(manager.host.session_factory, functools.partial)


# --- serve composition: one host, real cancel, timeout, project-scoped store ---


def _shared_host(tmp_path: Path, replies: int = 1) -> Any:
    from sake.host import AgentHost, HostConfig

    return AgentHost(
        workspace=tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=FakeProvider([_response("hi there") for _ in range(replies)]),
        session_factory=build_app_runtime,
        config=HostConfig(),
    )


def test_acp_reuses_injected_host_for_matching_workspace(tmp_path: Path) -> None:
    """``sake serve`` must run ONE AgentHost: the ACP agent reuses the injected
    host for its own workspace instead of building a second, never-started one.
    """
    host = _shared_host(tmp_path)
    channel = AcpChannel(
        default_workspace=tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=FakeProvider([_response("hi")]),
        session_factory=build_app_runtime,
        host=host,
    )
    manager = channel.agent._manager_for(tmp_path)
    assert manager.host is host
    assert channel.agent._own_hosts == []
    # ACP must own permission prompts on the shared host.
    assert host.ask_user == channel.agent._ask_owner


def test_acp_builds_tracked_host_for_other_workspace(tmp_path: Path) -> None:
    """A workspace the injected host does not cover gets its own host, tracked
    so the channel can start and stop it."""
    other = tmp_path / "other"
    other.mkdir()
    channel = AcpChannel(
        default_workspace=tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=FakeProvider([_response("hi")]),
        session_factory=build_app_runtime,
        host=_shared_host(tmp_path),
    )
    manager = channel.agent._manager_for(other)
    assert manager.host is not channel.agent._host
    assert manager.host in channel.agent._own_hosts


@pytest.mark.asyncio
async def test_acp_cancel_cancels_the_host_run(tmp_path: Path) -> None:
    """``session/cancel`` must actually cancel the running turn, not just mark
    the id — otherwise the turn keeps running (and billing) to completion."""
    host = _shared_host(tmp_path)
    cancelled: list[str] = []

    async def spy_cancel(session_id: str) -> None:
        cancelled.append(session_id)
        await AgentHost_cancel(host, session_id)

    from sake.host import AgentHost

    AgentHost_cancel = AgentHost.cancel
    channel = AcpChannel(
        default_workspace=tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=FakeProvider([_response("hi")]),
        session_factory=build_app_runtime,
        host=host,
    )
    new = await channel.agent.new_session(cwd=str(tmp_path))
    monkey = pytest.MonkeyPatch()
    try:
        monkey.setattr(host, "cancel", spy_cancel)
        await channel.agent.cancel(new.session_id)
    finally:
        monkey.undo()
    assert cancelled == [new.session_id]


@pytest.mark.asyncio
async def test_prompt_consumes_cancel_flag_on_command_turn(tmp_path: Path) -> None:
    """A cancel that lands on a command-only turn must not leak into the next
    prompt (which used to report itself as cancelled)."""
    channel = AcpChannel(
        default_workspace=tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=FakeProvider([]),
        session_factory=build_app_runtime,
        command_dispatcher=_dispatch_command,
    )
    new = await channel.agent.new_session(cwd=str(tmp_path))
    channel.agent._cancelled.add(new.session_id)
    result = await channel.agent.prompt(
        prompt=[acp.schema.TextContentBlock(type="text", text="/help")],
        session_id=new.session_id,
    )
    assert result.stop_reason == "end_turn"
    assert channel.agent._cancelled == set()


@pytest.mark.asyncio
async def test_handle_reports_timeout_instead_of_none(tmp_path: Path) -> None:
    """A turn that hits the host wall-clock budget returns a bare
    HostTurnResult; the manager must surface that, not hand None to channels."""
    manager = _manager(tmp_path)

    class _Submission:
        async def wait(self) -> Any:
            return HostTurnResult()

    async def fake_submit(*_args: Any, **_kwargs: Any) -> Any:
        return _Submission()

    monkey = pytest.MonkeyPatch()
    try:
        monkey.setattr(manager.host, "submit", fake_submit)
        result = await manager.handle(
            Envelope(channel="acp", chat_id="c1", session_id="s1", content="hello")
        )
    finally:
        monkey.undo()
    assert result.loop_result is None
    assert len(result.envelopes) == 1
    assert "timed out" in result.envelopes[0].content


def test_session_manager_store_is_project_scoped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A server and the TUI for one workspace must share session tapes."""
    from sake import config

    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    ws = tmp_path / "proj"
    ws.mkdir()
    manager = SessionManager(
        ws,
        provider=FakeProvider([]),
        session_factory=build_app_runtime,
        command_dispatcher=_dispatch_command,
    )
    assert manager.store.sessions_dir == config.project_dir(ws) / "sessions"


@pytest.mark.asyncio
async def test_acp_shared_host_starts_exactly_once(tmp_path: Path) -> None:
    """ServerHost starts the shared host; ACP's first-prompt start is a no-op."""
    from sake.host import AgentHost, HostConfig
    from sake.server.acp import _SakeAgent

    class _CountingService:
        def __init__(self) -> None:
            self.starts = 0
            self.stops = 0

        async def start(self, host: object) -> None:
            self.starts += 1

        async def stop(self) -> None:
            self.stops += 1

    host = AgentHost(
        workspace=tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        session_factory=build_app_runtime,
        config=HostConfig(),
    )
    svc = _CountingService()
    host.services.append(svc)
    await host.start()  # what ServerHost does before the first prompt

    agent = _SakeAgent(
        default_workspace=tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=None,
        session_factory=build_app_runtime,
        command_dispatcher=None,
        permission_timeout=1.0,
        host=host,
    )
    manager = agent._manager_for(tmp_path)
    assert manager.host is host  # the injected shared host is reused

    await agent._ensure_started(manager)
    await agent._ensure_started(manager)

    assert svc.starts == 1  # no duplicate service start from ACP
    await host.stop()
    assert svc.stops == 1


@pytest.mark.asyncio
async def test_server_session_cancelled_turn_when_only_submission_cancelled(
    tmp_path: Path,
) -> None:
    from sake.host import HostSubmission

    manager = _manager(tmp_path)
    child = asyncio.create_task(asyncio.sleep(3600))
    child.cancel()

    async def _submit(*args: Any, **kwargs: Any) -> HostSubmission:
        return HostSubmission(child)

    manager.host.submit = _submit  # type: ignore[method-assign]
    result = await manager.handle(Envelope(channel="acp", chat_id="c1", content="yo"))
    assert result.admission.decision == AdmissionDecision.PROCESS
    assert any(
        e.content == "Turn cancelled." and e.metadata.get("kind") == "info"
        for e in result.envelopes
    )


@pytest.mark.asyncio
async def test_server_session_handle_reraises_when_caller_cancelled(
    tmp_path: Path,
) -> None:
    from sake.host import HostSubmission

    manager = _manager(tmp_path)
    child = asyncio.create_task(asyncio.sleep(3600))
    started = asyncio.Event()

    async def _submit(*args: Any, **kwargs: Any) -> HostSubmission:
        started.set()
        return HostSubmission(child)

    manager.host.submit = _submit  # type: ignore[method-assign]
    task = asyncio.create_task(
        manager.handle(Envelope(channel="acp", chat_id="c1", content="yo"))
    )
    await asyncio.wait_for(started.wait(), timeout=1.0)
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.gather(child, return_exceptions=True)

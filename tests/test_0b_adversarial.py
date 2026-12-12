"""Card 0-B adversarial tests: lifecycle, ownership, approval deadline, boundaries."""

import asyncio
import re
from collections import deque
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel

from sake import config
from sake.agent.loop import LoopStatus
from sake.agent.runtime import (
    ApprovalRequest,
    RuntimeConfig,
    RuntimeSession,
    ToolExecutionStatus,
)
from sake.agent.runtime.types import ToolPolicyRequest
from sake.agent.tools import (
    ToolDefinition,
    ToolOutput,
    ToolPermission,
    ToolRegistry,
    ToolSideEffect,
)
from sake.agent.tools.policy import PolicyDecision
from sake.app.build import build_app_runtime
from sake.app.tui.app import SakeApp
from sake.app.tui.dock_picker import DockPicker
from sake.host import AgentHost, HostConfig
from sake.host.lifecycle import HostLifecycle
from sake.host.scheduler import Job, Scheduler
from sake.provider.types import (
    ChatCompletionMessageToolCall,
    Function,
    StreamEvent,
)
from sake.server.acp import AcpChannel
from sake.server.host import ServerHost
from sake.session import FileTapeStore
from tests.test_architecture_boundaries import violations_in

SRC_ROOT = Path(__file__).resolve().parents[1] / "src" / "sake"

FORBIDDEN: dict[str, tuple[str, ...]] = {
    "agent": ("sake.capability", "sake.host", "sake.swarm", "sake.app", "sake.server"),
    "host": ("sake.swarm", "sake.app", "sake.server"),
    "swarm": ("sake.app", "sake.server"),
    "server": ("sake.app",),
}


async def _pump(rounds: int = 1) -> None:
    loop = asyncio.get_running_loop()
    for _ in range(rounds):
        await asyncio.wait({loop.create_future()}, timeout=0)


class _Service:
    """HostService recorder: `start` blocks on a gate, `stop` records order."""

    def __init__(self, name: str, order: list[str], *, fail: bool = False) -> None:
        self.name = name
        self.order = order
        self.fail = fail
        self.start_calls = 0
        self.stop_calls = 0
        self.enter = asyncio.Event()
        self.gate = asyncio.Event()

    async def start(self, host: object) -> None:
        self.start_calls += 1
        self.order.append(f"start:{self.name}")
        self.enter.set()
        await self.gate.wait()
        if self.fail:
            raise RuntimeError(f"{self.name} boom")

    async def stop(self) -> None:
        self.stop_calls += 1
        self.order.append(f"stop:{self.name}")


class _FakeSession:
    def __init__(self, workspace: Path, *, session_id: str | None = None) -> None:
        sid = session_id or "auto"
        self.session = SimpleNamespace(
            stream_sinks=[],
            tape=SimpleNamespace(append_event=self._record, events=[]),
        )
        self.record = SimpleNamespace(meta=SimpleNamespace(id=sid, updated=sid))
        self.steering_queue: deque[str] = deque()
        self.follow_up_queue: deque[str] = deque()
        self.submitted: list[str] = []
        self.fired = asyncio.Event()
        self.workspace = workspace
        self.goal = None

    def _record(self, event_type: str, data: dict) -> None:
        self.session.tape.events.append({"type": event_type, "data": data})

    def steer(self, text: str) -> None:
        self.steering_queue.append(text)

    def follow_up(self, text: str) -> None:
        self.follow_up_queue.append(text)

    async def submit_user(self, text: str) -> Any:
        self.submitted.append(text)
        self.fired.set()
        return SimpleNamespace(status=LoopStatus.COMPLETED)


def _host(tmp_path: Path, **config_kwargs: Any) -> tuple[AgentHost, FileTapeStore]:
    store = FileTapeStore(tmp_path / "sessions")

    def factory(workspace: Path, **kwargs: object) -> _FakeSession:
        sid = kwargs.get("session_id")
        assert isinstance(sid, str)
        if not (store.sessions_dir / f"{sid}.jsonl").exists():
            raise FileNotFoundError(sid)
        return _FakeSession(workspace, session_id=sid)

    host = AgentHost(
        workspace=tmp_path,
        store=store,
        session_factory=factory,
        config=HostConfig(**config_kwargs),
    )
    return host, store


def _count_lifecycle(
    monkeypatch: pytest.MonkeyPatch, starts: list[int], stops: list[int]
) -> None:
    original_start = AgentHost.start
    original_stop = AgentHost.stop

    async def start(self: AgentHost) -> None:
        starts.append(1)
        await original_start(self)

    async def stop(self: AgentHost) -> None:
        stops.append(1)
        await original_stop(self)

    monkeypatch.setattr(AgentHost, "start", start)
    monkeypatch.setattr(AgentHost, "stop", stop)


def _tui_config(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setattr(config, "effective_prefs", lambda _ws: config.Prefs())


async def test_host_start_and_stop_are_idempotent(tmp_path: Path) -> None:
    order: list[str] = []
    one, two = _Service("one", order), _Service("two", order)
    one.gate.set()
    two.gate.set()
    host, _ = _host(tmp_path)
    host.services.extend([one, two])

    await host.start()
    await host.start()
    assert [one.start_calls, two.start_calls] == [1, 1]

    await host.stop()
    await host.stop()
    assert [one.stop_calls, two.stop_calls] == [1, 1]
    assert order == ["start:one", "start:two", "stop:one", "stop:two"]
    assert host.lifecycle_state is HostLifecycle.STOPPED


async def test_concurrent_host_start_starts_each_service_once(tmp_path: Path) -> None:
    order: list[str] = []
    svc = _Service("only", order)
    host, _ = _host(tmp_path)
    host.services.append(svc)

    first = asyncio.create_task(host.start())
    second = asyncio.create_task(host.start())
    await asyncio.wait_for(svc.enter.wait(), timeout=5.0)
    try:
        await _pump(3)
        assert svc.start_calls == 1, "concurrent start() entered the service twice"
    finally:
        svc.gate.set()

    await asyncio.wait_for(asyncio.gather(first, second), timeout=5.0)
    assert svc.start_calls == 1


async def test_partial_start_failure_rolls_back_in_reverse_order(
    tmp_path: Path,
) -> None:
    order: list[str] = []
    one = _Service("one", order)
    two = _Service("two", order, fail=True)
    three = _Service("three", order)
    for svc in (one, two, three):
        svc.gate.set()
    host, _ = _host(tmp_path)
    host.services.extend([one, two, three])

    with pytest.raises(RuntimeError, match="two boom"):
        await host.start()

    assert order == ["start:one", "start:two", "stop:one"]
    assert three.start_calls == 0, "a service after the failure was started"
    assert host.lifecycle_state is HostLifecycle.STOPPED

    two.fail = False
    await host.start()
    assert three.start_calls == 0, "a failed host half-started on retry"
    assert one.start_calls == 1

    await host.stop()
    assert three.stop_calls == 0, "a never-started service was stopped"


async def test_scheduler_start_is_idempotent_and_fires_once_per_interval(
    tmp_path: Path,
) -> None:
    host, _ = _host(tmp_path)
    session = host.open_session("s1")
    assert isinstance(session, _FakeSession)
    release = asyncio.Semaphore(0)
    sleep_calls: list[int] = []

    async def fake_sleep(_seconds: float) -> None:
        sleep_calls.append(1)
        await release.acquire()

    job = Job(
        name="poke",
        session_id="s1",
        prompt="poke",
        trigger="interval",
        interval_seconds=5.0,
    )
    scheduler = Scheduler([job], sleep=fake_sleep)
    await scheduler.start(host)
    try:
        await scheduler.start(host)
        await _pump(5)
        assert len(sleep_calls) == 1, "a second start() spawned another tick loop"

        session.fired.clear()
        release.release()
        await asyncio.wait_for(session.fired.wait(), timeout=5.0)
        await _pump(5)
        assert session.submitted == ["poke"]

        session.fired.clear()
        release.release()
        await asyncio.wait_for(session.fired.wait(), timeout=5.0)
        await _pump(5)
        assert session.submitted == ["poke", "poke"]
    finally:
        await asyncio.wait_for(scheduler.stop(), timeout=5.0)

    after_stop = len(sleep_calls)
    await _pump(3)
    assert len(sleep_calls) == after_stop, "a tick loop survived stop()"


class _ChannelProxy:
    """Lifecycle channel that hands the test the server's stop event."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.entered = asyncio.Event()
        self.stop_event: asyncio.Event | None = None
        self.stop_calls = 0

    async def start(self, stop_event: asyncio.Event) -> None:
        self.stop_event = stop_event
        self.entered.set()
        await self.inner.start(stop_event)

    async def stop(self) -> None:
        self.stop_calls += 1
        await self.inner.stop()


async def test_acp_first_prompt_after_server_host_start_does_not_start_host_twice(
    tmp_path: Path,
) -> None:
    store = FileTapeStore(tmp_path / "sessions")
    order: list[str] = []
    svc = _Service("svc", order)
    svc.gate.set()
    host = AgentHost(
        workspace=tmp_path,
        store=store,
        session_factory=build_app_runtime,
        config=HostConfig(),
        services=[svc],
    )

    channel = AcpChannel(
        default_workspace=tmp_path,
        store=store,
        session_factory=build_app_runtime,
        host=host,
    )
    proxy = _ChannelProxy(channel)
    server = ServerHost(host, [proxy], install_signals=lambda *_: None)
    serve_task = asyncio.create_task(server.serve())
    try:
        await asyncio.wait_for(proxy.entered.wait(), timeout=5.0)
        assert svc.start_calls == 1

        response = await channel.agent.new_session(cwd=str(tmp_path))
        assert response.session_id
        assert svc.start_calls == 1, "ACP restarted the shared host's services"
    finally:
        assert proxy.stop_event is not None
        proxy.stop_event.set()
        await asyncio.wait_for(serve_task, timeout=5.0)

    assert svc.stop_calls == 1
    await channel.agent.stop_hosts()
    assert svc.stop_calls == 1, "ACP stopped a host it does not own"


async def test_tui_owned_host_starts_on_mount_and_stops_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _tui_config(monkeypatch, tmp_path)
    starts: list[int] = []
    stops: list[int] = []
    _count_lifecycle(monkeypatch, starts, stops)
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    app = SakeApp(runtime=runtime)

    async with app.run_test() as pilot:
        await pilot.pause()
        assert len(starts) == 1, "TUI did not start the host it built"
        assert stops == []

    assert len(stops) == 1, "TUI did not stop the host it built"


async def test_tui_injected_started_host_is_not_restarted_nor_neutered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _tui_config(monkeypatch, tmp_path)
    order: list[str] = []
    svc = _Service("svc", order)
    svc.gate.set()
    store = FileTapeStore(tmp_path / "sessions")
    host = AgentHost(
        workspace=tmp_path,
        store=store,
        session_factory=build_app_runtime,
        config=HostConfig(),
        services=[svc],
    )
    await host.start()
    assert svc.start_calls == 1

    app = SakeApp(host=host)
    async with app.run_test() as pilot:
        await pilot.pause()
        assert svc.start_calls == 1, "TUI double-started a caller-owned host"

    assert svc.stop_calls == 0, "TUI stopped a caller-owned host on unmount"

    await host.stop()
    assert svc.stop_calls == 1, "TUI left the caller's host unstoppable (stop neutered)"


class _CountingProvider:
    def __init__(self) -> None:
        from sake.provider.types.provider_config import ProviderConfig

        self.calls: list[list[Any]] = []
        self.config = ProviderConfig()

    async def create_chat_completion(
        self, messages: list[Any], model: str | None = None, **kwargs: Any
    ) -> Any:
        self.calls.append(list(messages))
        raise AssertionError("unexpected provider call")

    async def stream_chat_completion(
        self, messages: list[Any], model: str | None = None, **kwargs: Any
    ) -> AsyncIterator[StreamEvent]:
        self.calls.append(list(messages))
        raise AssertionError("unexpected provider call")
        yield StreamEvent(type="text", delta="")

    def request_options(self, **_kwargs: Any) -> dict[str, Any]:
        return {}


async def test_tui_mount_without_jobs_makes_zero_provider_calls_and_no_host_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _tui_config(monkeypatch, tmp_path)
    starts: list[int] = []
    stops: list[int] = []
    _count_lifecycle(monkeypatch, starts, stops)
    provider = _CountingProvider()
    store = FileTapeStore(tmp_path / "sessions")
    second = store.create(cwd=tmp_path, title="second")
    runtime = build_app_runtime(tmp_path, store=store, provider=provider)
    app = SakeApp(runtime=runtime)

    async with app.run_test() as pilot:
        await pilot.pause()
        assert provider.calls == [], "mount with no jobs called the provider"
        assert len(starts) == 1

        await pilot.app.submit_text("/new")
        assert provider.calls == []
        assert len(starts) == 1, "/new restarted the host"

        async def choose_second(_question: object) -> str | None:
            return second.meta.id

        monkeypatch.setattr(
            pilot.app.query_one(DockPicker), "ask_nullable", choose_second
        )
        await pilot.app.submit_text("/sessions")
        assert provider.calls == []
        assert len(starts) == 1, "/sessions restarted the host"


class _EchoInput(BaseModel):
    value: str


async def _echo_tool(input_data: BaseModel) -> ToolOutput:
    data = _EchoInput.model_validate(input_data.model_dump())
    return ToolOutput(content=data.value)


def _approval_session(
    tmp_path: Path, *, deadline: float | None = None
) -> RuntimeSession:
    registry = ToolRegistry(
        [
            ToolDefinition(
                name="echo_write",
                description="Echo with side-effect metadata.",
                input_model=_EchoInput,
                handler=_echo_tool,
                side_effect=ToolSideEffect.WRITE,
                permission=ToolPermission.WRITE_WORKSPACE,
            )
        ]
    )

    def require_approval(_request: ToolPolicyRequest) -> PolicyDecision:
        return PolicyDecision(
            allowed=True,
            reason="approval required",
            metadata={"approval_required": True},
        )

    if deadline is None:
        return RuntimeSession.create(tmp_path, tools=registry, policy=require_approval)
    short = RuntimeConfig(workspace=tmp_path).model_copy(
        update={"approval_timeout_seconds": deadline}
    )
    return RuntimeSession(short, registry, policy=require_approval)


def _tool_call(call_id: str) -> ChatCompletionMessageToolCall:
    return ChatCompletionMessageToolCall(
        id=call_id,
        type="function",
        function=Function(name="echo_write", arguments='{"value": "x"}'),
    )


async def test_approval_denies_when_resolver_raises_or_is_absent(
    tmp_path: Path,
) -> None:
    raising = _approval_session(tmp_path)

    def boom(_event: ApprovalRequest) -> None:
        raise ValueError("handler boom")

    raising.bus.subscribe(boom, event_type=ApprovalRequest)
    batch = await asyncio.wait_for(
        raising.execute_tool_calls([_tool_call("c1")]), timeout=1.0
    )
    assert batch.results[0].status == ToolExecutionStatus.DENIED
    assert raising.bus.errors

    absent = _approval_session(tmp_path)
    batch = await asyncio.wait_for(
        absent.execute_tool_calls([_tool_call("c2")]), timeout=1.0
    )
    assert batch.results[0].status == ToolExecutionStatus.DENIED


async def test_approval_deadline_covers_emit_and_the_wait(tmp_path: Path) -> None:
    hanging = _approval_session(tmp_path, deadline=0.05)
    never = asyncio.Event()

    async def stall(_event: ApprovalRequest) -> None:
        await never.wait()

    hanging.bus.subscribe(stall, event_type=ApprovalRequest)
    batch = await asyncio.wait_for(
        hanging.execute_tool_calls([_tool_call("c1")]), timeout=2.0
    )
    assert batch.results[0].status == ToolExecutionStatus.DENIED

    silent = _approval_session(tmp_path, deadline=0.05)
    silent.bus.subscribe(lambda _event: None, event_type=ApprovalRequest)
    batch = await asyncio.wait_for(
        silent.execute_tool_calls([_tool_call("c2")]), timeout=2.0
    )
    assert batch.results[0].status == ToolExecutionStatus.DENIED


async def test_passive_observer_failure_does_not_break_approval(tmp_path: Path) -> None:
    session = _approval_session(tmp_path, deadline=0.05)
    seen: list[str] = []

    def boom(_event: ApprovalRequest) -> None:
        raise ValueError("observer boom")

    def resolver(event: ApprovalRequest) -> None:
        event.resolve("once")

    def tail(_event: ApprovalRequest) -> None:
        seen.append("tail-ran")

    session.bus.subscribe(boom, event_type=ApprovalRequest)
    session.bus.subscribe(resolver, event_type=ApprovalRequest)
    session.bus.subscribe(tail, event_type=ApprovalRequest)

    batch = await asyncio.wait_for(
        session.execute_tool_calls([_tool_call("c1")]), timeout=2.0
    )
    assert batch.results[0].status == ToolExecutionStatus.OK
    assert seen == ["tail-ran"]
    assert len(session.bus.errors) == 1


async def test_cancelled_approval_waiter_leaves_no_poisoned_state(
    tmp_path: Path,
) -> None:
    session = _approval_session(tmp_path)
    requests: list[ApprovalRequest] = []
    seen = asyncio.Event()

    async def stall(event: ApprovalRequest) -> None:
        requests.append(event)
        seen.set()
        await asyncio.Event().wait()

    unsubscribe = session.bus.subscribe(stall, event_type=ApprovalRequest)
    task = asyncio.create_task(session.execute_tool_calls([_tool_call("c1")]))
    await asyncio.wait_for(seen.wait(), timeout=2.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=2.0)

    unsubscribe()
    requests[0].resolve("once")

    session.bus.subscribe(
        lambda event: event.resolve("once"), event_type=ApprovalRequest
    )
    batch = await asyncio.wait_for(
        session.execute_tool_calls([_tool_call("c2")]), timeout=2.0
    )
    assert batch.results[0].status == ToolExecutionStatus.OK


def test_repo_layer_boundaries_are_clean() -> None:
    offenders: list[str] = []
    for path in sorted(SRC_ROOT.rglob("*.py")):
        parts = path.relative_to(SRC_ROOT).parts
        if len(parts) < 2:
            continue
        for violation in violations_in(path.read_text(), package=f"sake.{parts[0]}"):
            offenders.append(f"{path.relative_to(SRC_ROOT)} {violation}")
    assert offenders == [], "layer-boundary violations:\n" + "\n".join(offenders)


def test_gate_catches_function_body_and_from_sake_imports() -> None:
    assert violations_in("async def f():\n    import sake.host\n", package="sake.agent")
    assert violations_in("from sake import app\n", package="sake.host")
    assert violations_in(
        "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n"
        "    from ..app import build\n",
        package="sake.swarm",
    )


def test_gate_catches_relative_import_of_forbidden_package() -> None:
    assert violations_in("from .. import app\n", package="sake.host"), (
        "gate misses 'from .. import app' (relative ImportFrom with module=None)"
    )
    assert violations_in("def f():\n    from .. import app\n", package="sake.agent")


def test_gate_catches_deep_relative_imports() -> None:
    assert violations_in("from ...app import build\n", package="sake.agent"), (
        "gate misses 'from ...app import build' in sake/agent/harness/*.py"
    )


def test_gate_does_not_silently_pass_module_packages() -> None:
    assert violations_in(
        "from sake.app import build\n", package="sake.agent.harness"
    ), "gate returns clean for a module-level package argument"


_DYNAMIC_IMPORT = re.compile(
    r"""(?:import_module|__import__)\(\s*(?:name\s*=\s*)?["']([\w.]+)["']"""
)


def test_no_dynamic_import_escapes_the_boundary_gate() -> None:
    hits: list[str] = []
    for path in sorted(SRC_ROOT.rglob("*.py")):
        parts = path.relative_to(SRC_ROOT).parts
        if len(parts) < 2:
            continue
        forbidden = FORBIDDEN.get(parts[0], ())
        if not forbidden:
            continue
        for lineno, line in enumerate(path.read_text().splitlines(), 1):
            for match in _DYNAMIC_IMPORT.finditer(line):
                module = match.group(1)
                if any(
                    module == prefix or module.startswith(f"{prefix}.")
                    for prefix in forbidden
                ):
                    hits.append(f"{path.relative_to(SRC_ROOT)}:{lineno} {module}")
    assert hits == [], "dynamic imports bypass the AST gate:\n" + "\n".join(hits)

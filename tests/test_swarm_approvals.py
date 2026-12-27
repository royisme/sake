"""Worker→human approval routing: TUI FIFO, Telegram groups, ACP sessions.

Black-box only: public seams (``SakeApp.ask_user``, ``AskQueue``,
``SwarmApprovalRouter``, ``TelegramAsker``, ``OutboundDispatcher``,
``AcpChannel``, ``bind_session``). Every wait is bounded by ``_within`` so a
routing hang fails instead of stalling the suite; waits are driven by events
the fakes raise, never by timers.
"""

from __future__ import annotations

import asyncio
import inspect
import subprocess
from collections.abc import AsyncIterator, Callable
from contextlib import suppress
from pathlib import Path
from typing import Any, cast

import acp
import pytest
from acp import schema
from pydantic import BaseModel
from textual.widgets import OptionList, Static

from sake.agent.harness.ask import Choice, Question
from sake.agent.runtime import ApprovalOption, ApprovalRequest
from sake.agent.runtime.types import (
    PolicyDecision,
    ToolExecutionStatus,
    ToolPolicyRequest,
)
from sake.agent.tools import ToolPermission, ToolSideEffect
from sake.app.build import build_app_runtime
from sake.app.permission_mode import PermissionMode
from sake.app.swarm_approvals import SwarmApprovalRouter, WorkerRoute, swarm_prefix
from sake.app.swarm_builder import SwarmMemberSpec, builder_for, swarm_dir
from sake.app.tui.app import SakeApp
from sake.app.tui.ask_queue import AskQueue
from sake.app.tui.dock_picker import DockPicker
from sake.app.tui.live_sessions import switch_session
from sake.config import TelegramPolicy
from sake.host import AgentHost, HostConfig
from sake.host.context import bind_session
from sake.provider.types import (
    ChatCompletionMessageToolCall,
    CompletionResponse,
    FinishReason,
    Function,
    Message,
    Role,
    StreamEvent,
)
from sake.provider.types import (
    Choice as ProviderChoice,
)
from sake.provider.types.provider_config import ProviderConfig
from sake.server import AcpChannel
from sake.server.dispatch import OutboundDispatcher
from sake.server.telegram import TelegramAsker, resolve_owner_chat
from sake.server.types import Envelope
from sake.session import FileTapeStore
from sake.swarm.service import SwarmService

TIMEOUT = 5.0
OWNER = 424242
OTHER_USER = 999999


async def _within(coro: Any, timeout: float = TIMEOUT) -> Any:
    """Liveness guard: a routing hang is a failure, never a wait."""
    return await asyncio.wait_for(coro, timeout)


@pytest.fixture(autouse=True)
def _isolate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))


def _question(tool: str = "write", *, prompt: str | None = None) -> Question:
    return Question(
        prompt=prompt or f"Allow tool `{tool}`?",
        options=[
            Choice(label="Allow once", value="once"),
            Choice(label="Allow always", value="always"),
            Choice(label="Deny", value="deny"),
        ],
    )


def _approval_request(
    *,
    tool: str = "write",
    tool_call_id: str = "call_1",
    request_id: str = "req_1",
    summary: str = "",
) -> ApprovalRequest:
    return ApprovalRequest(
        request_id=request_id,
        tool_name=tool,
        tool_call_id=tool_call_id,
        side_effect="write",
        permission="write_workspace",
        arguments_summary=summary,
        options=[
            ApprovalOption("once", "Allow once", "allow_once"),
            ApprovalOption("always", "Allow always", "allow_always"),
            ApprovalOption("deny", "Deny", "reject_once"),
        ],
        timeout_seconds=TIMEOUT,
    ).bind()


class _PolicyArgs(BaseModel):
    path: str = "a.txt"


def _policy_request(tool: str, side_effect: ToolSideEffect) -> ToolPolicyRequest:
    return ToolPolicyRequest(
        tool_name=tool,
        permission=ToolPermission.WRITE_WORKSPACE,
        side_effect=side_effect,
        arguments=_PolicyArgs(),
        workspace=Path("."),
    )


async def _decide(policy: Any, request: ToolPolicyRequest) -> Any:
    """Await a policy callback (the contract allows sync or async)."""
    decision = policy(request)
    return await decision if inspect.isawaitable(decision) else decision


def _picker_prompt(picker: DockPicker) -> str:
    return str(picker.query_one("#picker-prompt", Static).render())


def _picker_option_count(picker: DockPicker) -> int:
    return picker.query_one("#picker-options", OptionList).option_count


def _ask(app: Any, member: str, tool: str) -> asyncio.Task[str]:
    """One worker approval, as the swarm handler would present it."""

    async def run() -> str:
        prompt = f"{swarm_prefix(member)} Allow tool `{tool}`?"
        question = _question(tool, prompt=prompt)
        with bind_session(f"{member}-sid"):
            return await app.ask_user(question)

    return asyncio.create_task(run())


async def _answer(pilot: Any, *keys: str) -> None:
    """Focus the picker's options (a session switch moves focus away)."""
    picker = pilot.app.query_one(DockPicker)
    picker.query_one("#picker-options", OptionList).focus()
    await pilot.press(*keys)
    await pilot.pause()


async def _cancel_all(*tasks: asyncio.Task[Any] | None) -> None:
    for task in tasks:
        if task is not None and not task.done():
            task.cancel()
    await asyncio.gather(*(t for t in tasks if t is not None), return_exceptions=True)


# --- TUI: FIFO picker queue ------------------------------------------------


@pytest.mark.asyncio
async def test_worker_approvals_show_one_at_a_time_in_fifo_order(
    tmp_path: Path,
) -> None:
    app = SakeApp(runtime=build_app_runtime(tmp_path))
    first: asyncio.Task[str] | None = None
    second: asyncio.Task[str] | None = None
    try:
        async with app.run_test() as pilot:
            await pilot.pause()
            picker = pilot.app.query_one(DockPicker)
            first = _ask(pilot.app, "w1", "write")
            await pilot.pause()
            second = _ask(pilot.app, "w2", "bash")
            await pilot.pause()

            assert picker.styles.display == "block"
            assert _picker_prompt(picker).startswith("[swarm:w1]")
            assert _picker_option_count(picker) == 3
            assert not second.done(), "second approval must queue behind the first"

            await _answer(pilot, "enter")
            assert await _within(first) == "once"
            assert _picker_prompt(picker).startswith("[swarm:w2]")
            assert _picker_option_count(picker) == 3, "option list was clobbered"

            await _answer(pilot, "down", "down", "enter")
            assert await _within(second) == "deny"
            await pilot.pause()
            assert picker.styles.display == "none"
    finally:
        await _cancel_all(first, second)


@pytest.mark.asyncio
async def test_sessions_picker_queues_behind_pending_worker_approval(
    tmp_path: Path,
) -> None:
    store = FileTapeStore(tmp_path / "sessions")
    store.create(cwd=tmp_path, title="first")
    store.create(cwd=tmp_path, title="second")
    app = SakeApp(
        runtime=build_app_runtime(tmp_path, store=store, continue_latest=True)
    )
    pending: asyncio.Task[str] | None = None
    sessions: asyncio.Task[None] | None = None
    try:
        async with app.run_test() as pilot:
            await pilot.pause()
            picker = pilot.app.query_one(DockPicker)
            pending = _ask(pilot.app, "w1", "write")
            await pilot.pause()
            app: Any = pilot.app
            sessions = asyncio.create_task(app.submit_text("/sessions"))
            await pilot.pause()

            assert _picker_prompt(picker).startswith("[swarm:w1]")
            assert not sessions.done(), "/sessions clobbered the approval"

            await _answer(pilot, "enter")
            assert await _within(pending) == "once"
            await pilot.pause()
            assert _picker_prompt(picker).strip() == "Select a session"

            await _answer(pilot, "escape")
            await _within(sessions)
            assert picker.styles.display == "none"
    finally:
        await _cancel_all(pending, sessions)


@pytest.mark.asyncio
async def test_switching_active_session_keeps_queued_approvals(tmp_path: Path) -> None:
    store = FileTapeStore(tmp_path / "sessions")
    first = store.create(cwd=tmp_path, title="first")
    second = store.create(cwd=tmp_path, title="second")
    app = SakeApp(
        runtime=build_app_runtime(tmp_path, store=store, session_id=first.meta.id)
    )
    w1: asyncio.Task[str] | None = None
    w2: asyncio.Task[str] | None = None
    try:
        async with app.run_test() as pilot:
            await pilot.pause()
            picker = pilot.app.query_one(DockPicker)
            w1 = _ask(pilot.app, "w1", "write")
            await pilot.pause()
            w2 = _ask(pilot.app, "w2", "bash")
            await pilot.pause()

            controller: Any = cast(Any, pilot.app).controller
            await switch_session(controller, second.meta.id)
            await pilot.pause()

            assert pilot.app.active_session_id == second.meta.id  # type: ignore[attr-defined]
            assert _picker_prompt(picker).startswith("[swarm:w1]")
            assert not w1.done() and not w2.done()

            await _answer(pilot, "enter")
            assert await _within(w1) == "once"
            await pilot.pause()
            assert _picker_prompt(picker).startswith("[swarm:w2]")
            await _answer(pilot, "down", "down", "enter")
            assert await _within(w2) == "deny"
    finally:
        await _cancel_all(w1, w2)


@pytest.mark.asyncio
async def test_kill_worker_cancels_only_its_own_queued_approval(tmp_path: Path) -> None:
    host = AgentHost(
        workspace=tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        session_factory=build_app_runtime,
        provider=_IdleProvider(),
        config=HostConfig(max_active_runs=1),
    )
    await _within(host.start())
    coordinator = host.open_session("c-qa")
    service = SwarmService(host, swarm_id="c-qa", coordinator_sid="c-qa")
    host.services.append(service)
    service.roster.add("w1", "w1-sid")
    service.roster.add("w2", "w2-sid")
    app = SakeApp(runtime=coordinator, host=host)
    w1: asyncio.Task[str] | None = None
    w2: asyncio.Task[str] | None = None
    try:
        async with app.run_test() as pilot:
            await pilot.pause()
            picker = pilot.app.query_one(DockPicker)
            w1 = _ask(pilot.app, "w1", "write")
            await pilot.pause()
            w2 = _ask(pilot.app, "w2", "bash")
            await pilot.pause()
            assert _picker_prompt(picker).startswith("[swarm:w1]")

            await _within(service.kill("w2"))
            await pilot.pause()

            assert await _within(w2) == "deny", "killed worker failed open"
            assert not w1.done(), "kill cancelled another session's approval"
            assert _picker_prompt(picker).startswith("[swarm:w1]")

            await _answer(pilot, "enter")
            assert await _within(w1) == "once"
    finally:
        await _cancel_all(w1, w2)
        with suppress(Exception):
            await _within(service.stop())
        with suppress(Exception):
            await _within(host.stop())


@pytest.mark.asyncio
async def test_cancelled_shown_approval_releases_the_picker(tmp_path: Path) -> None:
    """A timed-out head must free the display so the next ask can be shown."""
    app = SakeApp(runtime=build_app_runtime(tmp_path))
    head: asyncio.Task[str] | None = None
    queued: asyncio.Task[str] | None = None
    fresh: asyncio.Task[str] | None = None
    try:
        async with app.run_test() as pilot:
            await pilot.pause()
            picker = pilot.app.query_one(DockPicker)
            head = _ask(pilot.app, "w1", "write")
            await pilot.pause()
            queued = _ask(pilot.app, "w2", "bash")
            await pilot.pause()

            head.cancel()
            await asyncio.gather(head, return_exceptions=True)
            await pilot.pause()
            await pilot.pause()

            assert _picker_prompt(picker).startswith("[swarm:w2]"), (
                "cancelled head left a stale approval on screen"
            )
            assert picker.styles.display == "block"

            fresh = _ask(pilot.app, "w3", "read")
            await pilot.pause()
            await _answer(pilot, "enter")
            assert await _within(queued) == "once"
            await pilot.pause()
            assert _picker_prompt(picker).startswith("[swarm:w3]")
            await _answer(pilot, "enter")
            assert await _within(fresh) == "once"
    finally:
        await _cancel_all(head, queued, fresh)


# --- approval routing: prefix, identity, per-worker scope -------------------


class SwarmEnv:
    """A real host + swarm: workers are wired by the member builder."""

    def __init__(
        self,
        host: AgentHost,
        service: SwarmService,
        asked: list[Question],
        answers: dict[str, str],
    ) -> None:
        self.host = host
        self.service = service
        self.asked = asked
        self.answers = answers

    def question_for(self, member: str) -> Question:
        return next(q for q in self.asked if q.prompt.startswith(f"[swarm:{member}]"))

    async def add(self, member: str) -> Any:
        created = await _within(
            self.service.add(member, "do the work", workspace="share")
        )
        builder = builder_for(self.host)
        builder.specs[created.session_id] = SwarmMemberSpec(
            session_id=created.session_id,
            member_name=member,
            swarm_id=self.service.roster.swarm_id,
            owner_session_id=self.service.roster.require("coordinator").session_id,
            service=self.service,
        )
        builder.customize(self.host.open_session(created.session_id))
        return created

    async def call_tool(
        self, member: Any, *calls: ChatCompletionMessageToolCall
    ) -> Any:
        worker = self.host.open_session(member.session_id)
        return await _within(worker.session.execute_tool_calls(list(calls)))

    async def close(self) -> None:
        with suppress(Exception):
            await _within(self.service.stop())
        with suppress(Exception):
            await _within(self.host.stop())


def _init_repo(root: Path) -> Path:
    """A throwaway real repo: share workers need a worktree base."""
    root.mkdir(parents=True, exist_ok=True)
    for args in (
        ("init", "-b", "main"),
        ("config", "user.email", "qa@example.test"),
        ("config", "user.name", "QA"),
        ("config", "commit.gpgsign", "false"),
    ):
        subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)
    (root / "README.md").write_text("base\n", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=root, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "chore: base"],
        cwd=root,
        check=True,
        capture_output=True,
    )
    return root


async def _swarm_env(tmp_path: Path, answers: dict[str, str] | None = None) -> SwarmEnv:
    repo = _init_repo(tmp_path / "repo")
    host = AgentHost(
        workspace=repo,
        store=FileTapeStore(tmp_path / "sessions"),
        session_factory=build_app_runtime,
        provider=_QuietProvider(),
        config=HostConfig(max_active_runs=1),
    )
    await _within(host.start())
    coordinator = host.open_session("c-qa")
    asked: list[Question] = []
    resolved = {"w1": "deny", "w2": "deny"} | (answers or {})

    async def ask_owner(question: Question) -> str:
        asked.append(question)
        for member in resolved:
            if question.prompt.startswith(f"[swarm:{member}]"):
                return resolved[member]
        return "deny"

    host.ask_user = ask_owner
    service = SwarmService(
        host,
        swarm_id="c-qa",
        coordinator_sid="c-qa",
        swarm_dir=swarm_dir(repo, "c-qa"),
        member_prepare=builder_for(host).prepare_member,
    )
    await _within(service.start())
    host.services.append(service)
    _ = coordinator
    return SwarmEnv(host, service, asked, resolved)


@pytest.mark.asyncio
async def test_approved_worker_tool_call_runs_with_swarm_prefix(tmp_path: Path) -> None:
    env = await _swarm_env(tmp_path, {"w1": "once"})
    try:
        member = await env.add("w1")
        batch = await env.call_tool(member, _write_call("call_w1", "ok.txt"))

        assert batch.results[0].status == ToolExecutionStatus.OK
        assert batch.results[0].tool_call_id == "call_w1"
        assert (Path(member.worktree_path) / "ok.txt").exists()

        question = env.question_for("w1")
        assert question.prompt.startswith("[swarm:w1] Allow tool `write`?")
        assert [choice.value for choice in question.options] == [
            "once",
            "always",
            "deny",
        ]
    finally:
        await env.close()


@pytest.mark.asyncio
async def test_denied_worker_tool_call_never_runs(tmp_path: Path) -> None:
    env = await _swarm_env(tmp_path, {"w1": "deny"})
    try:
        member = await env.add("w1")
        batch = await env.call_tool(member, _write_call("call_w1", "blocked.txt"))

        assert batch.results[0].status == ToolExecutionStatus.DENIED
        assert not (Path(member.worktree_path) / "blocked.txt").exists()
    finally:
        await env.close()


@pytest.mark.asyncio
async def test_worker_follows_the_owner_permission_mode_live(tmp_path: Path) -> None:
    env = await _swarm_env(tmp_path, {"w1": "always", "w2": "deny"})
    owner = cast(Any, env.host.open_session("c-qa"))
    try:
        w1 = await env.add("w1")
        first = await env.call_tool(w1, _write_call("call_1", "before.txt"))
        assert first.results[0].status == ToolExecutionStatus.OK

        owner.set_permission_mode(PermissionMode.PLAN)
        planned = await env.call_tool(w1, _write_call("call_2", "planned.txt"))
        assert planned.results[0].status == ToolExecutionStatus.DENIED
        assert not (Path(w1.worktree_path) / "planned.txt").exists()

        post = ChatCompletionMessageToolCall(
            id="call_3",
            type="function",
            function=Function(name="post_message", arguments='{"text": "done"}'),
        )
        posted = await env.call_tool(w1, post)
        assert posted.results[0].status == ToolExecutionStatus.OK

        owner.set_permission_mode(PermissionMode.ASK)
        w2 = await env.add("w2")
        denied = await env.call_tool(w2, _write_call("call_4", "asked.txt"))
        assert denied.results[0].status == ToolExecutionStatus.DENIED
        assert env.question_for("w2").prompt.startswith("[swarm:w2] Allow tool")
    finally:
        await env.close()


@pytest.mark.asyncio
async def test_two_workers_resolve_their_own_tool_call(tmp_path: Path) -> None:
    env = await _swarm_env(tmp_path, {"w1": "once", "w2": "deny"})
    try:
        w1 = await env.add("w1")
        w2 = await env.add("w2")
        allowed, denied = await _within(
            asyncio.gather(
                env.call_tool(w1, _write_call("call_w1", "w1.txt")),
                env.call_tool(w2, _write_call("call_w2", "w2.txt")),
            )
        )

        assert allowed.results[0].status == ToolExecutionStatus.OK
        assert allowed.results[0].tool_call_id == "call_w1"
        assert denied.results[0].status == ToolExecutionStatus.DENIED
        assert denied.results[0].tool_call_id == "call_w2"
        assert (Path(w1.worktree_path) / "w1.txt").exists()
        assert not (Path(w2.worktree_path) / "w2.txt").exists()
    finally:
        await env.close()


@pytest.mark.asyncio
async def test_always_approval_is_scoped_to_one_worker(tmp_path: Path) -> None:
    env = await _swarm_env(tmp_path, {"w1": "always", "w2": "once"})
    try:
        w1 = await env.add("w1")
        w2 = await env.add("w2")
        await env.call_tool(w1, _write_call("call_a", "a.txt"))
        asked_after_w1 = len(env.asked)
        await env.call_tool(w1, _write_call("call_b", "b.txt"))
        assert len(env.asked) == asked_after_w1, "always did not stick for its worker"

        await env.call_tool(w2, _write_call("call_c", "c.txt"))
        assert len(env.asked) == asked_after_w1 + 1, "always leaked to a sibling"
        assert (Path(w1.worktree_path) / "a.txt").exists()
        assert (Path(w2.worktree_path) / "c.txt").exists()
    finally:
        await env.close()


@pytest.mark.asyncio
async def test_worker_approval_does_not_reach_parent_event_bus(tmp_path: Path) -> None:
    env = await _swarm_env(tmp_path, {"w1": "once"})
    parent_events: list[ApprovalRequest] = []

    async def observe(event: ApprovalRequest) -> None:
        parent_events.append(event)

    try:
        env.host.open_session("c-qa").session.bus.subscribe(
            observe, event_type=ApprovalRequest
        )
        member = await env.add("w1")
        batch = await env.call_tool(member, _write_call("call_w1", "one.txt"))

        assert batch.results[0].status == ToolExecutionStatus.OK
        assert len(env.asked) == 1, "approval prompted more than once"
        assert parent_events == [], "worker ApprovalRequest reached the parent bus"
    finally:
        await env.close()


@pytest.mark.asyncio
async def test_approval_prompt_truncates_tool_arguments(tmp_path: Path) -> None:
    session = build_app_runtime(tmp_path)
    router = SwarmApprovalRouter()
    router.register(
        WorkerRoute(
            worker_sid=session.record.meta.id,
            swarm_id="sw",
            coordinator_sid="coordinator-sid",
            member_name="w1",
        )
    )
    seen: list[Question] = []

    async def ask_owner(question: Question) -> str:
        seen.append(question)
        return "deny"

    router.bind(session, ask_owner=ask_owner)
    await _within(session.session.bus.emit(_approval_request(summary="x" * 400)))

    assert len(seen) == 1
    assert seen[0].prompt.startswith("[swarm:w1] Allow tool `write`?")
    assert "…" in seen[0].prompt
    assert seen[0].prompt.count("x") == 300


@pytest.mark.asyncio
async def test_worker_always_does_not_satisfy_a_one_shot_requirement() -> None:
    router = SwarmApprovalRouter()
    router.register(WorkerRoute("w1", "sw", "coordinator-sid", "w1"))
    one_shot = PolicyDecision(
        allowed=True,
        reason="one shot",
        metadata={"approval_required": True, "allow_always": False},
    )
    policy = router.wrap_policy("w1", lambda _request: one_shot)
    router.allowlist_for("w1").add("write")

    decision = await _decide(policy, _policy_request("write", ToolSideEffect.WRITE))
    assert decision is one_shot


@pytest.mark.asyncio
async def test_always_approval_never_leaks_to_sibling_or_parent(
    tmp_path: Path,
) -> None:
    _ = tmp_path
    router = SwarmApprovalRouter()
    router.register(WorkerRoute("w1", "sw", "coordinator-sid", "w1"))
    router.register(WorkerRoute("w2", "sw", "coordinator-sid", "w2"))
    write = _policy_request("write", ToolSideEffect.WRITE)
    read = _policy_request("read", ToolSideEffect.READ)

    w1_policy = router.wrap_policy("w1", None, trusted=None)
    assert (await _decide(w1_policy, write)).metadata == {"approval_required": True}

    router.allowlist_for("w1").add("write")
    assert (await _decide(w1_policy, write)).allowed

    sibling = await _decide(router.wrap_policy("w2", None, trusted=None), write)
    assert sibling.metadata == {"approval_required": True}, "always leaked to a sibling"
    parent = await _decide(
        router.wrap_policy("coordinator-sid", None, trusted=None), write
    )
    assert parent.metadata == {"approval_required": True}, "always leaked to the parent"

    assert (await _decide(router.wrap_policy("w2", None, trusted=None), read)).allowed
    untrusted = await _decide(router.wrap_policy("w2", None, trusted=False), write)
    assert not untrusted.allowed
    assert router.allowlist_for("w2") == set()


# --- queue deadline semantics ---------------------------------------------


@pytest.mark.asyncio
async def test_queued_approval_past_deadline_denies_without_being_shown() -> None:
    shown: list[str] = []

    async def show(question: Question) -> tuple[str, bool]:
        shown.append(question.prompt)
        return ("once", False)

    queue = AskQueue(show)
    head = asyncio.create_task(queue.ask(_question("write"), session_id="w1"))
    late = asyncio.create_task(
        queue.ask(_question("bash"), session_id="w2", deadline=0.0)
    )
    try:
        assert await _within(head) == "once"
        assert await _within(late) == "deny", "expired queued ask must fail closed"
        assert shown == ["Allow tool `write`?"], "expired ask was rendered"
        assert queue.pending == 0
    finally:
        await _cancel_all(head, late)


@pytest.mark.asyncio
async def test_ask_queue_timeout_clears_current_state() -> None:
    shown = asyncio.Event()

    async def show(question: Question) -> tuple[str, bool]:
        shown.set()
        await asyncio.Event().wait()
        return ("once", False)

    queue = AskQueue(show)
    task = asyncio.create_task(queue.ask(_question("write"), timeout=0.05))
    try:
        await _within(shown.wait())
        assert await _within(task) == "deny"
        assert queue._current is None
        assert queue._show_task is None
    finally:
        await _cancel_all(task)


@pytest.mark.asyncio
async def test_ask_queue_show_exception_clears_current_state() -> None:
    async def show(question: Question) -> tuple[str, bool]:
        raise RuntimeError("picker exploded")

    queue = AskQueue(show)
    assert await _within(queue.ask(_question("write"))) == "deny"
    assert queue._current is None
    assert queue._show_task is None


@pytest.mark.asyncio
async def test_ask_queue_worker_cancel_resolves_current_and_queued() -> None:
    shown = asyncio.Event()

    async def show(question: Question) -> tuple[str, bool]:
        shown.set()
        await asyncio.Event().wait()
        return ("once", False)

    queue = AskQueue(show)
    head = asyncio.create_task(queue.ask(_question("write")))
    queued = asyncio.create_task(queue.ask(_question("bash")))
    try:
        await _within(shown.wait())
        worker = queue._worker
        assert worker is not None
        worker.cancel()
        assert await asyncio.wait_for(asyncio.gather(head, queued), timeout=1.0) == [
            "deny",
            "deny",
        ]
    finally:
        await _cancel_all(head, queued)


# --- Telegram: owner chat resolution + per-chat isolation ------------------


class FakeTelegramApi:
    """Records send/edit/callback calls and signals send counts to the test."""

    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []
        self.answers: list[tuple[str, str | None]] = []
        self.edits: list[dict[str, Any]] = []
        self._next_message_id = 100
        self._expected: dict[int, asyncio.Event] = {}

    def expect(self, count: int) -> asyncio.Event:
        """Event set once ``count`` messages have been sent."""
        event = asyncio.Event()
        if len(self.sent) >= count:
            event.set()
        else:
            self._expected[count] = event
        return event

    def chat_ids(self) -> list[str]:
        return [message["chat_id"] for message in self.sent]

    async def send_message(
        self,
        chat_id: str,
        text: str,
        *,
        parse_mode: str | None = None,
        reply_to: int | None = None,
        reply_markup: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        self._next_message_id += 1
        self.sent.append(
            {
                "chat_id": chat_id,
                "text": text,
                "reply_markup": reply_markup,
                "message_id": self._next_message_id,
            }
        )
        for count, event in list(self._expected.items()):
            if len(self.sent) >= count:
                event.set()
                del self._expected[count]
        return {"message_id": self._next_message_id}

    async def answer_callback_query(
        self, callback_query_id: str, text: str | None = None
    ) -> None:
        self.answers.append((callback_query_id, text))

    async def edit_message_text(
        self,
        chat_id: str,
        message_id: int,
        text: str,
        *,
        reply_markup: dict[str, Any] | None = None,
    ) -> None:
        self.edits.append({"chat_id": chat_id, "message_id": message_id, "text": text})


def _asker(api: FakeTelegramApi) -> TelegramAsker:
    return TelegramAsker(
        cast(Any, api),
        policy=TelegramPolicy(allowed_users=[OWNER]),
        timeout_seconds=TIMEOUT,
    )


def _callback(data: str, *, chat_id: int, user_id: int = OWNER) -> dict[str, Any]:
    return {
        "id": "cb-1",
        "from": {"id": user_id, "first_name": "QA"},
        "data": data,
        "message": {"chat": {"id": chat_id}},
    }


def _qid_of(api: FakeTelegramApi, index: int = 0) -> str:
    keyboard = api.sent[index]["reply_markup"]["inline_keyboard"]
    return keyboard[0][0]["callback_data"].split(":")[1]


def _swarm_host(tmp_path: Path) -> AgentHost:
    return AgentHost(
        workspace=tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        session_factory=build_app_runtime,
        provider=_IdleProvider(),
        config=HostConfig(max_active_runs=1),
    )


def test_telegram_owner_chat_resolution_maps_worker_to_coordinator_chat(
    tmp_path: Path,
) -> None:
    host = _swarm_host(tmp_path)
    telegram = SwarmService(host, swarm_id="sw", coordinator_sid="prof:telegram:555")
    host.services.append(telegram)
    telegram.roster.add("w1", "w1-sid")
    acp_service = SwarmService(host, swarm_id="sw-acp", coordinator_sid="acp:1")
    host.services.append(acp_service)
    acp_service.roster.add("w2", "w2-sid")

    assert resolve_owner_chat(host, "prof:telegram:555") == "555"
    assert resolve_owner_chat(host, "w1-sid") == "555"
    assert resolve_owner_chat(host, "w2-sid") is None
    assert resolve_owner_chat(host, "unknown-sid") is None
    assert resolve_owner_chat(host, None) is None


@pytest.mark.asyncio
async def test_telegram_approval_keyboard_goes_only_to_owner_chat(
    tmp_path: Path,
) -> None:
    host = _swarm_host(tmp_path)
    service = SwarmService(host, swarm_id="sw", coordinator_sid="prof:telegram:-100")
    host.services.append(service)
    service.roster.add("w1", "w1-sid")
    api = FakeTelegramApi()
    asker = _asker(api)
    pending: asyncio.Task[str] | None = None
    try:
        chat_id = resolve_owner_chat(host, "w1-sid")
        assert chat_id == "-100"
        sent = api.expect(1)
        pending = asyncio.create_task(
            asker.ask(
                _question("write", prompt="[swarm:w1] Allow tool `write`?"), chat_id
            )
        )
        await _within(sent.wait())

        assert api.chat_ids() == ["-100"]
        assert api.sent[0]["reply_markup"]["inline_keyboard"]
        qid = _qid_of(api)
        await _within(asker.handle_callback(_callback(f"ask:{qid}:0", chat_id=-100)))
        assert await _within(pending) == "once"
    finally:
        await asker.close()
        await _cancel_all(pending)


@pytest.mark.asyncio
async def test_telegram_callback_from_wrong_chat_is_refused() -> None:
    api = FakeTelegramApi()
    asker = _asker(api)
    sent = api.expect(1)
    pending = asyncio.create_task(asker.ask(_question(), "-100"))
    try:
        await _within(sent.wait())
        qid = _qid_of(api)
        await _within(asker.handle_callback(_callback(f"ask:{qid}:0", chat_id=-200)))

        assert not pending.done(), "another chat approved a foreign tool call"
        assert "Not authorized" in (api.answers[-1][1] or "")

        await _within(asker.handle_callback(_callback(f"ask:{qid}:0", chat_id=-100)))
        assert await _within(pending) == "once"
    finally:
        await asker.close()
        await _cancel_all(pending)


@pytest.mark.asyncio
async def test_telegram_callback_from_unauthorized_user_is_refused() -> None:
    api = FakeTelegramApi()
    asker = _asker(api)
    sent = api.expect(1)
    pending = asyncio.create_task(asker.ask(_question(), "-100"))
    try:
        await _within(sent.wait())
        qid = _qid_of(api)
        await _within(
            asker.handle_callback(
                _callback(f"ask:{qid}:0", chat_id=-100, user_id=OTHER_USER)
            )
        )
        assert not pending.done()
        assert "Not authorized" in (api.answers[-1][1] or "")

        await _within(asker.handle_callback(_callback(f"ask:{qid}:0", chat_id=-100)))
        assert await _within(pending) == "once"
    finally:
        await asker.close()
        await _cancel_all(pending)


@pytest.mark.asyncio
async def test_telegram_expired_and_shutdown_callbacks_fail_closed() -> None:
    api = FakeTelegramApi()
    asker = _asker(api)
    sent = api.expect(1)
    pending = asyncio.create_task(asker.ask(_question(), "-100"))
    await _within(sent.wait())
    qid = _qid_of(api)

    await asker.close()
    assert await _within(pending) == "deny", "shutdown must deny, not hang"

    await _within(asker.handle_callback(_callback(f"ask:{qid}:0", chat_id=-100)))
    assert "expired" in (api.answers[-1][1] or "").lower()


@pytest.mark.asyncio
async def test_two_chat_approvals_do_not_interfere() -> None:
    api = FakeTelegramApi()
    asker = _asker(api)
    both = api.expect(2)
    first = asyncio.create_task(asker.ask(_question("write"), "-100"))
    second = asyncio.create_task(asker.ask(_question("bash"), "-200"))
    try:
        await _within(both.wait())
        assert api.chat_ids() == ["-100", "-200"]
        first_qid, second_qid = _qid_of(api, 0), _qid_of(api, 1)
        assert first_qid != second_qid

        await _within(
            asker.handle_callback(_callback(f"ask:{second_qid}:0", chat_id=-200))
        )
        assert await _within(second) == "once"
        assert not first.done()

        await _within(
            asker.handle_callback(_callback(f"ask:{first_qid}:2", chat_id=-100))
        )
        assert await _within(first) == "deny"
    finally:
        await asker.close()
        await _cancel_all(first, second)


@pytest.mark.asyncio
async def test_dispatcher_does_not_head_of_line_block_other_chats() -> None:
    dispatcher = OutboundDispatcher()
    source = GatedSource()
    dispatcher.register(source)
    chat_a: asyncio.Task[None] | None = None
    try:
        chat_a = asyncio.create_task(
            dispatcher.dispatch(Envelope(channel="telegram", chat_id="A", content="a1"))
        )
        await _within(source.blocked.wait())
        await _within(
            dispatcher.dispatch(Envelope(channel="telegram", chat_id="B", content="b1"))
        )
        assert not chat_a.done(), "chat B waited for chat A"

        source.release()
        await _within(chat_a)
        await _within(
            dispatcher.dispatch(Envelope(channel="telegram", chat_id="A", content="a2"))
        )
        assert source.order == ["B", "A", "A"], "same-chat ordering regressed"
    finally:
        source.release()
        await _cancel_all(chat_a)


@pytest.mark.asyncio
async def test_dispatcher_skips_unknown_channel_without_raising() -> None:
    dispatcher = OutboundDispatcher()
    dispatcher.register(GatedSource(released=True))
    await _within(
        dispatcher.dispatch(Envelope(channel="ghost", chat_id="A", content="x"))
    )
    await _within(
        dispatcher.dispatch(Envelope(channel="telegram", chat_id="A", content="y"))
    )


class GatedSource:
    """Chat-A envelopes wait for an explicit release; everything is recorded."""

    name = "telegram"

    def __init__(self, *, released: bool = False) -> None:
        self.order: list[str] = []
        self.blocked = asyncio.Event()
        self._gate = asyncio.Event()
        if released:
            self._gate.set()

    def release(self) -> None:
        self._gate.set()

    async def dispatch(self, envelope: Envelope) -> None:
        if envelope.chat_id == "A":
            self.blocked.set()
            await self._gate.wait()
        self.order.append(envelope.chat_id)


# --- providers and fake ACP clients ---------------------------------------


class _IdleProvider:
    """Any model call in these tests is a routing failure."""

    def __init__(self) -> None:
        self.config = ProviderConfig()

    def request_options(self, **_kwargs: Any) -> dict[str, Any]:
        return {}

    async def create_chat_completion(self, *_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("approval routing must not call a model")

    async def stream_chat_completion(
        self, *_args: Any, **_kwargs: Any
    ) -> AsyncIterator:
        raise AssertionError("approval routing must not stream")
        yield  # pragma: no cover


class _QuietProvider:
    """Completes worker wakes with a plain reply so no model routing leaks in."""

    def __init__(self) -> None:
        self.config = ProviderConfig()

    def request_options(self, **_kwargs: Any) -> dict[str, Any]:
        return {}

    async def create_chat_completion(
        self, _messages: Any, model: str | None = None, **kwargs: Any
    ) -> CompletionResponse:
        return _text_response("idle")

    async def stream_chat_completion(
        self, _messages: Any, model: str | None = None, **kwargs: Any
    ) -> AsyncIterator[StreamEvent]:
        yield StreamEvent(type="text", delta="")
        yield StreamEvent(type="done", response=_text_response("idle"))


class _ScriptedProvider:
    """Answers each turn from a per-test response list."""

    def __init__(self, responses: list[CompletionResponse]) -> None:
        self.config = ProviderConfig()
        self._responses = list(responses)

    def request_options(self, **_kwargs: Any) -> dict[str, Any]:
        return {}

    async def create_chat_completion(
        self, _messages: Any, model: str | None = None, **kwargs: Any
    ) -> CompletionResponse:
        return self._responses.pop(0)

    async def stream_chat_completion(
        self, _messages: Any, model: str | None = None, **kwargs: Any
    ) -> AsyncIterator[StreamEvent]:
        yield StreamEvent(type="text", delta="")
        yield StreamEvent(type="done", response=self._responses.pop(0))


class FakeAcpClient:
    """Records permission requests; answers from a gate or a fixed outcome."""

    def __init__(
        self, *, gate: asyncio.Event | None = None, outcome: Any = None
    ) -> None:
        self.updates: list[tuple[str, Any]] = []
        self.permission_requests: list[tuple[list[Any], str, Any]] = []
        self.arrived = asyncio.Event()
        self._gate = gate
        self._outcome = outcome

    async def session_update(self, *, session_id: str, update: Any) -> None:
        self.updates.append((session_id, update))

    async def request_permission(
        self, *, options: list[Any], session_id: str, tool_call: Any
    ) -> Any:
        self.permission_requests.append((options, session_id, tool_call))
        self.arrived.set()
        if self._gate is not None:
            await self._gate.wait()
        return self._outcome


def _allowed(option_id: str) -> Any:
    return schema.RequestPermissionResponse(
        outcome=schema.AllowedOutcome(outcome="selected", option_id=option_id)
    )


def _tool_response(*calls: ChatCompletionMessageToolCall) -> CompletionResponse:
    return CompletionResponse(
        choices=[
            ProviderChoice(
                finish_reason=FinishReason.TOOL_CALLS,
                message=Message(
                    role=Role.ASSISTANT, content="", tool_calls=list(calls)
                ),
            )
        ]
    )


def _text_response(text: str = "done") -> CompletionResponse:
    return CompletionResponse(
        choices=[
            ProviderChoice(
                finish_reason=FinishReason.STOP,
                message=Message(role=Role.ASSISTANT, content=text),
            )
        ]
    )


def _write_call(call_id: str = "call_1", path: str = "approved.txt") -> Any:
    return ChatCompletionMessageToolCall(
        id=call_id,
        type="function",
        function=Function(
            name="write", arguments=f'{{"path": "{path}", "content": "ok"}}'
        ),
    )


def _acp_channel(
    tmp_path: Path,
    provider: Any,
    client: FakeAcpClient,
    *,
    host: AgentHost | None = None,
    permission_timeout: float = TIMEOUT,
) -> AcpChannel:
    channel = AcpChannel(
        default_workspace=tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=provider,
        session_factory=build_app_runtime,
        permission_timeout=permission_timeout,
        host=host,
    )
    channel.agent.on_connect(cast(Any, client))
    return channel


def _ask_seam(channel: AcpChannel, tmp_path: Path) -> Callable[[Question], Any]:
    """The ask the ACP session manager was wired with."""
    ask = channel.agent._manager_for(tmp_path).ask_user
    assert ask is not None
    return ask


async def _acp_host(tmp_path: Path) -> AgentHost:
    host = AgentHost(
        workspace=tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        session_factory=build_app_runtime,
        provider=_IdleProvider(),
        config=HostConfig(max_active_runs=1),
    )
    await _within(host.start())
    return host


@pytest.mark.asyncio
async def test_acp_permission_routes_to_the_asking_session(tmp_path: Path) -> None:
    gate = asyncio.Event()
    client = FakeAcpClient(gate=gate, outcome=_allowed("once"))
    channel = _acp_channel(
        tmp_path,
        _ScriptedProvider(
            [_tool_response(_write_call()), _text_response(), _text_response("hi")]
        ),
        client,
    )
    s1 = (await channel.agent.new_session(cwd=str(tmp_path))).session_id
    s2 = (await channel.agent.new_session(cwd=str(tmp_path))).session_id
    first: asyncio.Task[Any] | None = None
    try:
        first = asyncio.create_task(
            channel.agent.prompt(
                prompt=[acp.schema.TextContentBlock(type="text", text="write it")],
                session_id=s1,
            )
        )
        await _within(client.arrived.wait())

        second = await _within(
            channel.agent.prompt(
                prompt=[acp.schema.TextContentBlock(type="text", text="hello")],
                session_id=s2,
            )
        )
        assert second.stop_reason == "end_turn"

        gate.set()
        await _within(first)
        assert {session for _, session, _ in client.permission_requests} == {s1}
        assert client.permission_requests[0][2].title.startswith("Allow tool `write`?")
    finally:
        gate.set()
        await _cancel_all(first)
        await _within(channel.agent.stop_hosts())


@pytest.mark.asyncio
async def test_acp_worker_permission_routes_to_owner_session(tmp_path: Path) -> None:
    client = FakeAcpClient(outcome=_allowed("once"))
    host = await _acp_host(tmp_path)
    channel = _acp_channel(tmp_path, _IdleProvider(), client, host=host)
    try:
        owner = (await channel.agent.new_session(cwd=str(tmp_path))).session_id
        sibling = (await channel.agent.new_session(cwd=str(tmp_path))).session_id
        service = SwarmService(host, swarm_id="sw", coordinator_sid=owner)
        host.services.append(service)
        service.roster.add("w1", "w1-sid")
        ask = _ask_seam(channel, tmp_path)

        with bind_session("w1-sid"):
            assert await _within(ask(_question())) == "once"
        routed = [session for _, session, _ in client.permission_requests]
        assert routed == [owner]
        assert sibling != owner and sibling not in routed
    finally:
        await _within(host.stop())


@pytest.mark.asyncio
async def test_acp_unknown_session_denies_without_touching_client(
    tmp_path: Path,
) -> None:
    client = FakeAcpClient(outcome=_allowed("once"))
    host = await _acp_host(tmp_path)
    channel = _acp_channel(tmp_path, _IdleProvider(), client, host=host)
    try:
        await channel.agent.new_session(cwd=str(tmp_path))
        ask = _ask_seam(channel, tmp_path)

        with bind_session("ghost-sid"):
            assert await _within(ask(_question())) == "deny"
        assert client.permission_requests == [], "denied prompt still hit the client"

        assert await _within(ask(_question())) == "deny"
        assert client.permission_requests == []
    finally:
        await _within(host.stop())


@pytest.mark.asyncio
async def test_acp_disconnected_client_denies(tmp_path: Path) -> None:
    client = FakeAcpClient(outcome=_allowed("once"))
    host = await _acp_host(tmp_path)
    channel = _acp_channel(tmp_path, _IdleProvider(), client, host=host)
    try:
        owner = (await channel.agent.new_session(cwd=str(tmp_path))).session_id

        async def _drop(**_kwargs: Any) -> None:
            raise acp.RequestError(-32000, "client disconnected")

        client.request_permission = _drop  # type: ignore[method-assign]
        ask = _ask_seam(channel, tmp_path)
        with bind_session(owner):
            assert await _within(ask(_question())) == "deny"
    finally:
        await _within(host.stop())


@pytest.mark.asyncio
async def test_acp_permission_timeout_denies(tmp_path: Path) -> None:
    gate = asyncio.Event()
    client = FakeAcpClient(gate=gate, outcome=_allowed("once"))
    host = await _acp_host(tmp_path)
    channel = _acp_channel(
        tmp_path, _IdleProvider(), client, host=host, permission_timeout=0.05
    )
    try:
        owner = (await channel.agent.new_session(cwd=str(tmp_path))).session_id
        ask = _ask_seam(channel, tmp_path)
        with bind_session(owner):
            assert await _within(ask(_question())) == "deny"
        assert len(client.permission_requests) == 1
    finally:
        gate.set()
        await _within(host.stop())

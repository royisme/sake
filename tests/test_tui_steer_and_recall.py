"""TUI steer/follow-up routing, pending recall, and MAX_STEPS settlement."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest

from sake.agent.loop.types import LoopConfig
from sake.agent.runtime.events import PromptSuggestion
from sake.app.build import build_app_runtime
from sake.app.tui import SakeApp
from sake.app.tui.live_sessions import switch_session
from sake.app.tui.pending_queue_bar import PendingQueueBar
from sake.app.tui.turn_state import TurnState
from sake.app.tui.views.dock import DockView
from sake.app.tui.widgets import MessageView
from sake.provider.types import (
    Choice,
    CompletionResponse,
    FinishReason,
    Function,
    ImageAttachment,
    Message,
    MessageInput,
    Role,
    StreamEvent,
)
from sake.provider.types.provider_config import ProviderConfig
from sake.session import FileTapeStore


def _response(
    content: str,
    *,
    tool_calls: list[Any] | None = None,
) -> CompletionResponse:
    from sake.provider.types import ChatCompletionMessageToolCall

    calls = [
        ChatCompletionMessageToolCall(
            id="call_1",
            type="function",
            function=Function(name="bash", arguments='{"command": "echo hi"}'),
        )
        for _ in (tool_calls or [])
    ]
    finish = FinishReason.TOOL_CALLS if calls else FinishReason.STOP
    return CompletionResponse(
        choices=[
            Choice(
                finish_reason=finish,
                message=Message(
                    role=Role.ASSISTANT, content=content, tool_calls=calls or None
                ),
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
        self, messages: list[MessageInput], model: str | None = None, **kwargs: Any
    ) -> CompletionResponse:
        return _response(self.responses.pop(0))

    async def stream_chat_completion(
        self, messages: list[MessageInput], model: str | None = None, **kwargs: Any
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


class _ToolProvider:
    def __init__(self) -> None:
        self.calls = 0
        self.config = ProviderConfig()

    async def create_chat_completion(
        self, messages: list[MessageInput], model: str | None = None, **kwargs: Any
    ) -> CompletionResponse:
        return _response("again", tool_calls=[object()])

    async def stream_chat_completion(
        self, messages: list[MessageInput], model: str | None = None, **kwargs: Any
    ) -> AsyncIterator[StreamEvent]:
        self.calls += 1
        yield StreamEvent(
            type="done", response=_response("again", tool_calls=[object()])
        )

    def request_options(self, **_kwargs: Any) -> dict[str, Any]:
        return {}


class _GatedToolProvider:
    def __init__(self, gate: asyncio.Event) -> None:
        self.gate = gate
        self.started = asyncio.Event()
        self.calls = 0
        self.config = ProviderConfig()

    async def create_chat_completion(
        self, messages: list[MessageInput], model: str | None = None, **kwargs: Any
    ) -> CompletionResponse:
        return _response("again", tool_calls=[object()])

    async def stream_chat_completion(
        self, messages: list[MessageInput], model: str | None = None, **kwargs: Any
    ) -> AsyncIterator[StreamEvent]:
        self.calls += 1
        if self.calls == 1:
            self.started.set()
            await self.gate.wait()
        yield StreamEvent(
            type="done", response=_response("again", tool_calls=[object()])
        )

    def request_options(self, **_kwargs: Any) -> dict[str, Any]:
        return {}


class _TwoGateProvider:
    def __init__(self, gate_a: asyncio.Event, gate_b: asyncio.Event) -> None:
        self.gate_a = gate_a
        self.gate_b = gate_b
        self.started_a = asyncio.Event()
        self.started_b = asyncio.Event()
        self.calls = 0
        self.config = ProviderConfig()

    async def create_chat_completion(
        self, messages: list[MessageInput], model: str | None = None, **kwargs: Any
    ) -> CompletionResponse:
        return _response("unused")

    async def stream_chat_completion(
        self, messages: list[MessageInput], model: str | None = None, **kwargs: Any
    ) -> AsyncIterator[StreamEvent]:
        self.calls += 1
        if self.calls == 1:
            self.started_a.set()
            await asyncio.wait_for(self.gate_a.wait(), timeout=10.0)
            reply = "answer A"
        else:
            self.started_b.set()
            await asyncio.wait_for(self.gate_b.wait(), timeout=10.0)
            reply = "answer B"
        yield StreamEvent(type="text_start")
        yield StreamEvent(type="text", delta=reply)
        yield StreamEvent(type="done", response=_response(reply))

    def request_options(self, **_kwargs: Any) -> dict[str, Any]:
        return {}


class _JudgeCycleProvider:
    """Cycle 1: valid bash tool call (hits max_steps=1); cycle 2: unknown tool."""

    def __init__(self) -> None:
        self.calls = 0
        self.config = ProviderConfig()

    async def create_chat_completion(
        self, messages: list[MessageInput], model: str | None = None, **kwargs: Any
    ) -> CompletionResponse:
        return _response("again", tool_calls=[object()])

    async def stream_chat_completion(
        self, messages: list[MessageInput], model: str | None = None, **kwargs: Any
    ) -> AsyncIterator[StreamEvent]:
        from sake.provider.types import ChatCompletionMessageToolCall

        self.calls += 1
        if self.calls == 1:
            yield StreamEvent(
                type="done", response=_response("again", tool_calls=[object()])
            )
            return
        unknown = ChatCompletionMessageToolCall(
            id="call_bad",
            type="function",
            function=Function(name="no_such_tool_xyz", arguments="{}"),
        )
        response = CompletionResponse(
            choices=[
                Choice(
                    finish_reason=FinishReason.TOOL_CALLS,
                    message=Message(
                        role=Role.ASSISTANT, content="bad tool", tool_calls=[unknown]
                    ),
                )
            ]
        )
        yield StreamEvent(type="done", response=response)

    def request_options(self, **_kwargs: Any) -> dict[str, Any]:
        return {}


async def _wait_until(predicate: Any, timeout: float = 5.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.05)
    raise AssertionError("condition not met within timeout")


def _user_texts(app: SakeApp) -> list[str]:
    return [v.text for v in app.query("MessageView.user") if isinstance(v, MessageView)]


def _assistant_texts(app: SakeApp) -> list[str]:
    from sake.app.tui.widgets import AssistantMessageView

    return [str(v.source) for v in app.query(AssistantMessageView)]


def _build_app(
    tmp_path: Path,
    provider: Any = None,
    *,
    store: FileTapeStore | None = None,
    session_id: str | None = None,
) -> SakeApp:
    runtime = build_app_runtime(
        tmp_path,
        store=store or FileTapeStore(tmp_path / "sessions"),
        provider=provider,
        session_id=session_id,
        trusted=True,
    )
    return SakeApp(runtime=runtime, workspace=tmp_path, trusted=True)


def _image(name: str = "a.png") -> ImageAttachment:
    return ImageAttachment(path=f"/tmp/{name}", media_type="image/png", name=name)


def _dock(app: SakeApp) -> DockView:
    dock = app.query_one("#dock", DockView)
    assert app.controller is not None
    return dock


@pytest.mark.asyncio
async def test_ctrl_q_routes_follow_up_and_never_quits(tmp_path: Path) -> None:
    gate = asyncio.Event()
    provider = _GatedProvider(["first reply", "follow-up reply"], gate)
    app = _build_app(tmp_path, provider)
    async with app.run_test(size=(100, 24)) as pilot:
        await pilot.pause()
        dock = _dock(app)
        first = asyncio.create_task(app.controller._submit_user_turn("first prompt"))
        await provider.started.wait()
        await pilot.pause()
        dock.focus_input()
        dock.composer.text = "queued later"
        await pilot.press("ctrl+q")
        await pilot.pause()
        bar = dock.pending_queue
        assert bar.display is True
        assert [(i.raw_text, i.mode) for i in bar.items] == [
            ("queued later", "follow_up")
        ]
        assert "queued: queued later" in str(bar.render())
        assert dock.composer.text == ""
        gate.set()
        await asyncio.wait_for(first, timeout=5.0)
        await pilot.pause()
        texts = [
            v.text for v in app.query("MessageView.user") if isinstance(v, MessageView)
        ]
        assert texts == ["first prompt", "queued later"]


@pytest.mark.asyncio
async def test_ctrl_q_noop_when_modal_open_or_unfocused(tmp_path: Path) -> None:
    app = _build_app(tmp_path, _GatedProvider(["x"], asyncio.Event()))
    async with app.run_test(size=(100, 24)) as pilot:
        await pilot.pause()
        dock = _dock(app)
        dock.composer.text = "draft"
        dock.composer.focus()
        loop = asyncio.get_running_loop()
        dock.approval_panel._future = loop.create_future()
        await pilot.press("ctrl+q")
        await pilot.pause()
        assert list(app.runtime.follow_up_queue) == []
        assert list(app.runtime.steering_queue) == []
        assert dock.composer.text == "draft"
        dock.approval_panel._future = None
        dock.dock_picker.query_one("#picker-filter-input").focus()
        await pilot.pause()
        assert app.focused is not dock.composer
        await app.action_queue_follow_up()
        await pilot.pause()
        assert list(app.runtime.follow_up_queue) == []
        assert dock.composer.text == "draft"


def test_pending_bar_revision_bottom_mode_and_click_hint() -> None:
    bar = PendingQueueBar()
    assert bar.revision is None
    assert bar.bottom_mode is None
    text = PendingQueueBar.build_text(
        [
            __import__(
                "sake.app.tui.pending_queue_bar", fromlist=["PendingQueueItem"]
            ).PendingQueueItem("s", "s", mode="steer"),
            __import__(
                "sake.app.tui.pending_queue_bar", fromlist=["PendingQueueItem"]
            ).PendingQueueItem("q", "q", mode="follow_up"),
        ]
    )
    plain = text.plain
    assert "steer: s" in plain
    assert "queued: q" in plain
    assert plain.count("↑ edit") == 1
    assert plain.rstrip().endswith("↑ edit")


@pytest.mark.asyncio
async def test_up_recalls_bottom_pending_with_images_and_ctrl_c_discards(
    tmp_path: Path,
) -> None:
    app = _build_app(tmp_path, _GatedProvider(["x"], asyncio.Event()))
    async with app.run_test(size=(100, 24)) as pilot:
        await pilot.pause()
        dock = _dock(app)
        image = _image()
        app.runtime.steer("steer text", images=[image])
        app.runtime.follow_up("bottom text", images=[image])
        dock.sync_pending_from_runtime(app.runtime)
        bar = dock.pending_queue
        assert bar.revision is not None
        assert bar.bottom_mode == "follow_up"
        dock.composer.focus()
        await pilot.press("up")
        await pilot.pause()
        assert dock.composer.text == "bottom text"
        assert dock.attachment_bar.has_attachments()
        assert [i.raw_text for i in bar.items] == ["steer text"]
        await pilot.press("ctrl+c")
        await pilot.pause()
        assert dock.composer.text == ""
        assert not dock.attachment_bar.has_attachments()
        assert app._last_ctrl_c is None
        assert [i.raw_text for i in bar.items] == ["steer text"]


@pytest.mark.asyncio
async def test_bar_click_recalls_and_stale_revision_refreshes(tmp_path: Path) -> None:
    app = _build_app(tmp_path, _GatedProvider(["x"], asyncio.Event()))
    async with app.run_test(size=(100, 24)) as pilot:
        await pilot.pause()
        dock = _dock(app)
        app.runtime.follow_up("click me")
        dock.sync_pending_from_runtime(app.runtime)
        bar = dock.pending_queue
        dock.composer.focus()
        bar.on_click()
        await pilot.pause()
        assert dock.composer.text == "click me"
        assert bar.items == ()

        # Real intervening enqueue + sync between on_click() posting its
        # message and the dock handler processing it: the captured revision
        # is now stale, so the replacement row must not be popped.
        app.runtime.follow_up("real item")
        dock.sync_pending_from_runtime(app.runtime)
        noticed: list[str] = []
        orig_notify = app.notify
        app.notify = lambda msg, *a, **kw: (  # type: ignore[method-assign]
            noticed.append(str(msg)),
            orig_notify(msg, *a, **kw),
        )[-1]
        dock.composer.text = "keep draft"
        bar.on_click()
        app.runtime.follow_up("replacement item")
        dock.sync_pending_from_runtime(app.runtime)
        await pilot.pause()
        await pilot.pause()
        assert noticed and "Queue changed" in noticed[-1]
        assert dock.composer.text == "keep draft"
        assert [i.raw_text for i in bar.items] == ["real item", "replacement item"]
        snap = app.runtime.pending_snapshot()
        assert [i.text for i in snap.items] == ["real item", "replacement item"]


@pytest.mark.asyncio
async def test_alt_enter_routes_follow_up_and_enter_routes_steer(
    tmp_path: Path,
) -> None:
    gate = asyncio.Event()
    provider = _GatedProvider(["first reply", "second reply", "third reply"], gate)
    app = _build_app(tmp_path, provider)
    async with app.run_test(size=(100, 24)) as pilot:
        await pilot.pause()
        dock = _dock(app)
        first = asyncio.create_task(app.controller._submit_user_turn("first prompt"))
        await provider.started.wait()
        await pilot.pause()
        dock.composer.focus()
        dock.composer.text = "via alt"
        await pilot.press("alt+enter")
        await pilot.pause()
        dock.composer.text = "via enter"
        await pilot.press("enter")
        await pilot.pause()
        bar = dock.pending_queue
        assert [(i.raw_text, i.mode) for i in bar.items] == [
            ("via enter", "steer"),
            ("via alt", "follow_up"),
        ]
        gate.set()
        await asyncio.wait_for(first, timeout=5.0)
        await pilot.pause()
        assert not bar.items


@pytest.mark.asyncio
async def test_image_only_draft_blocks_up_recall_and_suggestion(tmp_path: Path) -> None:
    app = _build_app(tmp_path, _GatedProvider(["x"], asyncio.Event()))
    async with app.run_test(size=(100, 24)) as pilot:
        await pilot.pause()
        dock = _dock(app)
        app.runtime.follow_up("queued text")
        dock.sync_pending_from_runtime(app.runtime)
        dock.attachment_bar.add(_image())
        dock.composer.focus()
        await pilot.press("up")
        await pilot.pause()
        assert dock.composer.text == ""
        assert [i.raw_text for i in dock.pending_queue.items] == ["queued text"]

        rt = app.runtime
        rt.record.tape.append_user("first question")
        sid = rt.record.meta.id
        anchor = PromptSuggestion.anchor_of(rt.record.tape)
        assert anchor is not None
        await rt.session.bus.emit(PromptSuggestion(sid, anchor, "ghost text"))
        await pilot.pause()
        assert dock.composer.suggestion == ""


@pytest.mark.asyncio
async def test_max_steps_interrupts_preserves_queue_and_busy_ack_keeps_spinner(
    tmp_path: Path,
) -> None:
    gate = asyncio.Event()
    provider = _GatedToolProvider(gate)
    app = _build_app(tmp_path, provider)
    async with app.run_test(size=(100, 24)) as pilot:
        await pilot.pause()
        assert app.runtime is not None
        app.runtime.loop_config = LoopConfig(max_steps=1, stream=True)
        first = asyncio.create_task(app.controller._submit_user_turn("tool loop"))
        await asyncio.wait_for(provider.started.wait(), timeout=5.0)
        await pilot.pause()
        spinner = app._active_spinner
        assert spinner is not None

        # Queue during the gated run; the busy ACK must not stop the spinner.
        await asyncio.wait_for(
            app.controller._submit_user_turn("queued during run", busy_mode="steer"),
            timeout=5.0,
        )
        await pilot.pause()
        assert app._active_spinner is spinner
        dock = _dock(app)
        assert [(i.raw_text, i.mode) for i in dock.pending_queue.items] == [
            ("queued during run", "steer")
        ]

        gate.set()
        await asyncio.wait_for(first, timeout=5.0)
        await pilot.pause()
        await pilot.pause()
        sm = app._transcript.state_machine
        assert sm.state is TurnState.INTERRUPTED
        snap_items = [(i.text, i.mode) for i in app.runtime.pending_snapshot().items]
        assert snap_items == [("queued during run", "steer")]
        # Bar reflects the preserved queue without any manual sync here.
        assert [(i.raw_text, i.mode) for i in dock.pending_queue.items] == [
            ("queued during run", "steer")
        ]
        assert "step cap reached" in "\n".join(_assistant_texts(app))

        # Empty Enter on the interrupted turn continues (a second tool turn).
        dock.composer.focus()
        dock.composer.text = ""
        calls_before = provider.calls
        await pilot.press("enter")
        await _wait_until(lambda: provider.calls > calls_before, timeout=5.0)
        await _wait_until(lambda: sm.turn_count >= 2, timeout=5.0)
        await _wait_until(
            lambda: sm.state is TurnState.INTERRUPTED and sm.turn_count >= 2,
            timeout=5.0,
        )
        assert provider.calls > calls_before


@pytest.mark.asyncio
async def test_post_loop_leftover_completed_auto_starts_next_turn(
    tmp_path: Path,
) -> None:
    gate = asyncio.Event()
    provider = _GatedProvider(
        ["first reply", "steer reply", "follow reply", "slash reply"], gate
    )
    app = _build_app(tmp_path, provider)
    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause()
        assert app.runtime is not None
        runtime = app.runtime
        enqueued: list[str] = []

        async def _enqueue_after_loop() -> None:
            # Runs in the post-loop window (after the loop's final queue
            # drains, during submit_user's idle-compact step), so these
            # items can only be delivered by the settlement handoff.
            if not enqueued:
                runtime.follow_up("follow")
                runtime.steer("steer")
                enqueued.append("pair")
            elif enqueued == ["pair"]:
                runtime.follow_up("/notacmd")
                enqueued.append("slash")

        runtime._maybe_idle_compact = _enqueue_after_loop  # type: ignore[method-assign]
        first = asyncio.create_task(app.controller._submit_user_turn("first prompt"))
        await asyncio.wait_for(provider.started.wait(), timeout=5.0)
        await pilot.pause()
        gate.set()
        await asyncio.wait_for(first, timeout=5.0)
        # Handoffs start separate turns (steer FIFO before follow); the
        # slash-prefixed item queued behind them is delivered as a user
        # turn through the same handoff, never through slash dispatch.
        await _wait_until(
            lambda: _user_texts(app) == ["first prompt", "steer", "follow", "/notacmd"],
            timeout=5.0,
        )
        await _wait_until(lambda: "slash reply" in _assistant_texts(app), timeout=5.0)
        texts = _user_texts(app)
        assert texts == ["first prompt", "steer", "follow", "/notacmd"]
        assert "steer\n\nfollow" not in texts
        assert "slash reply" in _assistant_texts(app)


@pytest.mark.asyncio
async def test_session_switch_mid_run_does_not_leak_answer_or_finish_other_session(
    tmp_path: Path,
) -> None:
    from sake.app.tui.live_sessions import switch_session

    gate_a = asyncio.Event()
    gate_b = asyncio.Event()
    provider = _TwoGateProvider(gate_a, gate_b)
    app = _build_app(tmp_path, provider)
    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause()
        assert app.controller is not None and app.host is not None
        sid_a = app.active_session_id
        assert sid_a is not None
        task_a = asyncio.create_task(app.controller._submit_user_turn("prompt A"))
        await asyncio.wait_for(provider.started_a.wait(), timeout=5.0)
        await pilot.pause()

        runtime_b = app.host.open_session(None)
        sid_b = runtime_b.record.meta.id
        await switch_session(app.controller, sid_b)
        await pilot.pause()
        assert app.active_session_id == sid_b
        assert app.runtime is runtime_b

        task_b = asyncio.create_task(app.controller._submit_user_turn("prompt B"))
        await asyncio.wait_for(provider.started_b.wait(), timeout=5.0)
        await pilot.pause()

        gate_a.set()
        await asyncio.wait_for(task_a, timeout=5.0)
        await pilot.pause()
        await pilot.pause()
        sm = app._transcript.state_machine
        assert sm.state in (TurnState.THINKING, TurnState.RUNNING)
        assert _user_texts(app) == ["prompt B"]
        assert "answer A" not in "\n".join(_assistant_texts(app))
        assert not _assistant_texts(app)

        gate_b.set()
        await asyncio.wait_for(task_b, timeout=5.0)
        await pilot.pause()
        assert _user_texts(app) == ["prompt B"]
        assert _assistant_texts(app) == ["answer B"]


@pytest.mark.asyncio
async def test_judge_goal_cycle_two_failure_settles_tui_to_failed(
    tmp_path: Path,
) -> None:
    from sake.agent.harness import Goal

    provider = _JudgeCycleProvider()
    app = _build_app(tmp_path, provider)
    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause()
        assert app.runtime is not None and app.controller is not None
        app.runtime.loop_config = LoopConfig(max_steps=1, stream=True)
        app.runtime.goal = Goal(objective="ship it via judge goal")
        await asyncio.wait_for(
            app.controller._submit_user_turn("goal prompt"), timeout=10.0
        )
        await pilot.pause()
        sm = app._transcript.state_machine
        assert provider.calls >= 2
        assert sm.state is TurnState.FAILED
        visible = "\n".join(_assistant_texts(app)).lower()
        assert "error" in visible


@pytest.mark.asyncio
async def test_recall_prepends_images_in_order_and_image_only_has_no_leading_newline(
    tmp_path: Path,
) -> None:
    app = _build_app(tmp_path, _GatedProvider(["x"], asyncio.Event()))
    async with app.run_test(size=(100, 24)) as pilot:
        await pilot.pause()
        dock = _dock(app)
        image_a = _image("a.png")
        image_b = _image("b.png")
        dock.attachment_bar.add(image_b)
        dock.composer.text = ""
        app.runtime.follow_up("recalled text", images=[image_a])
        dock.sync_pending_from_runtime(app.runtime)
        dock.pending_queue.on_click()
        await pilot.pause()
        assert dock.attachment_bar.attachments == (image_a, image_b)
        assert dock.composer.text == "recalled text"

        dock.attachment_bar.clear()
        image_c = _image("c.png")
        dock.composer.text = "draft"
        app.runtime.follow_up("", images=[image_c])
        dock.sync_pending_from_runtime(app.runtime)
        dock.pending_queue.on_click()
        await pilot.pause()
        assert dock.composer.text == "draft"
        assert not dock.composer.text.startswith("\n")
        assert dock.attachment_bar.attachments == (image_c,)


@pytest.mark.asyncio
async def test_mid_mount_session_switch_does_not_leak_user_prompt(
    tmp_path: Path,
) -> None:
    store = FileTapeStore(tmp_path / "sessions")
    first = store.create(cwd=tmp_path, title="A")
    second = store.create(cwd=tmp_path, title="B")
    gate = asyncio.Event()
    provider = _GatedProvider(["A reply"], gate)
    app = _build_app(tmp_path, provider, store=store, session_id=first.meta.id)
    async with app.run_test(size=(100, 24)) as pilot:
        await pilot.pause()
        assert app.controller is not None
        paused = asyncio.Event()
        release_mount = asyncio.Event()
        orig_append = app._transcript.append
        calls = 0

        async def _gated_append(widget: Any) -> None:
            nonlocal calls
            calls += 1
            await orig_append(widget)
            if calls == 1:
                paused.set()
                await release_mount.wait()

        app._transcript.append = _gated_append  # type: ignore[method-assign]
        turn_a = asyncio.create_task(
            app.controller._submit_user_turn("A private prompt")
        )
        await asyncio.wait_for(paused.wait(), timeout=5.0)
        app._transcript.append = orig_append  # type: ignore[method-assign]
        await switch_session(app.controller, second.meta.id)
        await pilot.pause()
        release_mount.set()
        gate.set()
        await asyncio.wait_for(turn_a, timeout=5.0)
        await pilot.pause()
        assert "A private prompt" not in _user_texts(app)


@pytest.mark.asyncio
async def test_resume_run_session_switch_does_not_leak_resumed_answer(
    tmp_path: Path,
) -> None:
    from sake.app.tui.command_flow import resume_run
    from sake.host.persistence import record_transition
    from sake.host.state import HostReason, HostRunStatus

    store = FileTapeStore(tmp_path / "sessions")
    first = store.create(cwd=tmp_path, title="A")
    second = store.create(cwd=tmp_path, title="B")
    gate = asyncio.Event()
    provider = _GatedProvider(["A resumed confidential"], gate)
    app = _build_app(tmp_path, provider, store=store, session_id=first.meta.id)
    async with app.run_test(size=(100, 24)) as pilot:
        await pilot.pause()
        assert app.controller is not None and app.host is not None
        assert app.runtime is not None
        record_transition(
            app.runtime,
            app.host._run_snapshots,
            HostRunStatus.RUNNING,
            reason=HostReason.USER_SUBMISSION,
        )
        record_transition(
            app.runtime,
            app.host._run_snapshots,
            HostRunStatus.FAILED,
            reason=HostReason.TOOL_ERROR,
        )
        resumed = asyncio.create_task(resume_run(app.controller))
        await asyncio.wait_for(provider.started.wait(), timeout=5.0)
        await switch_session(app.controller, second.meta.id)
        await pilot.pause()
        gate.set()
        await asyncio.wait_for(resumed, timeout=5.0)
        await pilot.pause()
        assert "A resumed confidential" not in _assistant_texts(app)


@pytest.mark.asyncio
async def test_cancel_during_handoff_post_admission_does_not_requeue(
    tmp_path: Path,
) -> None:
    gate = asyncio.Event()
    gate.set()
    provider = _GatedProvider(["first reply", "second reply"], gate)
    app = _build_app(tmp_path, provider)
    async with app.run_test(size=(100, 24)) as pilot:
        await pilot.pause()
        assert app.runtime is not None and app.controller is not None
        assert app.host is not None and app.active_session_id is not None
        rt = app.runtime
        orig_compact = rt._maybe_idle_compact
        compact_calls = 0
        second_compact_entered = asyncio.Event()
        hold_second = asyncio.Event()

        async def _hook_compact() -> None:
            nonlocal compact_calls
            compact_calls += 1
            await orig_compact()
            if compact_calls == 1:
                rt.follow_up("second prompt")
            elif compact_calls == 2:
                second_compact_entered.set()
                await hold_second.wait()

        rt._maybe_idle_compact = _hook_compact  # type: ignore[method-assign]
        await asyncio.wait_for(
            app.controller._submit_user_turn("first prompt"), timeout=5.0
        )
        await asyncio.wait_for(second_compact_entered.wait(), timeout=5.0)
        await app.host.cancel(app.active_session_id)
        await pilot.pause()
        users = [
            e.payload.get("content")
            for e in rt.record.tape.lineage()
            if e.kind_value == "user"
        ]
        assert "second prompt" in users
        assert rt.pending_snapshot().items == ()


@pytest.mark.asyncio
async def test_cancel_during_handoff_before_tape_append_requeues_item(
    tmp_path: Path,
) -> None:
    gate = asyncio.Event()
    gate.set()
    provider = _GatedProvider(["first reply", "second reply"], gate)
    app = _build_app(tmp_path, provider)
    async with app.run_test(size=(100, 24)) as pilot:
        await pilot.pause()
        assert app.runtime is not None and app.controller is not None
        assert app.host is not None and app.active_session_id is not None
        rt = app.runtime
        orig_compact = rt._maybe_idle_compact
        compact_calls = 0
        second_mount_paused = asyncio.Event()
        hold_mount = asyncio.Event()
        orig_append = app._transcript.append
        armed_mount_gate = False

        async def _gated_append(widget: Any) -> None:
            nonlocal armed_mount_gate
            await orig_append(widget)
            if armed_mount_gate:
                armed_mount_gate = False
                second_mount_paused.set()
                await hold_mount.wait()

        async def _hook_compact() -> None:
            nonlocal compact_calls, armed_mount_gate
            compact_calls += 1
            await orig_compact()
            if compact_calls == 1:
                rt.follow_up("second prompt")
                armed_mount_gate = True

        app._transcript.append = _gated_append  # type: ignore[method-assign]
        rt._maybe_idle_compact = _hook_compact  # type: ignore[method-assign]
        await asyncio.wait_for(
            app.controller._submit_user_turn("first prompt"), timeout=5.0
        )
        await asyncio.wait_for(second_mount_paused.wait(), timeout=5.0)
        await app.host.cancel(app.active_session_id)
        await pilot.pause()
        users = [
            e.payload.get("content")
            for e in rt.record.tape.lineage()
            if e.kind_value == "user"
        ]
        assert users == ["first prompt"]
        assert [item.text for item in rt.pending_snapshot().items] == ["second prompt"]
        assert [item.raw_text for item in _dock(app).pending_queue.items] == [
            "second prompt"
        ]


@pytest.mark.asyncio
async def test_judge_goal_cycle_two_streamed_completion_renders_once_and_closes_stream(
    tmp_path: Path,
) -> None:
    from sake.agent.harness.goals import Goal
    from sake.agent.loop.types import LoopConfig

    class _TwoCycleStreamProvider:
        def __init__(self) -> None:
            self.calls = 0
            self.config = ProviderConfig()

        async def create_chat_completion(
            self,
            messages: list[MessageInput],
            model: str | None = None,
            **kwargs: Any,
        ) -> CompletionResponse:
            return _response("judge ok")

        async def stream_chat_completion(
            self,
            messages: list[MessageInput],
            model: str | None = None,
            **kwargs: Any,
        ) -> AsyncIterator[StreamEvent]:
            self.calls += 1
            if self.calls == 1:
                resp = _response("again", tool_calls=[object()])
                yield StreamEvent(type="done", response=resp)
                return
            resp = _response("final answer")
            yield StreamEvent(type="text_start")
            yield StreamEvent(type="text", delta="final answer")
            yield StreamEvent(type="done", response=resp)

        def request_options(self, **_kwargs: Any) -> dict[str, Any]:
            return {}

    provider = _TwoCycleStreamProvider()
    app = _build_app(tmp_path, provider)
    async with app.run_test(size=(100, 24)) as pilot:
        await pilot.pause()
        assert app.runtime is not None and app.controller is not None
        app.runtime.loop_config = LoopConfig(max_steps=1, stream=True)
        app.runtime.goal = Goal(objective="ship it cleanly")

        async def _no_nudge() -> str | None:
            return None

        app.runtime._pre_stop_chain = _no_nudge  # type: ignore[method-assign]
        await asyncio.wait_for(
            app.controller._submit_user_turn("goal prompt"), timeout=10.0
        )
        await pilot.pause()
        assert provider.calls == 2
        assert _assistant_texts(app).count("final answer") == 1
        assert getattr(app, "_active_stream", None) is None
        assert app._transcript.state_machine.state is TurnState.DONE

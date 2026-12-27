"""Tests for per-text-block assistant message segmentation in the TUI.

These cases drive StreamEvent / ToolEvent sinks directly (or via a controlled
FakeProvider) and assert transcript widget order and counts.  See
docs/design/tui-assistant-message-stream.md for the spec.
"""

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from textual.containers import VerticalScroll
from textual.widgets import Static

from sake.agent.runtime.events import RuntimeEvent
from sake.agent.runtime.tool_events import ToolEvent
from sake.app.build import build_app_runtime
from sake.app.tui import SakeApp
from sake.app.tui.turn_view import ActivityGroupView, ThinkingBlock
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
from sake.session import FileTapeStore

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _response(content: str) -> CompletionResponse:
    return CompletionResponse(
        choices=[
            Choice(
                finish_reason=FinishReason.STOP,
                message=Message(role=Role.ASSISTANT, content=content),
            )
        ]
    )


def _build_app(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: Any = None
) -> SakeApp:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=provider,
    )
    return SakeApp(runtime=runtime)


# ---------------------------------------------------------------------------
# Test 1: Interleave — two text segments with a tool widget between them
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_interleave_two_text_segments_with_tool_between(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """text_start→text("a")→ToolEvent→text_start→text("b") produces:
    role_tag, AssistantMessageView("a"), ActivityGroupView, AssistantMessageView("b").
    """
    app = _build_app(tmp_path, monkeypatch)

    async with app.run_test(size=(80, 24)) as pilot:
        # Simulate the first text segment
        await pilot.app._on_stream_event(StreamEvent(type="text_start"))
        await pilot.app._on_stream_event(StreamEvent(type="text", delta="a"))
        # Seal the first segment (stop stream so the stream is finalised)
        await pilot.app._stop_stream()

        # A tool event arrives between the two text blocks
        tool_event = ToolEvent(
            phase="start",
            tool_call_id="call-1",
            tool_name="bash",
            arguments={"command": "echo hi"},
        )
        await pilot.app._on_tool_event(tool_event)

        # Second text segment
        await pilot.app._on_stream_event(StreamEvent(type="text_start"))
        await pilot.app._on_stream_event(StreamEvent(type="text", delta="b"))
        await pilot.app._stop_stream()

        await pilot.pause()

        transcript = pilot.app.query_one("#transcript", VerticalScroll)
        children = list(transcript.children)

        # Find relevant widgets (skip WelcomeBox)
        role_tags = [
            w
            for w in children
            if isinstance(w, Static) and "role-assistant" in str(w.classes)
        ]
        assistant_views = list(pilot.app.query(AssistantMessageView))
        activity_groups = list(pilot.app.query(ActivityGroupView))

        assert len(role_tags) == 1, f"expected 1 role tag, got {len(role_tags)}"
        assert len(assistant_views) == 2, (
            f"expected 2 assistant views, got {len(assistant_views)}"
        )
        assert len(activity_groups) == 1, (
            f"expected 1 activity group, got {len(activity_groups)}"
        )

        # Verify ordering: role_tag < first view < tool view < second view
        def _idx(w: Any) -> int:
            return children.index(w)

        first_view, second_view = assistant_views
        role_tag_widget = role_tags[0]
        tool_widget = activity_groups[0]

        assert _idx(role_tag_widget) < _idx(first_view), (
            "role_tag must precede first view"
        )
        assert _idx(first_view) < _idx(tool_widget), (
            "first view must precede activity group"
        )
        assert _idx(tool_widget) < _idx(second_view), (
            "activity group must precede second view"
        )
        assert str(role_tag_widget._Static__content) == "✦ sake"
        assert tool_widget.steps[0].tool_name == "bash"


# ---------------------------------------------------------------------------
# Test 2: Tool-only response — no assistant view when text_start never fires
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_tool_only_response_mounts_no_assistant_view(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When only ToolEvents arrive (no text_start) and COMPLETED assistant_text
    is empty, no AssistantMessageView is mounted."""

    class ToolOnlyProvider:
        def __init__(self) -> None:
            from sake.provider.types.provider_config import ProviderConfig

            self._tool_event: ToolEvent | None = None
            self.config = ProviderConfig()

        def set_app(self, app: SakeApp) -> None:
            self._app = app

        async def create_chat_completion(
            self,
            messages: list[MessageInput],
            model: str | None = None,
            **kwargs: Any,
        ) -> CompletionResponse:
            return _response("")

        async def stream_chat_completion(
            self,
            messages: list[MessageInput],
            model: str | None = None,
            **kwargs: Any,
        ) -> AsyncIterator[StreamEvent]:
            # No text_start — only a done event with empty assistant_text
            yield StreamEvent(type="done", response=_response(""))

        def request_options(self, **_kwargs: Any) -> dict[str, Any]:
            return {}

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    provider = ToolOnlyProvider()
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=provider,
    )
    app = SakeApp(runtime=runtime)

    async with app.run_test(size=(80, 24)) as pilot:
        # Also emit a tool event directly to simulate a tool-only turn
        tool_event = ToolEvent(
            phase="start",
            tool_call_id="call-1",
            tool_name="bash",
            arguments={"command": "ls"},
        )
        await pilot.app._on_tool_event(tool_event)

        # Run the turn (provider yields no text_start, empty assistant_text)
        await pilot.app.submit_text("do something")
        await pilot.pause()
        await pilot.pause()

        assistant_views = list(pilot.app.query(AssistantMessageView))
        activity_groups = list(pilot.app.query(ActivityGroupView))

        # No text_start + empty assistant_text → no AssistantMessageView
        assert len(assistant_views) == 0, (
            f"expected 0 assistant views for tool-only turn, got {len(assistant_views)}"
        )
        # The activity group widget is present
        assert len(activity_groups) >= 1


# ---------------------------------------------------------------------------
# Test 3: Non-streaming fallback — done event only, result.assistant_text set
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_non_streaming_fallback_mounts_one_view(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When only 'done' fires (_streamed_any=False) and result.assistant_text
    is non-empty, exactly one AssistantMessageView is mounted with the text."""

    class NonStreamingProvider:
        def __init__(self) -> None:
            from sake.provider.types.provider_config import ProviderConfig

            self.config = ProviderConfig()

        async def create_chat_completion(
            self,
            messages: list[MessageInput],
            model: str | None = None,
            **kwargs: Any,
        ) -> CompletionResponse:
            return _response("fallback text")

        async def stream_chat_completion(
            self,
            messages: list[MessageInput],
            model: str | None = None,
            **kwargs: Any,
        ) -> AsyncIterator[StreamEvent]:
            # No text_start, no text — only done with content
            yield StreamEvent(type="done", response=_response("fallback text"))

        def request_options(self, **_kwargs: Any) -> dict[str, Any]:
            return {}

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=NonStreamingProvider(),
    )
    app = SakeApp(runtime=runtime)

    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.app.submit_text("hello")
        await pilot.pause()
        await pilot.pause()

        views = list(pilot.app.query(AssistantMessageView))
        assert len(views) == 1, f"expected exactly 1 assistant view, got {len(views)}"
        assert "fallback text" in views[0].text


# ---------------------------------------------------------------------------
# Test 4: Dual-emit — text_delta AND text for same delta → text appears once
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_dual_emit_does_not_double_write(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Feeding both text_delta and text for the same delta writes the text once.

    The handler only processes 'text' events (not 'text_delta') to avoid the
    dual-emit doubling that every converter produces.
    """
    app = _build_app(tmp_path, monkeypatch)

    async with app.run_test(size=(80, 24)) as pilot:
        # Open a segment
        await pilot.app._on_stream_event(StreamEvent(type="text_start"))

        # Simulate dual-emit: text_delta (new) + text (legacy alias), same content
        await pilot.app._on_stream_event(StreamEvent(type="text_delta", delta="hello"))
        await pilot.app._on_stream_event(StreamEvent(type="text", delta="hello"))

        # Close the stream and finalise
        await pilot.app._stop_stream()
        await pilot.pause()

        views = list(pilot.app.query(AssistantMessageView))
        assert len(views) == 1

        # The text should appear exactly once (not "hellohello")
        # We check via the streamed source — after stop() the markdown is finalised
        source = views[0].source
        # Count occurrences of "hello" — should be exactly 1
        assert source.count("hello") == 1, (
            f"expected 'hello' exactly once in source, got: {source!r}"
        )


# ---------------------------------------------------------------------------
# Test 5: Error — non-COMPLETED result → assistant view with "**error:**"
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_error_result_mounts_one_error_view(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A non-COMPLETED loop result mounts exactly one assistant view containing
    '**error:**'.

    Uses provider=None which causes AgentSession.submit_user to return early
    with LoopStatus.PROVIDER_ERROR (the "No model selected" fast-path).
    """
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    # No provider → AgentSession returns PROVIDER_ERROR immediately
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=None,
    )
    app = SakeApp(runtime=runtime)

    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.app.submit_text("trigger error")
        await pilot.pause()
        await pilot.pause()

        views = list(pilot.app.query(AssistantMessageView))
        assert len(views) == 1, f"expected 1 error view, got {len(views)}"
        assert "**error:**" in views[0].text


# ---------------------------------------------------------------------------
# Test 6: Role tag once — multi-segment turn → exactly one role_tag
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_role_tag_emitted_once_for_multi_segment_turn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A turn with multiple text segments mounts exactly one role_tag."""
    app = _build_app(tmp_path, monkeypatch)

    async with app.run_test(size=(80, 24)) as pilot:
        # Three text segments in a single turn
        for delta in ("seg1", "seg2", "seg3"):
            await pilot.app._on_stream_event(StreamEvent(type="text_start"))
            await pilot.app._on_stream_event(StreamEvent(type="text", delta=delta))
            await pilot.app._stop_stream()

        await pilot.pause()

        role_tags = list(pilot.app.query(".role-assistant"))
        assert len(role_tags) == 1, (
            f"expected exactly 1 role-assistant tag, got {len(role_tags)}"
        )
        assistant_views = list(pilot.app.query(AssistantMessageView))
        assert len(assistant_views) == 3, (
            f"expected 3 assistant views for 3 segments, got {len(assistant_views)}"
        )


@pytest.mark.asyncio
async def test_thinking_blocks_across_loop_turns_do_not_overwrite_each_other(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _build_app(tmp_path, monkeypatch)

    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.app._on_stream_event(StreamEvent(type="thinking_start"))
        await pilot.app._on_stream_event(
            StreamEvent(type="thinking_delta", delta="first thought")
        )
        await pilot.app._on_stream_event(StreamEvent(type="tool_call_start"))
        await pilot.app._on_stream_event(StreamEvent(type="thinking_start"))
        await pilot.app._on_stream_event(
            StreamEvent(type="thinking_delta", delta="second thought")
        )
        await pilot.app._on_stream_event(StreamEvent(type="text_start"))
        await pilot.app._on_stream_event(StreamEvent(type="text", delta="answer"))
        await pilot.app._stop_stream()
        await pilot.pause()

        blocks = list(pilot.app.query(ThinkingBlock))
        assert len(blocks) == 2
        assert blocks[0].text == "first thought"
        assert blocks[1].text == "second thought"
        assert blocks[0].finished
        assert blocks[1].finished


@pytest.mark.asyncio
async def test_parallel_tools_after_text_stay_in_single_activity_group(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _build_app(tmp_path, monkeypatch)

    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.app._on_stream_event(StreamEvent(type="text_start"))
        await pilot.app._on_stream_event(StreamEvent(type="text", delta="preface"))
        await pilot.app._stop_stream()
        await pilot.app._on_tool_event(
            ToolEvent(phase="start", tool_call_id="c1", tool_name="read", arguments={})
        )
        await pilot.app._on_tool_event(
            ToolEvent(phase="start", tool_call_id="c2", tool_name="read", arguments={})
        )
        await pilot.pause()

        groups = list(pilot.app.query(ActivityGroupView))
        assert len(groups) == 1
        assert [step.call_id for step in groups[0].steps] == ["c1", "c2"]


@pytest.mark.asyncio
async def test_empty_text_block_does_not_mount_blank_view_or_split_group(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _build_app(tmp_path, monkeypatch)

    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.app._on_tool_event(
            ToolEvent(phase="start", tool_call_id="c1", tool_name="read", arguments={})
        )
        await pilot.app._on_stream_event(StreamEvent(type="text_start"))
        await pilot.app._on_stream_event(StreamEvent(type="text", delta=""))
        await pilot.app._stop_stream()
        await pilot.app._on_tool_event(
            ToolEvent(phase="start", tool_call_id="c2", tool_name="read", arguments={})
        )
        await pilot.pause()

        assert list(pilot.app.query(AssistantMessageView)) == []
        groups = list(pilot.app.query(ActivityGroupView))
        assert len(groups) == 1
        assert [step.call_id for step in groups[0].steps] == ["c1", "c2"]


@pytest.mark.asyncio
async def test_stop_stream_immediately_after_open_does_not_raise_cancelled_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _build_app(tmp_path, monkeypatch)

    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        await pilot.app._open_assistant_segment()
        assert pilot.app._active_stream is not None
        pilot.app._active_stream._pending.append("buffered text")
        await pilot.app._stop_stream()

        assert pilot.app._active_stream is None
        assert pilot.app._active_assistant is None
        views = list(pilot.app.query(AssistantMessageView))
        assert len(views) == 1
        assert "buffered text" in views[0].source


@pytest.mark.asyncio
async def test_stop_stream_propagates_outer_task_cancellation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _build_app(tmp_path, monkeypatch)

    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        entered = asyncio.Event()

        class _SlowStopStream:
            def __init__(self) -> None:
                self._pending: list[str] = []

            async def stop(self) -> None:
                entered.set()
                await asyncio.sleep(10)

        assert pilot.app.controller is not None
        pilot.app.controller._active_stream = _SlowStopStream()  # type: ignore[assignment]
        task = asyncio.create_task(pilot.app.controller._stop_stream())
        await entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert pilot.app.controller._active_stream is None
        assert pilot.app.controller._active_assistant is None


@pytest.mark.asyncio
async def test_stream_reveal_stop_stream_flushes_burst_without_loss(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("SAKE_NO_MOTION", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    app = _build_app(tmp_path, monkeypatch)
    text = "hello world " * 20

    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.app._on_stream_event(StreamEvent(type="text_start"))
        await pilot.app._on_stream_event(StreamEvent(type="text", delta=text))
        await pilot.app._stop_stream()
        await pilot.pause()

        views = list(pilot.app.query(AssistantMessageView))
        assert len(views) == 1
        assert views[0].source == text


@pytest.mark.asyncio
async def test_stream_reveal_paces_burst_instead_of_writing_immediately(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("SAKE_NO_MOTION", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    app = _build_app(tmp_path, monkeypatch)
    text = "hello world " * 20

    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.app._on_stream_event(StreamEvent(type="text_start"))
        await pilot.app._on_stream_event(StreamEvent(type="text", delta=text))
        views = list(pilot.app.query(AssistantMessageView))
        assert len(views) == 1
        assert views[0].source != text
        assert text.startswith(views[0].source)

        await pilot.app._stop_stream()
        await pilot.pause()
        assert views[0].source == text


@pytest.mark.asyncio
async def test_stop_stream_still_stops_stream_when_flush_is_cancelled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Regression (review M1): cancellation landing inside _flush_reveal must
    # not skip stream.stop() (leaked MarkdownStream task + lost pending text).
    app = _build_app(tmp_path, monkeypatch)

    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        entered = asyncio.Event()
        stopped = asyncio.Event()

        class _FakeStopStream:
            def __init__(self) -> None:
                self._pending: list[str] = []

            async def stop(self) -> None:
                stopped.set()

        async def _slow_flush(_segment: Any) -> None:
            entered.set()
            await asyncio.sleep(10)

        monkeypatch.setattr(
            "sake.app.tui.segment_stream.SegmentStream.flush", _slow_flush
        )
        assert pilot.app.controller is not None
        pilot.app.controller._active_stream = _FakeStopStream()  # type: ignore[assignment]
        task = asyncio.create_task(pilot.app.controller._stop_stream())
        await entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert stopped.is_set()
        assert pilot.app.controller._active_stream is None
        assert pilot.app.controller._active_assistant is None


@pytest.mark.asyncio
async def test_late_feed_during_stop_wait_is_not_lost(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SAKE_NO_MOTION", "1")
    app = _build_app(tmp_path, monkeypatch)

    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        await pilot.app._open_assistant_segment()
        controller = pilot.app.controller
        assert controller is not None
        old_segment = controller._segment
        assert old_segment is not None
        entered = asyncio.Event()
        release = asyncio.Event()

        class _BlockingStopStream:
            def __init__(self) -> None:
                self._pending: list[str] = []

            async def stop(self) -> None:
                entered.set()
                await release.wait()

        old_segment.stream = _BlockingStopStream()
        stop_task = asyncio.create_task(pilot.app._stop_stream())
        await asyncio.wait_for(entered.wait(), timeout=3)
        assert controller._segment is None
        await pilot.app._on_stream_event(StreamEvent(type="text", delta="late "))
        new_segment = controller._segment
        assert new_segment is not None
        assert new_segment is not old_segment
        release.set()
        await asyncio.wait_for(stop_task, timeout=3)
        assert controller._segment is new_segment
        await pilot.app._stop_stream()
        await pilot.pause()
        views = list(pilot.app.query(AssistantMessageView))
        assert len(views) == 2
        assert views[1].source == "late "


@pytest.mark.asyncio
async def test_unmount_closes_active_segment_and_stops_pump(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("SAKE_NO_MOTION", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    app = _build_app(tmp_path, monkeypatch)

    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        await pilot.app._on_stream_event(StreamEvent(type="text_start"))
        await pilot.app._on_stream_event(
            StreamEvent(type="text", delta="hello world " * 20)
        )
        controller = pilot.app.controller
        assert controller is not None
        segment = controller._segment
        assert segment is not None
        pump = segment.pump_task
        assert pump is not None and not pump.done()
    assert controller._segment is None
    assert pump.done()
    assert controller._reveal_task is None


@pytest.mark.asyncio
async def test_stream_reveal_disabled_mode_writes_immediately_without_pump(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SAKE_NO_MOTION", "1")
    monkeypatch.setenv("TERM", "xterm-256color")
    app = _build_app(tmp_path, monkeypatch)
    text = "hello world " * 20

    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.app._on_stream_event(StreamEvent(type="text_start"))
        await pilot.app._on_stream_event(StreamEvent(type="text", delta=text))
        await pilot.pause()

        views = list(pilot.app.query(AssistantMessageView))
        assert len(views) == 1
        assert views[0].source == text
        assert pilot.app.controller is not None
        assert pilot.app.controller._reveal_task is None


@pytest.mark.asyncio
async def test_stream_reveal_tool_call_start_flushes_text_before_tools(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("SAKE_NO_MOTION", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    app = _build_app(tmp_path, monkeypatch)
    text = "hello world " * 20

    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.app._on_stream_event(StreamEvent(type="text_start"))
        await pilot.app._on_stream_event(StreamEvent(type="text", delta=text))
        await pilot.app._on_stream_event(StreamEvent(type="tool_call_start"))
        await pilot.pause()

        views = list(pilot.app.query(AssistantMessageView))
        assert len(views) == 1
        assert views[0].source == text


@pytest.mark.asyncio
async def test_replay_tape_consecutive_assistant_and_steering_injected_no_crash(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sake.app.tui.live_sessions import replay_session

    app = _build_app(tmp_path, monkeypatch)
    tape = app.runtime.record.tape
    tape.append_user("first")
    tape.append_assistant_response(_response("seg 1"))
    tape.append_assistant_response(_response("seg 2"))
    tape.append_user("injected mid-run")
    tape.append_event("steering.injected", {"turn": 2, "count": 1})
    tape.append_assistant_response(_response("after steer"))

    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        await replay_session(pilot.app.controller)
        await pilot.pause()
        assert [v.source for v in pilot.app.query(AssistantMessageView)] == [
            "seg 1",
            "seg 2",
            "after steer",
        ]


@pytest.mark.asyncio
async def test_overlapping_replays_do_not_mix_messages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sake.app.tui import streaming
    from sake.app.tui.live_sessions import replay_session

    app = _build_app(tmp_path, monkeypatch)
    tape = app.runtime.record.tape
    tape.append_user("first")
    for text in ("seg 1", "seg 2", "seg 3"):
        tape.append_assistant_response(_response(text))
    show_text = streaming.show_assistant_text

    async def slow_show_text(*args: Any, **kwargs: Any) -> None:
        await asyncio.sleep(0.02)
        await show_text(*args, **kwargs)

    monkeypatch.setattr(streaming, "show_assistant_text", slow_show_text)
    async with app.run_test(size=(80, 24)) as pilot:
        controller = pilot.app.controller
        await asyncio.gather(replay_session(controller), replay_session(controller))
        await pilot.pause()
        assert [v.source for v in pilot.app.query(AssistantMessageView)] == [
            "seg 1",
            "seg 2",
            "seg 3",
        ]


@pytest.mark.asyncio
async def test_tui_shows_served_model_drift_line(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _build_app(tmp_path, monkeypatch)

    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.app._on_runtime_event(
            RuntimeEvent(
                type="provider.served_model",
                data={
                    "requested_model": "gpt-5.5",
                    "served_model": "gpt-5.5-2026-01",
                    "previous_served_model": "gpt-5.4",
                },
            )
        )
        await pilot.pause()
        texts = [str(v.text) for v in pilot.app.query(MessageView)]
        assert any(
            "requested=gpt-5.5" in t and "served=gpt-5.5-2026-01" in t for t in texts
        )


@pytest.mark.asyncio
async def test_tui_retry_notice_seals_failed_thinking_block(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _build_app(tmp_path, monkeypatch)

    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.app._on_stream_event(
            StreamEvent(type="thinking_delta", delta="first")
        )
        await pilot.app._on_runtime_event(RuntimeEvent(type="loop.provider_retry"))
        await pilot.app._on_stream_event(
            StreamEvent(type="thinking_delta", delta="second")
        )

        failed, current = pilot.app.query(ThinkingBlock)
        assert failed.finished
        assert [failed.text, current.text] == ["first", "second"]
        assert any(
            "Retrying" in str(view.text) for view in pilot.app.query(MessageView)
        )


@pytest.mark.asyncio
async def test_detach_runtime_unbinds_before_stop_stream(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Text arriving while ``_stop_stream`` is blocked must not open a
    residual segment: sinks are detached before the await."""
    from sake.app.tui import streaming as streaming_module

    app = _build_app(tmp_path, monkeypatch)
    stop_entered = asyncio.Event()
    stop_release = asyncio.Event()

    async def _blocking_stop(app_arg: Any) -> None:
        stop_entered.set()
        await stop_release.wait()

    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.app._on_stream_event(StreamEvent(type="text_start"))
        await pilot.app._on_stream_event(StreamEvent(type="text", delta="hello"))
        # Patch after the segment opens: opening it also calls ``_stop_stream``.
        monkeypatch.setattr(streaming_module, "stop_stream", _blocking_stop)
        controller = pilot.app.controller
        assert controller is not None
        detach_task = asyncio.create_task(controller._detach_runtime())
        await asyncio.wait_for(stop_entered.wait(), timeout=3)
        runtime = pilot.app.runtime
        assert runtime is not None
        for sink in list(runtime.session.stream_sinks):
            await sink(StreamEvent(type="text", delta="late"))
        stop_release.set()
        await asyncio.wait_for(detach_task, timeout=3)
        await pilot.pause()
        assert len(list(pilot.app.query(AssistantMessageView))) == 1

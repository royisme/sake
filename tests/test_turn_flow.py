"""Part B (interactive fold) — mode toggle + key dispatch + focus state.

Layer 1: ctrl+t / arrows / enter / esc dispatch (Textual app via pilot).
Layer 3: focus pseudo-class + default-folded state.

Layer 2 (pure folded/expanded render) lives in test_tool_views.py.
"""

from pathlib import Path

import pytest

from sake.agent.runtime.tool_events import ToolEvent
from sake.app.tui import SakeApp
from sake.app.tui.turn_view import ActivityGroupView, ThinkingBlock
from sake.app.tui.widgets import AssistantMessageView
from sake.host import HostRunStatus
from sake.provider.types import StreamEvent
from sake.session import FileTapeStore


def _build_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SakeApp:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    from sake.app.build import build_app_runtime

    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    return SakeApp(runtime=runtime)


async def _emit_tool(app: SakeApp, call_id: str, name: str = "bash") -> None:
    """Render an ActivityGroupView by emitting a tool start event through the bus."""
    await app.runtime.session.emit_tool_event(
        ToolEvent(
            phase="start",
            tool_call_id=call_id,
            tool_name=name,
            arguments={"command": "echo hi"},
        )
    )


# --- Layer 1: mode toggle + key dispatch ----------------------------------


@pytest.mark.asyncio
async def test_ctrl_t_with_no_tool_views_is_noop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        await pilot.press("ctrl+t")
        await pilot.pause()
        assert pilot.app._transcript_mode is False
        assert pilot.app.focused is pilot.app.query_one("#prompt-input")


@pytest.mark.asyncio
async def test_ctrl_t_enters_transcript_mode_and_focuses_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        await _emit_tool(pilot.app, "c1")
        await pilot.pause()

        await pilot.press("ctrl+t")
        await pilot.pause()

        assert pilot.app._transcript_mode is True
        assert isinstance(pilot.app.focused, ActivityGroupView)


@pytest.mark.asyncio
async def test_second_ctrl_t_returns_to_composer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        await _emit_tool(pilot.app, "c1")
        await pilot.pause()

        await pilot.press("ctrl+t")
        await pilot.pause()
        await pilot.press("ctrl+t")
        await pilot.pause()

        assert pilot.app._transcript_mode is False
        assert pilot.app.focused is pilot.app.query_one("#prompt-input")


@pytest.mark.asyncio
async def test_escape_returns_to_composer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        await _emit_tool(pilot.app, "c1")
        await pilot.pause()

        await pilot.press("ctrl+t")
        await pilot.pause()
        await pilot.press("escape")
        await pilot.pause()

        assert pilot.app._transcript_mode is False
        assert pilot.app.focused is pilot.app.query_one("#prompt-input")


@pytest.mark.asyncio
async def test_up_down_move_between_tool_views(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        await pilot.app._on_stream_event(StreamEvent(type="thinking_start"))
        await pilot.app._on_stream_event(
            StreamEvent(type="thinking_delta", delta="reasoning")
        )
        await _emit_tool(pilot.app, "c1")
        await pilot.pause()

        blocks = list(pilot.app.query("ThinkingBlock, ActivityGroupView"))
        assert len(blocks) == 2
        assert isinstance(blocks[0], ThinkingBlock)
        assert isinstance(blocks[1], ActivityGroupView)

        await pilot.press("ctrl+t")
        await pilot.pause()
        assert pilot.app.focused is blocks[-1]

        await pilot.press("up")
        await pilot.pause()
        assert pilot.app.focused is blocks[0]

        await pilot.press("down")
        await pilot.pause()
        assert pilot.app.focused is blocks[1]

        await pilot.press("up")
        await pilot.pause()
        assert pilot.app.focused is blocks[0]

        # Up at the top edge stays put (no wrap).
        await pilot.press("up")
        await pilot.pause()
        assert pilot.app.focused is blocks[0]


@pytest.mark.asyncio
async def test_enter_toggles_focused_view(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        await _emit_tool(pilot.app, "c1")
        await pilot.pause()

        await pilot.press("ctrl+t")
        await pilot.pause()
        view = pilot.app.focused
        assert isinstance(view, ActivityGroupView)
        assert view.expanded is True

        await pilot.press("enter")
        await pilot.pause()
        assert view.expanded is False

        await pilot.press("enter")
        await pilot.pause()
        assert view.expanded is True


@pytest.mark.asyncio
async def test_composer_mode_does_not_intercept_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        await _emit_tool(pilot.app, "c1")
        await pilot.pause()

        # In composer-mode with non-empty text, arrow keys must not enter
        # block navigation (empty-composer ↑ intentionally enters it).
        composer = pilot.app.query_one("#prompt-input")
        composer.focus()
        composer.insert("hi")
        await pilot.pause()
        await pilot.press("up")
        await pilot.pause()
        assert pilot.app._transcript_mode is False
        assert pilot.app.focused is composer


# --- Layer 3: focus state -------------------------------------------------


@pytest.mark.asyncio
async def test_focused_tool_view_has_focus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        await _emit_tool(pilot.app, "c1")
        await pilot.pause()

        await pilot.press("ctrl+t")
        await pilot.pause()
        view = pilot.app.focused
        assert isinstance(view, ActivityGroupView)
        assert view.has_focus is True
        # Default expanded on mount (no enter pressed yet).
        assert view.expanded is True


# ---------------------------------------------------------------------------
# §C Phase C-H2 — host-owned turn
#
# submit_text routes through AgentHost.submit(active_session_id, ...); the host
# owns the asyncio.Task. The app has no independently created turn task, and host
# completion clears spinner/stream state exactly once.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_submit_routes_through_host_submit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """submit_text reaches host.submit with the active session id."""
    from collections.abc import AsyncIterator
    from typing import Any

    from sake.app.build import build_app_runtime
    from sake.provider.types import (
        Choice,
        CompletionResponse,
        FinishReason,
        Message,
        MessageInput,
        Role,
        StreamEvent,
    )

    class _Prov:
        def __init__(self) -> None:
            from sake.provider.types.provider_config import ProviderConfig

            self.config = ProviderConfig()

        async def create_chat_completion(
            self, messages: list[MessageInput], model: str | None = None, **kw: Any
        ) -> CompletionResponse:
            return CompletionResponse(
                choices=[
                    Choice(
                        finish_reason=FinishReason.STOP,
                        message=Message(role=Role.ASSISTANT, content="ok"),
                    )
                ]
            )

        async def stream_chat_completion(
            self, messages: list[MessageInput], model: str | None = None, **kw: Any
        ) -> AsyncIterator[StreamEvent]:
            yield StreamEvent(type="text", delta="ok")
            yield StreamEvent(
                type="done", response=await self.create_chat_completion([])
            )

        def request_options(self, **_kw: Any) -> dict[str, Any]:
            return {}

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(
        tmp_path, store=FileTapeStore(tmp_path / "sessions"), provider=_Prov()
    )
    app = SakeApp(runtime=runtime)

    async with app.run_test() as pilot:
        await pilot.pause()
        submitted: list[tuple[str, str]] = []
        original = pilot.app.host.submit

        async def spy_submit(session_id: str, text: str, **kw: Any) -> Any:
            submitted.append((session_id, text))
            return await original(session_id, text, **kw)

        pilot.app.host.submit = spy_submit  # type: ignore[method-assign]
        await pilot.app.submit_text("hello")
        await pilot.pause()
        await pilot.pause()

        # The turn was admitted through host.submit with the active session id.
        assert len(submitted) == 1
        assert submitted[0][0] == pilot.app.active_session_id
        assert submitted[0][1] == "hello"
        # The assistant reply rendered via the host-owned turn.
        assert any("ok" in v.text for v in pilot.app.query(AssistantMessageView))
        # The host owns the turn; its durable state is terminal COMPLETED (H3).
        assert (
            pilot.app.host.snapshot(pilot.app.active_session_id).status
            is HostRunStatus.COMPLETED
        )


@pytest.mark.asyncio
async def test_host_turn_completion_clears_spinner_and_stream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After a host-owned turn completes, the spinner and stream are cleared."""
    from collections.abc import AsyncIterator
    from typing import Any

    from sake.app.build import build_app_runtime
    from sake.provider.types import (
        Choice,
        CompletionResponse,
        FinishReason,
        Message,
        MessageInput,
        Role,
        StreamEvent,
    )

    class _Prov:
        def __init__(self) -> None:
            from sake.provider.types.provider_config import ProviderConfig

            self.config = ProviderConfig()

        async def create_chat_completion(
            self, messages: list[MessageInput], model: str | None = None, **kw: Any
        ) -> CompletionResponse:
            return CompletionResponse(
                choices=[
                    Choice(
                        finish_reason=FinishReason.STOP,
                        message=Message(role=Role.ASSISTANT, content="done"),
                    )
                ]
            )

        async def stream_chat_completion(
            self, messages: list[MessageInput], model: str | None = None, **kw: Any
        ) -> AsyncIterator[StreamEvent]:
            yield StreamEvent(type="text", delta="done")
            yield StreamEvent(
                type="done", response=await self.create_chat_completion([])
            )

        def request_options(self, **_kw: Any) -> dict[str, Any]:
            return {}

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(
        tmp_path, store=FileTapeStore(tmp_path / "sessions"), provider=_Prov()
    )
    app = SakeApp(runtime=runtime)

    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.app.submit_text("hi")
        await pilot.pause()
        await pilot.pause()

        # Spinner + stream cleared exactly once on host-owned completion.
        assert pilot.app._active_spinner is None
        assert pilot.app._active_stream is None
        # The turn completed; durable state is terminal COMPLETED (H3).
        assert (
            pilot.app.host.snapshot(pilot.app.active_session_id).status
            is HostRunStatus.COMPLETED
        )

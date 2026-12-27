import asyncio
import time
from collections.abc import AsyncIterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from textual.containers import VerticalScroll
from textual.widgets import OptionList, Static

from sake.agent.runtime.tool_events import ToolEvent
from sake.app.build import build_app_runtime
from sake.app.tui import MessageView, SakeApp, resolve_trust
from sake.app.tui.blocks import TaskTree
from sake.app.tui.screens.modals.sessions import SessionsPicker
from sake.app.tui.statusbar import StatusBar
from sake.app.tui.tool_views import ToolCallView
from sake.app.tui.turn_view import ActivityGroupView
from sake.app.tui.views import DockView, SidebarView
from sake.app.tui.widgets import ActionSpinner, AssistantMessageView, InlineRadioSelect
from sake.provider.types import (
    ChatCompletionMessageToolCall,
    Choice,
    CompletionResponse,
    FinishReason,
    Function,
    Message,
    MessageInput,
    Role,
    StreamEvent,
)
from sake.session import FileTapeStore


@pytest.mark.asyncio
async def test_tui_launches_and_renders_status(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    app = SakeApp(runtime=runtime)

    async with app.run_test() as pilot:
        # StatusBar is mounted at #status-line; data is populated by on_mount.
        status = pilot.app.query_one("#status-line", StatusBar)
        # The cwd from format_cwd always contains the leaf directory name.
        cwd_leaf = Path(runtime.record.meta.cwd).name
        assert cwd_leaf in status._data.pwd


@pytest.mark.asyncio
async def test_tui_runs_help_command(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    app = SakeApp(runtime=runtime)

    async with app.run_test() as pilot:
        await pilot.app.submit_text("/help")

        assert "/model" in _messages(pilot.app)
        assert "/help all" in _messages(pilot.app)
        role_tag_contents = [
            str(w._Static__content) for w in pilot.app.query(".role-tag")
        ]
        assert any(t == "• system" for t in role_tag_contents)
        for emoji in ("⚙️", "🧑", "🤖"):
            assert all(emoji not in t for t in role_tag_contents)
        assert "system: /switch" not in _messages(pilot.app)


@pytest.mark.asyncio
async def test_tui_enter_keypress_runs_command(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Regression: the Input.Submitted event path must reach the command router
    # (a worker-decorated handler silently swallowed the submission before).
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    app = SakeApp(runtime=runtime)

    async with app.run_test() as pilot:
        pilot.app.query_one("#prompt-input").focus()
        await pilot.press(*"/help")
        await pilot.press("enter")
        await pilot.pause()

        assert "/model" in _messages(pilot.app)
        assert "/help all" in _messages(pilot.app)


@pytest.mark.asyncio
async def test_tui_submits_message_to_fake_provider(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=FakeProvider([_response("done")]),
    )
    app = SakeApp(runtime=runtime)

    async with app.run_test() as pilot:
        await pilot.app.submit_text("hello")

        assert "done" in _messages(pilot.app)
        role_tag_contents = [
            str(w._Static__content) for w in pilot.app.query(".role-tag")
        ]
        assert "› you" in role_tag_contents  # noqa: RUF001
        assistant_texts: list[str] = []
        for w in pilot.app.query(".role-assistant"):
            rendered = w.render()
            assistant_texts.append(str(getattr(rendered, "plain", rendered)))
        assert any("✦ sake" in t for t in assistant_texts)
        for emoji in ("⚙️", "🧑", "🤖"):
            assert all(emoji not in t for t in role_tag_contents)


@pytest.mark.asyncio
async def test_resolve_trust_asks_once_then_remembers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    ws = tmp_path / "proj"
    ws.mkdir()
    asked: list[Path] = []

    async def ask(path: Path) -> bool:
        asked.append(path)
        return True

    trusted, first = await resolve_trust(ws, ask)
    assert trusted is True and first is True and asked == [ws]

    # second launch: decision is remembered, the user is not asked again
    trusted2, first2 = await resolve_trust(ws, ask)
    assert trusted2 is True and first2 is False and asked == [ws]


class FakeProvider:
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
        yield StreamEvent(type="text", delta="done")
        yield StreamEvent(type="done", response=self.responses.pop(0))

    def request_options(self, **_kwargs: Any) -> dict[str, Any]:
        return {}


def _response(
    content: str,
    *,
    tool_calls: list[ChatCompletionMessageToolCall] | None = None,
) -> CompletionResponse:
    finish_reason = FinishReason.TOOL_CALLS if tool_calls else FinishReason.STOP
    return CompletionResponse(
        choices=[
            Choice(
                finish_reason=finish_reason,
                message=Message(
                    role=Role.ASSISTANT,
                    content=content,
                    tool_calls=tool_calls,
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


def _static_text(widget: Any) -> str:
    return str(widget._Static__content)


def _footer(app: SakeApp) -> str:
    return str(app.query_one("#key-hints").render())


def _messages(app: SakeApp) -> str:
    # User/system messages are MessageView; the assistant bubble is an
    # AssistantMessageView (Markdown). Both expose a ``.text`` property, so
    # querying each type and concatenating covers the full transcript
    # transparently. (AssistantMessageView is a Markdown subclass, not a
    # MessageView subclass, so the two queries don't overlap.)
    views = [*app.query(MessageView), *app.query(AssistantMessageView)]
    return "\n".join(view.text for view in views)


def _host_idle(app: SakeApp) -> bool:
    """True when the host reports the active session idle (no running turn).

    Phase C-H2 replaced ``app._turn_worker is None`` with the host snapshot as
    the idle/run source of truth.
    """
    if app.host is None or app.active_session_id is None:
        return True
    return app.host.snapshot(app.active_session_id).status.value == "idle"


# ---------------------------------------------------------------------------
# Wave-2 integration tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_spinner_appears_during_turn_and_finalises(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ActionSpinner is mounted during a turn and finalised (stopped) after."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    # SlowProvider: yields a short pause before the text delta so we can
    # observe the spinner while the turn is in flight.
    import asyncio

    class SlowProvider(FakeProvider):
        async def stream_chat_completion(
            self,
            messages: list[MessageInput],
            model: str | None = None,
            **kwargs: Any,
        ) -> AsyncIterator[StreamEvent]:
            await asyncio.sleep(0.05)
            yield StreamEvent(type="text", delta="hello")
            yield StreamEvent(type="done", response=self.responses.pop(0))

    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=SlowProvider([_response("hello")]),
    )
    app = SakeApp(runtime=runtime)

    async with app.run_test() as pilot:
        # Start the turn but don't wait for it to complete yet
        pilot.app.call_from_thread = pilot.app.call_from_thread  # ensure it's there
        # Submit the turn (runs in a worker, returns immediately)
        await pilot.app.submit_text("hi")

        # After submit_text returns, the turn has completed — spinner was
        # mounted and stopped.  Verify spinner is gone (stopped, not removed;
        # ActionSpinner.stop() replaces the text, doesn't remove the widget).
        spinners = list(pilot.app.query(ActionSpinner))
        # At least one spinner must have been created
        assert len(spinners) >= 1
        # The active spinner reference should be cleared (done)
        assert pilot.app._active_spinner is None
        # Each spinner rendered its finalised text (stop() sets a tick-stopped state)
        for s in spinners:
            assert s._done is True


@pytest.mark.asyncio
async def test_tool_call_done_keeps_spinner_and_bash_start_updates_wait_line(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
    )
    app = SakeApp(runtime=runtime)

    async with app.run_test() as pilot:
        await pilot.app._mount_spinner()
        tool_response = _response(
            "",
            tool_calls=[_tool_call("call-1", "bash", '{"command": "echo hi"}')],
        )
        await pilot.app._on_stream_event(
            StreamEvent(type="done", response=tool_response)
        )
        spinner = pilot.app._active_spinner
        assert spinner is not None
        assert spinner._done is False

        await pilot.app._on_tool_event(
            ToolEvent(
                phase="start",
                tool_call_id="call-1",
                tool_name="bash",
                arguments={"command": "echo hi"},
            )
        )
        spinner_text = _static_text(spinner)
        assert "Running shell command…" in spinner_text
        assert "Esc×2 to interrupt" not in spinner_text  # noqa: RUF001
        assert "Heating the kettle" not in spinner_text


@pytest.mark.asyncio
async def test_composer_placeholder_and_focus_ring_css(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sake.app.tui.chrome import APP_CSS
    from sake.app.tui.widgets import COMPOSER_PLACEHOLDER, Composer

    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test() as pilot:
        composer = pilot.app.query_one("#prompt-input", Composer)
        assert composer.placeholder == COMPOSER_PLACEHOLDER
        assert "#input-bar:focus-within" in APP_CSS
        assert "AssistantMessageView" in APP_CSS
        assert "border-top: solid $scrollbar;" in APP_CSS


@pytest.mark.asyncio
async def test_welcome_banner_helper_renders_compact_header_without_changelog(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sake.app.tui.blocks import WelcomeBox
    from sake.app.tui.chrome import show_welcome_banner

    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test() as pilot:
        show_welcome_banner(pilot.app)
        await pilot.pause()
        box = pilot.app.query_one("#welcome", WelcomeBox)
        rendered = _static_text(box)
        assert "s a k e" in rendered
        assert "乾杯 · cheers" in rendered
        assert "Recent changes:" not in rendered


@pytest.mark.asyncio
async def test_tool_event_renders_tool_call_view(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A tool start event emitted through the bus appends an ActivityGroupView."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
    )
    app = SakeApp(runtime=runtime)

    async with app.run_test(size=(80, 24)) as pilot:
        # Emit a fake tool event directly through the session bus
        event = ToolEvent(
            phase="start",
            tool_call_id="call-1",
            tool_name="bash",
            arguments={"command": "echo hi"},
        )
        await pilot.app.runtime.session.emit_tool_event(event)
        await pilot.pause()
        await pilot.pause()

        # An ActivityGroupView widget should now be in the transcript
        transcript = pilot.app.query_one("#transcript", VerticalScroll)
        groups = list(transcript.query(ActivityGroupView))
        assert len(groups) >= 1
        assert not list(pilot.app.query(ToolCallView))
        # The group holds a step for the emitted tool
        assert groups[0].steps[0].tool_name == "bash"


@pytest.mark.asyncio
async def test_trust_prompt_renders_inline_radio_and_resolves(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """First-visit trust gate renders InlineRadioSelect; selecting 'Yes' resolves it."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    ws = tmp_path / "workspace"
    ws.mkdir()

    app = SakeApp(workspace=ws)

    async with app.run_test() as pilot:
        # Give the on_mount worker a moment to reach the trust prompt
        await pilot.pause()
        await pilot.pause()

        radios = list(pilot.app.query(InlineRadioSelect))
        assert len(radios) >= 1, "Expected an InlineRadioSelect to be mounted"

        # Select "Yes" — the first option; press Enter on the focused OptionList
        await pilot.press("enter")
        await pilot.pause()

        # Future should be resolved; the widget removes itself after selection
        # Check: trust was accepted (runtime should now be built)
        assert pilot.app.trusted is True


@pytest.mark.asyncio
async def test_assistant_output_renders_markdown_via_stream(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Streamed assistant markdown (heading + fenced code) lands in the
    AssistantMessageView source and renders Markdown blocks."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))

    class MarkdownProvider(FakeProvider):
        async def stream_chat_completion(
            self,
            messages: list[MessageInput],
            model: str | None = None,
            **kwargs: Any,
        ) -> AsyncIterator[StreamEvent]:
            yield StreamEvent(type="text", delta="## Result\n\n")
            yield StreamEvent(type="text", delta="```python\nprint(1)\n```\n")
            yield StreamEvent(type="done", response=self.responses.pop(0))

    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=MarkdownProvider(
            [_response("## Result\n\n```python\nprint(1)\n```\n")]
        ),
    )
    app = SakeApp(runtime=runtime)

    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.app.submit_text("show me")
        await pilot.pause()
        await pilot.pause()

        views = list(pilot.app.query(AssistantMessageView))
        assert len(views) == 1
        md = views[0]
        # The streamed markdown survives intact in the source (heading + fence).
        assert "## Result" in md.source
        assert "```python" in md.source
        assert "[notes]" not in md.source  # sanity: no stray injection


# ---------------------------------------------------------------------------
# Tail-follow / scroll behavior.
#
# At size=(80,24) the #transcript VerticalScroll viewport is ~18 rows; mounting
# ~25+ Static lines overflows it so scrolling becomes possible. These tests pin
# the contract BEFORE the anchor() migration and must stay green after it.
# ---------------------------------------------------------------------------


def _build_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SakeApp:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    return SakeApp(runtime=runtime)


async def _overflow_transcript(pilot: Any, n_lines: int = 30) -> VerticalScroll:
    """Mount enough Static lines to overflow the transcript viewport."""
    transcript = pilot.app.query_one("#transcript", VerticalScroll)
    await transcript.mount(*[Static(f"line {i}") for i in range(n_lines)])
    await pilot.pause()
    await pilot.pause()
    return transcript


@pytest.mark.asyncio
async def test_pinned_view_follows_tail_on_mount(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When the view is at the bottom, new content keeps it pinned to the tail."""
    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        transcript = await _overflow_transcript(pilot)
        # Drive to bottom.
        transcript.scroll_end(animate=False)
        await pilot.pause()
        assert transcript.scroll_offset.y == transcript.max_scroll_y

        # Mount more content via a path that triggers the tail-follow gate.
        await pilot.app._append_message("system", "more tail content")
        await pilot.pause()
        await pilot.pause()

        # View stayed pinned at the bottom.
        assert transcript.scroll_offset.y == transcript.max_scroll_y


@pytest.mark.asyncio
async def test_scrolled_up_view_does_not_follow_tail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When the user scrolled up, new content does NOT yank the view down."""
    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        transcript = await _overflow_transcript(pilot)
        transcript.scroll_end(animate=False)
        await pilot.pause()
        assert transcript.scroll_offset.y == transcript.max_scroll_y

        # Scroll up >=2 lines (beats the _pinned 1-line tolerance).
        transcript.scroll_relative(y=-5, animate=False)
        await pilot.pause()
        assert transcript.scroll_offset.y < transcript.max_scroll_y

        # New content arrives.
        await pilot.app._append_message("system", "more content while scrolled up")
        await pilot.pause()
        await pilot.pause()

        # View did NOT jump to the bottom — tail-follow correctly suppressed.
        assert transcript.scroll_offset.y < transcript.max_scroll_y


@pytest.mark.asyncio
async def test_anchor_releases_on_scroll_up_and_rearms_at_bottom(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """anchor() releases when the user scrolls up, and re-arms at the bottom.

    This is the post-migration contract (replaces the old _pinned 1-line
    tolerance test). With anchor(), scrolling up releases tail-follow; scrolling
    back to the exact bottom re-engages it automatically — a latent bug fixed
    by the migration (the old manual scroll_end gate never re-armed).
    """
    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        transcript = await _overflow_transcript(pilot)
        # The transcript is anchored on mount (SakeApp.on_mount), so it should
        # already be pinned at the bottom after overflow content mounts.
        transcript.scroll_end(animate=False)
        await pilot.pause()
        assert transcript.scroll_offset.y == transcript.max_scroll_y

        # Scrolling up releases the anchor (mimics a user scrolling away).
        transcript.scroll_relative(y=-5, animate=False)
        await pilot.pause()
        # Record the "scrolled up" position; new content must NOT move it.
        scrolled_up_y = transcript.scroll_offset.y
        assert scrolled_up_y < transcript.max_scroll_y

        # New content arrives while released — view stays put.
        await pilot.app._append_message("system", "content while scrolled up")
        await pilot.pause()
        await pilot.pause()
        assert transcript.scroll_offset.y == scrolled_up_y

        # User returns to the bottom — anchor re-arms.
        transcript.scroll_end(animate=False)
        await pilot.pause()
        assert transcript.scroll_offset.y == transcript.max_scroll_y

        # And now new content follows the tail again.
        await pilot.app._append_message("system", "more tail content")
        await pilot.pause()
        await pilot.pause()
        assert transcript.scroll_offset.y == transcript.max_scroll_y


@pytest.mark.asyncio
async def test_theme_switch_persists_and_restores(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sake.config import load_prefs

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    app = SakeApp(runtime=runtime)
    async with app.run_test() as pilot:
        await pilot.app.submit_text("/theme nord")
        assert pilot.app.theme == "nord"  # live switch
        assert "Theme set to nord" in _messages(pilot.app)

    assert load_prefs().theme == "nord"  # persisted to global settings.json

    # A fresh launch restores the saved theme on mount.
    runtime2 = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    app2 = SakeApp(runtime=runtime2)
    async with app2.run_test() as pilot:
        assert pilot.app.theme == "nord"


@pytest.mark.asyncio
async def test_theme_unknown_name_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sake.config import load_prefs

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    app = SakeApp(runtime=runtime)
    async with app.run_test() as pilot:
        before = pilot.app.theme
        await pilot.app.submit_text("/theme no-such-theme")
        assert pilot.app.theme == before  # unchanged — invalid name ignored
        assert "Unknown theme" in _messages(pilot.app)

    assert load_prefs().theme is None  # not persisted


# ---------------------------------------------------------------------------
# §A goodbye message — logo + title + resume command on exit
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_quit_shows_goodbye_with_resume_command(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    app = SakeApp(runtime=runtime)
    session_id = runtime.record.meta.id

    async with app.run_test() as pilot:
        await pilot.app.submit_text("/quit")
        body = _messages(pilot.app)
        # The resume command lands in the scrollback with the real session id…
        assert f"sake --resume {session_id}" in body
        # …and the ochoko farewell panel is present.
        assert "乾杯" in body


@pytest.mark.asyncio
async def test_goodbye_message_handles_missing_title(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An empty/blank title falls back to a generic label without crashing."""
    from sake.app.welcome import goodbye_banner

    msg = goodbye_banner("   ", "20260618-120000-abcd")
    assert "Session  session" in msg  # blank → "session"
    assert "sake --resume 20260618-120000-abcd" in msg

    msg_none = goodbye_banner(None, None)
    assert "Session  session" in msg_none
    assert "Resume" not in msg_none  # no id line when id is missing


# ---------------------------------------------------------------------------
# §B Ctrl+C three-state machine + two-stage interrupt
#
# Phase C-H2: interrupt state is read from ``host.snapshot(active_session_id)``
# and steer/abort call ``host.ster``/``host.cancel`` — there is no Textual
# worker to fake. A running turn is simulated by launching a host-owned turn
# with a blocking ``on_turn`` so the host reports RUNNING.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ctrl_c_clears_nonempty_input(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """State 1: Ctrl+C with text in the composer clears it, never quits."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    app = SakeApp(runtime=runtime)

    async with app.run_test() as pilot:
        composer = app.query_one("#prompt-input")
        composer.text = "half-typed thought"
        await pilot.app.action_ctrl_c()
        await pilot.pause()
        assert composer.text == ""
        assert app._exit is False  # did NOT quit


@pytest.mark.asyncio
async def test_ctrl_c_idle_does_not_quit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """First Ctrl+C at idle arms the exit gesture but does not quit.

    A second press within the interrupt window exits (covered separately).
    """
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    app = SakeApp(runtime=runtime)

    async with app.run_test() as pilot:
        assert app.query_one("#prompt-input").text == ""
        assert _host_idle(app)  # idle
        await pilot.app.action_ctrl_c()
        await pilot.pause()
        assert app._exit is False  # did NOT quit
        assert app._last_ctrl_c is not None  # armed for the second press
        assert "Press Ctrl+C again to exit" in _footer(app)
        assert "Ctrl+C" not in _messages(app)


@pytest.mark.asyncio
async def test_ctrl_d_idle_quits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ctrl+D quits when idle + empty input (the new quit key)."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    app = SakeApp(runtime=runtime)

    async with app.run_test() as pilot:
        assert app.query_one("#prompt-input").text == ""
        assert _host_idle(app)  # idle
        await pilot.app.action_ctrl_d()
        await pilot.pause()
        body = _messages(app)
        assert "sake --resume" in body  # goodbye fired
        assert app._exit is True


@pytest.mark.asyncio
async def test_ctrl_d_does_not_quit_with_draft(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ctrl+D with text in the composer preserves the draft (no quit)."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    app = SakeApp(runtime=runtime)

    async with app.run_test() as pilot:
        composer = app.query_one("#prompt-input")
        composer.text = "half-typed thought"
        await pilot.app.action_ctrl_d()
        await pilot.pause()
        assert composer.text == "half-typed thought"
        assert app._exit is False  # did NOT quit


@pytest.mark.asyncio
async def test_escape_idle_is_noop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ESC at idle does nothing (it only interrupts a running turn)."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    app = SakeApp(runtime=runtime)

    async with app.run_test() as pilot:
        assert _host_idle(app)  # idle
        await pilot.app.action_escape()
        await pilot.pause()
        assert app._exit is False
        body = _messages(app)
        assert "interrupt" not in body.lower()


@pytest.mark.asyncio
async def test_ctrl_c_does_not_quit_while_typing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression guard: typing must never be punished with a quit."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    app = SakeApp(runtime=runtime)

    async with app.run_test() as pilot:
        composer = app.query_one("#prompt-input")
        composer.text = "x"
        await pilot.app.action_ctrl_c()
        await pilot.pause()
        assert app._exit is False
        composer.text = "y"
        await pilot.app.action_ctrl_c()
        await pilot.pause()
        assert app._exit is False


@pytest.mark.asyncio
async def test_ctrl_c_first_press_when_running_arms(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """State 2: running turn + 1st Ctrl+C arms exit, never steers or aborts."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    app = SakeApp(runtime=runtime)
    steered: list[tuple[str, str]] = []
    turn_started = asyncio.Event()

    async def blocking_turn(_ctx: object) -> None:
        turn_started.set()
        # Block until the test aborts; the turn body just has to stay
        # in-flight so the host reports RUNNING.
        await asyncio.sleep(10)

    async with app.run_test() as pilot:
        await pilot.pause()
        monkeypatch.setattr(app.host, "steer", lambda sid, t: steered.append((sid, t)))
        # Launch a host-owned turn that stays in-flight (RUNNING).
        await app.host.submit(app.active_session_id, "x", on_turn=blocking_turn)
        await turn_started.wait()
        assert app.host.snapshot(app.active_session_id).status.value == "running"

        await pilot.app.action_ctrl_c()
        await pilot.pause()
        assert steered == []  # no steering message queued
        assert "(interrupted)" not in _messages(app)
        assert not app.runtime.steering_queue
        assert app._last_ctrl_c is not None  # armed for the second press
        assert "stop the turn and exit" in _footer(app)
        assert "Ctrl+C" not in _messages(app)
        # Still RUNNING — the first press does not abort.
        assert app.host.snapshot(app.active_session_id).status.value == "running"
        # Clean up the in-flight turn so the app can shut down.
        await app.host.cancel(app.active_session_id)


@pytest.mark.asyncio
async def test_ctrl_c_second_press_aborts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """State 3: 2nd Ctrl+C within the window aborts the turn AND exits."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    app = SakeApp(runtime=runtime)
    cancelled: list[str] = []
    turn_started = asyncio.Event()

    async def blocking_turn(_ctx: object) -> None:
        turn_started.set()
        await asyncio.sleep(10)

    async with app.run_test() as pilot:
        await pilot.pause()
        original_cancel = app.host.cancel

        async def spy_cancel(sid: str) -> None:
            cancelled.append(sid)
            await original_cancel(sid)

        monkeypatch.setattr(app.host, "cancel", spy_cancel)
        await app.host.submit(app.active_session_id, "x", on_turn=blocking_turn)
        await turn_started.wait()
        # Simulate the 1st press already happened (streak armed, within window).
        app._last_ctrl_c = time.monotonic()
        await pilot.app.action_ctrl_c()
        await pilot.pause()
        assert cancelled == [app.active_session_id]  # host.cancel called
        assert "Interrupted" in _messages(app)
        assert app._exit is True  # abort then exit
        # Abort persists the terminal CANCELLED state (H3).
        assert app.host.snapshot(app.active_session_id).status.value == "cancelled"


@pytest.mark.asyncio
async def test_ctrl_c_twice_within_window_at_idle_exits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two Ctrl+C presses inside the window at idle quit the app."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    app = SakeApp(runtime=runtime)

    async with app.run_test() as pilot:
        assert _host_idle(app)
        await pilot.app.action_ctrl_c()
        await pilot.pause()
        assert app._exit is False  # first press only arms
        assert app._last_ctrl_c is not None
        await pilot.app.action_ctrl_c()
        await pilot.pause()
        assert app._exit is True
        assert "sake --resume" in _messages(app)  # goodbye fired


@pytest.mark.asyncio
async def test_cancelled_turn_does_not_render_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A mid-stream cancel makes the loop return LoopStatus.CANCELLED; the turn
    must NOT surface that as an '**error:**' (the abort path shows '■ stopped').

    Guards the seam at runner.py:203 (CancelledError → CANCELLED, no orphan
    assistant entry) and app.py's CANCELLED branch that swallows the error line.
    """
    import asyncio

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))

    class CancellingProvider(FakeProvider):
        async def stream_chat_completion(
            self,
            messages: list[MessageInput],
            model: str | None = None,
            **kwargs: Any,
        ) -> AsyncIterator[StreamEvent]:
            yield StreamEvent(type="text", delta="thinking")
            raise asyncio.CancelledError

    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=CancellingProvider([_response("never")]),
    )
    app = SakeApp(runtime=runtime)

    async with app.run_test() as pilot:
        await pilot.app.submit_text("hi")
        body = _messages(app)
        assert "**error:**" not in body  # not rendered as an error
        assert "cancelled" not in body.lower()
        # No orphan assistant entry was appended for the aborted stream.
        kinds = [e.kind_value for e in runtime.session.tape.entries]
        assert "assistant" not in kinds


@pytest.mark.asyncio
async def test_truncated_empty_reply_surfaces_error_and_closes_thinking(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sake.app.tui.turn_state import TurnState
    from sake.app.tui.turn_view import ThinkingBlock

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    error_text = (
        "Response truncated at max_tokens (finish_reason=length) with empty "
        "output; increase max_tokens or reduce reasoning effort."
    )
    truncated = CompletionResponse(
        choices=[
            Choice(
                finish_reason=FinishReason.LENGTH,
                message=Message(role=Role.ASSISTANT, content=""),
            )
        ]
    )

    class TruncatedProvider(FakeProvider):
        def __init__(self, response: CompletionResponse) -> None:
            super().__init__([response])
            self.calls = 0

        async def stream_chat_completion(
            self,
            messages: list[MessageInput],
            model: str | None = None,
            **kwargs: Any,
        ) -> AsyncIterator[StreamEvent]:
            self.calls += 1
            yield StreamEvent(type="thinking_start", delta="Considering")
            yield StreamEvent(type="thinking_delta", delta=" options")
            yield StreamEvent(type="done", response=self.responses.pop(0))

    provider = TruncatedProvider(truncated)
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=provider,
    )
    app = SakeApp(runtime=runtime)

    async with app.run_test() as pilot:
        await pilot.app.submit_text("hello")
        await pilot.pause()

        assert error_text in _messages(app)
        assert provider.calls == 1
        role_tags = [str(w._Static__content) for w in pilot.app.query(".role-tag")]
        assert not any("auto" in tag for tag in role_tags)
        assert app._transcript.state_machine.state is TurnState.FAILED
        assert app._transcript.active_thinking is None
        thinking_blocks = list(pilot.app.query(ThinkingBlock))
        assert thinking_blocks
        assert all(block.finished for block in thinking_blocks)


# ---------------------------------------------------------------------------
# §B task-tree widget wiring
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_task_tree_hidden_when_empty(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With no tasks, the #task-tree widget is hidden."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    app = SakeApp(runtime=runtime)

    async with app.run_test() as pilot:
        await pilot.pause()
        sidebar = app.query_one("#sidebar")
        assert sidebar.display is False


@pytest.mark.asyncio
async def test_task_tree_shows_after_task_command(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """/task add fills the hidden sidebar without opening it."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    app = SakeApp(runtime=runtime)

    async with app.run_test() as pilot:
        await pilot.app.submit_text("/task add wire the feature")
        await pilot.pause()
        sidebar = app.query_one("#sidebar")
        tree = app.query_one("#task-tree", TaskTree)
        assert sidebar.display is False
        assert "wire the feature" in tree._build_text()
        await pilot.press("f2")
        await pilot.pause()
        assert sidebar.display is True


@pytest.mark.asyncio
async def test_task_tree_reflects_nested_subtasks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A subtask nests under its parent in the rendered tree."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    app = SakeApp(runtime=runtime)

    async with app.run_test() as pilot:
        await pilot.app.submit_text("/task add parent")
        await pilot.pause()
        await pilot.app.submit_text("/task add child --parent T1")
        await pilot.pause()
        sidebar = app.query_one("#sidebar")
        tree = app.query_one("#task-tree", TaskTree)
        assert sidebar.display is False
        text = tree._build_text()
        assert "T1 parent" in text
        assert "T1.1 child" in text


@pytest.mark.asyncio
async def test_task_tree_lives_in_sidebar_not_dock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The task tree is mounted in the right sidebar; transcript remains in main."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    app = SakeApp(runtime=runtime)

    async with app.run_test() as pilot:
        await pilot.pause()
        body = app.query_one("#body")
        main_col = app.query_one("#main-col")
        sidebar = app.query_one("#sidebar", SidebarView)
        transcript = app.query_one("#transcript")
        tree = app.query_one("#task-tree", TaskTree)

        assert main_col.parent is body
        assert sidebar.parent is body
        assert transcript.parent is main_col
        assert sidebar in list(tree.ancestors_with_self)


# ---------------------------------------------------------------------------
# §4 /sessions picker
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_sessions_picker_groups_sessions_by_day(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The picker lists saved sessions grouped under day-header separators."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    store = FileTapeStore(tmp_path / "sessions")
    store.create(cwd=tmp_path, profile="a", model="m", title="first")
    store.create(cwd=tmp_path, profile="b", model="m", title="second")

    picker = SessionsPicker(store.list())
    opts = list(picker._build_options())
    # at least one disabled day-header present
    assert any(o.disabled for o in opts)
    # both sessions are selectable options carrying their session id
    saved_ids = {m.id for m in store.list()}
    opt_ids = {o.id for o in opts if not o.disabled}
    assert saved_ids <= opt_ids
    # titles appear in the option labels
    labels = "\n".join(o.prompt for o in opts if not o.disabled)
    assert "first" in labels
    assert "second" in labels


@pytest.mark.asyncio
async def test_sessions_picker_renders_titles_literally(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Titles are user text: the list must not parse them as Rich markup."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    store = FileTapeStore(tmp_path / "sessions")
    record = store.create(cwd=tmp_path, title="[/] boom")
    runtime = build_app_runtime(tmp_path, store=store, session_id=record.meta.id)
    app = SakeApp(runtime=runtime)

    async with app.run_test() as pilot:
        await pilot.pause()
        app.push_screen(SessionsPicker(store.list()))
        await pilot.pause()
        assert app.screen.query_one("#sessions-list", OptionList)._markup is False
        await pilot.press("escape")
        await pilot.pause()


@pytest.mark.asyncio
async def test_sessions_picker_empty_list_has_no_selectable_options(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    picker = SessionsPicker([])
    opts = list(picker._build_options())
    assert [o for o in opts if not o.disabled] == []


@pytest.mark.asyncio
async def test_sessions_command_picker_switches_active_host_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    store = FileTapeStore(tmp_path / "sessions")
    first = store.create(cwd=tmp_path, title="first")
    second = store.create(cwd=tmp_path, title="second")
    runtime = build_app_runtime(tmp_path, store=store, session_id=first.meta.id)
    app = SakeApp(runtime=runtime)

    async with app.run_test() as pilot:
        await pilot.pause()

        from sake.app.tui.dock_picker import DockPicker as _DockPicker

        async def choose_second(_question: object) -> str | None:
            return second.meta.id

        monkeypatch.setattr(
            pilot.app.query_one(_DockPicker), "ask_nullable", choose_second
        )
        await pilot.app.submit_text("/sessions")

        assert pilot.app.runtime is not runtime
        assert pilot.app.runtime.record.meta.id == second.meta.id
        assert pilot.app.runtime.record.meta.title == "second"
        assert pilot.app.active_session_id == second.meta.id
        assert "Resumed session" in _messages(app)


@pytest.mark.asyncio
async def test_editor_command_replaces_composer_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("EDITOR", "test-editor")
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    app = SakeApp(runtime=runtime)
    calls: list[list[str]] = []

    @contextmanager
    def fake_terminal():
        yield

    def fake_call(args: list[str], **_kwargs: object) -> object:
        calls.append(args)
        Path(args[1]).write_text("edited text", encoding="utf-8")
        return SimpleNamespace(returncode=0)

    async with app.run_test() as pilot:
        composer = app.query_one("#prompt-input")
        composer.text = "draft"
        monkeypatch.setattr(app, "suspend", lambda: fake_terminal())
        monkeypatch.setattr("subprocess.run", fake_call)

        await pilot.app.submit_text("/editor")

        assert calls and calls[0][0] == "test-editor"
        assert composer.text == "edited text"


# ---------------------------------------------------------------------------
# DockPicker tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_dock_picker_mounted_in_dock_and_hidden(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DockPicker is mounted in #dock and starts hidden."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    from sake.app.tui.dock_picker import DockPicker

    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    app = SakeApp(runtime=runtime)
    async with app.run_test() as pilot:
        await pilot.pause()
        picker = pilot.app.query_one("#dock-picker", DockPicker)
        assert picker.styles.display == "none"
        dock = pilot.app.query_one("#dock", DockView)
        assert picker in dock.children


@pytest.mark.asyncio
async def test_dock_picker_ask_shows_options_and_enter_resolves(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ask() shows picker, Enter on highlighted resolves with value."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    from sake.agent.harness.ask import Choice as AskChoice
    from sake.agent.harness.ask import Question
    from sake.app.tui.dock_picker import DockPicker

    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    app = SakeApp(runtime=runtime)
    async with app.run_test() as pilot:
        await pilot.pause()
        picker = pilot.app.query_one("#dock-picker", DockPicker)
        q = Question(
            prompt="Pick one",
            options=[
                AskChoice(label="Alpha", value="a"),
                AskChoice(label="Beta", value="b"),
            ],
        )
        task = asyncio.ensure_future(picker.ask(q))
        await pilot.pause()
        assert picker.styles.display == "block"
        # Picker has focus; Enter selects first highlighted item
        await pilot.press("enter")
        await pilot.pause()
        result = await asyncio.wait_for(task, timeout=2.0)
        assert result == "a"
        assert picker.styles.display == "none"


@pytest.mark.asyncio
async def test_dock_picker_esc_returns_cancel_sentinel(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Esc returns the cancel sentinel (deny value or options[0].value)."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    from sake.agent.harness.ask import Choice as AskChoice
    from sake.agent.harness.ask import Question
    from sake.app.tui.dock_picker import DockPicker

    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    app = SakeApp(runtime=runtime)
    async with app.run_test() as pilot:
        await pilot.pause()
        picker = pilot.app.query_one("#dock-picker", DockPicker)
        q = Question(
            prompt="Trust?",
            options=[
                AskChoice(label="Yes", value="accept"),
                AskChoice(label="No", value="deny"),
            ],
        )
        task = asyncio.ensure_future(picker.ask(q))
        await pilot.pause()
        await pilot.press("escape")
        await pilot.pause()
        result = await asyncio.wait_for(task, timeout=2.0)
        assert result == "deny"  # cancel sentinel is "deny" option
        assert picker.styles.display == "none"


@pytest.mark.asyncio
async def test_ask_user_uses_dock_picker_not_modal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """app.ask_user routes to DockPicker; no ModalScreen pushed."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    from sake.agent.harness.ask import Choice as AskChoice
    from sake.agent.harness.ask import Question
    from sake.app.tui.dock_picker import DockPicker

    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    app = SakeApp(runtime=runtime)
    async with app.run_test() as pilot:
        await pilot.pause()
        # Confirm no modal screen is pushed — screen stack stays at depth 1
        initial_screen_count = len(pilot.app.screen_stack)
        picker = pilot.app.query_one("#dock-picker", DockPicker)
        q = Question(
            prompt="Pick",
            options=[
                AskChoice(label="A", value="a"),
                AskChoice(label="B", value="b"),
            ],
        )
        task = asyncio.ensure_future(pilot.app.ask_user(q))
        await pilot.pause()
        # Screen stack unchanged (no modal pushed)
        assert len(pilot.app.screen_stack) == initial_screen_count
        assert picker.styles.display == "block"
        await pilot.press("enter")
        await pilot.pause()
        result = await asyncio.wait_for(task, timeout=2.0)
        assert result == "a"


# ---------------------------------------------------------------------------
# §C Phase C-H2 — TUI owns an in-process AgentHost
#
# mount() builds (or accepts) one AgentHost, opens the active session through
# it, and the host is execution truth. Shutdown calls host.stop() exactly once.
# No subprocess/socket/listener is created (in-process host, no remote attach).
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_host_mount_exposes_agent_host_and_active_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """on_mount builds an AgentHost and opens the active session through it."""
    from sake.host import AgentHost

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    app = SakeApp(runtime=runtime)

    async with app.run_test() as pilot:
        await pilot.pause()
        # The host is the execution owner; the active session is loaded in it.
        assert isinstance(pilot.app.host, AgentHost)
        assert pilot.app.active_session_id == runtime.record.meta.id
        assert runtime.record.meta.id in {m.id for m in pilot.app.host.list_sessions()}


@pytest.mark.asyncio
async def test_host_injected_at_construction_is_used(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A prebuilt host injected at construction is the host the app uses."""
    from sake.host import AgentHost, HostConfig

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    store = FileTapeStore(tmp_path / "sessions")
    host = AgentHost(
        workspace=tmp_path,
        store=store,
        session_factory=build_app_runtime,
        config=HostConfig(),
    )
    app = SakeApp(host=host)

    async with app.run_test() as pilot:
        await pilot.pause()
        assert pilot.app.host is host  # same instance retained


@pytest.mark.asyncio
async def test_host_shutdown_calls_stop_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """App shutdown calls host.stop() exactly once (no orphan host)."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    app = SakeApp(runtime=runtime)

    stops: list[int] = []
    async with app.run_test() as pilot:
        await pilot.pause()
        original = pilot.app.host.stop

        async def counting_stop() -> None:
            stops.append(1)
            await original()

        pilot.app.host.stop = counting_stop  # type: ignore[method-assign]
        # Exit the app — shutdown must drain the host.
        pilot.app.exit()

    assert stops == [1]  # exactly one host.stop()


@pytest.mark.asyncio
async def test_host_mount_creates_no_socket_or_listener(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The in-process host never opens a network socket or listener.

    (We assert on ``socket.socket`` only — the status bar legitimately shells
    out to ``git`` for the branch name, so we do not blanket-patch subprocess.)
    """
    import socket

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))

    sock_calls: list[object] = []
    monkeypatch.setattr(socket, "socket", lambda *a, **k: sock_calls.append(a))

    app = SakeApp(runtime=runtime)
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.app.submit_text("hello")
        await pilot.pause()
        await pilot.pause()

    assert sock_calls == []


@pytest.mark.asyncio
async def test_host_resume_flag_delegates_session_selection_to_host(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """mount with a session_id routes session selection through the injected host.

    When a host is injected without a pre-built runtime, mount calls
    host.open_session(session_id) — the host owns selection, not a fresh build.
    """
    from sake.host import AgentHost, HostConfig

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    store = FileTapeStore(tmp_path / "sessions")
    # Pre-create a session so it can be "resumed" by id.
    existing = build_app_runtime(tmp_path, store=store)
    resume_id = existing.record.meta.id

    host = AgentHost(
        workspace=tmp_path,
        store=store,
        session_factory=build_app_runtime,
        config=HostConfig(),
    )
    opened_ids: list[str | None] = []
    original_open = host.open_session

    def spy_open(session_id: str | None = None):  # type: ignore[override]
        opened_ids.append(session_id)
        return original_open(session_id)

    host.open_session = spy_open  # type: ignore[method-assign]

    # Inject host without a pre-built runtime so mount uses host.open_session.
    app = SakeApp(host=host, session_id=resume_id)
    async with app.run_test() as pilot:
        await pilot.pause()
        # The host opened the specific resumed session, not a fresh one.
        assert resume_id in opened_ids
        assert None not in opened_ids
        assert pilot.app.active_session_id == resume_id


@pytest.mark.asyncio
async def test_host_failed_mount_stops_partially_started_host(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A host set before mount fails is stopped on shutdown — no orphan.

    If mount() raises after app.host is already set (e.g. open_session fails),
    on_unmount still calls host.stop() exactly once.
    """
    from textual.worker import WorkerFailed

    from sake.host import AgentHost, HostConfig

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    store = FileTapeStore(tmp_path / "sessions")

    host = AgentHost(
        workspace=tmp_path,
        store=store,
        session_factory=build_app_runtime,
        config=HostConfig(),
    )
    stops: list[int] = []
    original_stop = host.stop

    async def spy_stop() -> None:
        stops.append(1)
        await original_stop()

    host.stop = spy_stop  # type: ignore[method-assign]

    # Make open_session raise to simulate a partially-started host (mount fails
    # after app.host is set but before a session is registered).
    def failing_open(session_id: str | None = None):  # type: ignore[override]
        raise RuntimeError("simulated open_session failure")

    host.open_session = failing_open  # type: ignore[method-assign]

    # Inject host without runtime so mount goes through host.open_session.
    # run_test() re-raises WorkerFailed when the mount worker raises — suppress
    # it so we can assert the host was stopped despite the mount failure.
    app = SakeApp(host=host)
    try:
        async with app.run_test() as pilot:
            await pilot.pause()
    except WorkerFailed:
        pass

    # on_unmount called host.stop() — the partially-started host is not orphaned.
    assert stops == [1]


# ---------------------------------------------------------------------------
# §C-S Slice 2: scheduler wiring via ensure_host
# ---------------------------------------------------------------------------


def test_ensure_host_no_jobs_has_empty_services(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With no configured jobs, ensure_host produces a host with no services."""
    from sake import config as cfg
    from sake.app.tui.host_adoption import ensure_host

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))

    # Patch effective_prefs to return empty jobs (default OFF).
    monkeypatch.setattr(cfg, "effective_prefs", lambda _ws: cfg.Prefs())

    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    app = SakeApp(runtime=runtime)
    host = ensure_host(app)
    assert host.services == []


def test_ensure_host_with_job_attaches_scheduler(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With one configured job, ensure_host attaches a Scheduler service."""
    from sake import config as cfg
    from sake.app.tui.host_adoption import ensure_host
    from sake.host.scheduler import Scheduler

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))

    job = cfg.JobConfig(
        name="nudge",
        session_id="s1",
        prompt="Nudge the agent.",
        trigger="heartbeat",
        interval_seconds=60.0,
        source="heartbeat",
    )
    monkeypatch.setattr(
        cfg, "effective_prefs", lambda _ws: cfg.Prefs(scheduler_jobs=[job])
    )

    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    app = SakeApp(runtime=runtime)
    host = ensure_host(app)
    assert len(host.services) == 1
    assert isinstance(host.services[0], Scheduler)


# ---------------------------------------------------------------------------
# §5 /profile switcher
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_profile_direct_name_switches_runtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """/profile <name> (direct-name path) rebuilds the runtime under that profile.

    Uses the packaged built-in ``reviewer`` profile (tools = ["read"]) so no
    workspace fixture is needed.  Asserts:
    - ``app.active_profile.name == "reviewer"``
    - the new runtime is a different object (fresh session)
    - a system message confirms the switch
    """
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    app = SakeApp(runtime=runtime)

    async with app.run_test() as pilot:
        await pilot.pause()
        old_runtime = pilot.app.runtime

        await pilot.app.submit_text("/profile reviewer")
        await pilot.pause()
        await pilot.pause()

        assert pilot.app.active_profile is not None
        assert pilot.app.active_profile.name == "reviewer"
        # A fresh session means a new runtime object.
        assert pilot.app.runtime is not old_runtime
        # Confirmation message rendered in transcript.
        assert "Switched agent persona to reviewer" in _messages(pilot.app)


@pytest.mark.asyncio
async def test_profile_unknown_name_shows_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """/profile <unknown> renders an error and leaves the runtime unchanged."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    app = SakeApp(runtime=runtime)

    async with app.run_test() as pilot:
        await pilot.pause()
        old_runtime = pilot.app.runtime

        await pilot.app.submit_text("/profile does-not-exist")
        await pilot.pause()
        await pilot.pause()

        # Runtime unchanged — no switch happened.
        assert pilot.app.runtime is old_runtime
        assert pilot.app.active_profile is None
        assert "Unknown agent persona" in _messages(pilot.app)


@pytest.mark.asyncio
async def test_mount_starts_owned_host_and_unmount_stops_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An injected unstarted host is adopted: mount starts it once, unmount
    stops it once, and no turn task outlives the app."""
    from sake.host import AgentHost, HostConfig
    from sake.host.lifecycle import HostLifecycle

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    store = FileTapeStore(tmp_path / "sessions")
    runtime = build_app_runtime(tmp_path, store=store)
    host = AgentHost(
        workspace=tmp_path,
        store=store,
        session_factory=build_app_runtime,
        config=HostConfig(),
    )

    class _CountingService:
        def __init__(self) -> None:
            self.starts = 0
            self.stops = 0

        async def start(self, host: object) -> None:
            self.starts += 1

        async def stop(self) -> None:
            self.stops += 1

    svc = _CountingService()
    host.services.append(svc)

    app = SakeApp(host=host, runtime=runtime)
    async with app.run_test() as pilot:
        await pilot.pause()
        assert svc.starts == 1
        assert host.lifecycle_state is HostLifecycle.STARTED
        pilot.app.exit()

    assert svc.stops == 1
    assert host.lifecycle_state is HostLifecycle.STOPPED
    assert all(t.done() for bucket in host._all_tasks.values() for t in bucket)


@pytest.mark.asyncio
async def test_mount_leaves_caller_started_host_running(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A host already STARTED when injected stays caller-owned: the TUI
    neither restarts it on mount nor stops it on unmount."""
    from sake.host import AgentHost, HostConfig
    from sake.host.lifecycle import HostLifecycle

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    store = FileTapeStore(tmp_path / "sessions")
    runtime = build_app_runtime(tmp_path, store=store)
    host = AgentHost(
        workspace=tmp_path,
        store=store,
        session_factory=build_app_runtime,
        config=HostConfig(),
    )

    class _CountingService:
        def __init__(self) -> None:
            self.starts = 0
            self.stops = 0

        async def start(self, host: object) -> None:
            self.starts += 1

        async def stop(self) -> None:
            self.stops += 1

    svc = _CountingService()
    host.services.append(svc)
    await host.start()  # the caller owns the lifecycle

    app = SakeApp(host=host, runtime=runtime)
    async with app.run_test() as pilot:
        await pilot.pause()
        assert svc.starts == 1  # mount did not restart it

    assert svc.stops == 0  # unmount did not stop the caller's host
    assert host.lifecycle_state is HostLifecycle.STARTED


@pytest.mark.asyncio
async def test_mount_with_empty_scheduler_jobs_makes_no_provider_calls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Empty ``scheduler_jobs`` → no services, and mounting triggers zero
    provider calls."""
    from sake import config as cfg

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setattr(cfg, "effective_prefs", lambda _ws: cfg.Prefs())

    class _CountingProvider(FakeProvider):
        def __init__(self) -> None:
            super().__init__([_response("done")])
            self.calls = 0

        async def create_chat_completion(self, messages, model=None, **kwargs):
            self.calls += 1
            return await super().create_chat_completion(messages, model, **kwargs)

        async def stream_chat_completion(self, messages, model=None, **kwargs):
            self.calls += 1
            gen = super().stream_chat_completion(messages, model, **kwargs)
            async for event in gen:
                yield event

    provider = _CountingProvider()
    runtime = build_app_runtime(
        tmp_path, store=FileTapeStore(tmp_path / "sessions"), provider=provider
    )

    app = SakeApp(runtime=runtime)
    async with app.run_test() as pilot:
        await pilot.pause()
        assert pilot.app.host is not None
        assert pilot.app.host.services == []

    assert provider.calls == 0


@pytest.mark.asyncio
async def test_spinner_stays_live_across_streaming_and_tool_calls_above_composer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Turn status stays anchored above composer through text, tool, and follow-up."""
    from sake.agent.tools.types import ToolResult

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    app = SakeApp(runtime=runtime)

    async with app.run_test(size=(90, 24)) as pilot:
        await pilot.pause()
        slot = pilot.app.query_one("#turn-status")
        assert slot.size.height == 0
        assert slot.display is False

        await pilot.app._mount_spinner()
        await pilot.pause()
        assert slot.size.height == 1
        assert slot.display is True
        spinner = pilot.app._active_spinner
        assert spinner is not None
        assert spinner.parent is slot

        # Streaming text must keep the live indicator running instead of stopping it.
        await pilot.app._on_stream_event(StreamEvent(type="text_start"))
        await pilot.app._on_stream_event(StreamEvent(type="text", delta="checking..."))
        assert pilot.app._active_spinner is spinner
        assert spinner._done is False
        assert "Writing…" in _static_text(spinner)

        # Tool calls emitted after streamed text still update the same live spinner.
        tool_resp = _response(
            "checking...",
            tool_calls=[_tool_call("c1", "bash", '{"command": "echo hi"}')],
        )
        await pilot.app._on_stream_event(StreamEvent(type="done", response=tool_resp))
        await pilot.app._on_tool_event(
            ToolEvent(
                phase="start",
                tool_call_id="c1",
                tool_name="bash",
                arguments={"command": "echo hi"},
            )
        )
        assert pilot.app._active_spinner is spinner
        assert "Running shell command…" in _static_text(spinner)

        await pilot.app._on_tool_event(
            ToolEvent(
                phase="finish",
                tool_call_id="c1",
                tool_name="bash",
                result=ToolResult(
                    tool_call_id="c1",
                    tool_name="bash",
                    status="ok",
                    content="hi",
                ),
            )
        )
        assert pilot.app._active_spinner is spinner
        assert "Thinking…" in _static_text(spinner)

        pilot.app._stop_spinner()
        assert pilot.app._active_spinner is None
        assert spinner._done is True
        await pilot.pause()
        assert slot.size.height == 0
        assert slot.display is False
        assert not slot.children


@pytest.mark.asyncio
async def test_composer_stays_visible_on_short_viewport_with_picker_and_autocomplete(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Short viewports clamp dock overlays so the input bar stays on-screen."""
    import asyncio

    from sake.app.commands.picker import PickerOption, PickerRequest
    from sake.app.tui.dock_picker import DockPicker

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    app = SakeApp(runtime=runtime)

    async with app.run_test(size=(60, 15)) as pilot:
        await pilot.pause()
        composer = pilot.app.query_one("#prompt-input")
        input_bar = pilot.app.query_one("#input-bar")

        composer.text = "/"
        composer.post_message(composer.TextChanged("/"))
        await pilot.pause()
        assert input_bar.region.height >= 3
        assert input_bar.region.bottom <= pilot.app.size.height

        composer.text = ""
        composer.post_message(composer.TextChanged(""))
        await pilot.pause()

        picker = pilot.app.query_one("#dock-picker", DockPicker)
        task = asyncio.ensure_future(
            picker.ask_nullable(
                PickerRequest(
                    prompt="Pick one",
                    options=[
                        PickerOption(label=f"Option {i}", value=f"v{i}")
                        for i in range(15)
                    ],
                )
            )
        )
        await pilot.pause()
        assert input_bar.region.height >= 3
        assert input_bar.region.bottom <= pilot.app.size.height

        await pilot.press("escape")
        await pilot.pause()
        assert await task is None


def _cancelled_child_task() -> asyncio.Task[Any]:
    child = asyncio.create_task(asyncio.sleep(3600))
    child.cancel()
    return child


@pytest.mark.asyncio
async def test_command_flow_resume_run_settles_when_only_submission_task_cancelled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sake.agent.loop import LoopStatus
    from sake.app.tui import command_flow, ui_sync
    from sake.host import HostSubmission

    settled: list[Any] = []

    async def _settle(app, final_loop, sid, runtime, **kwargs):
        settled.append(final_loop)

    monkeypatch.setattr(command_flow, "settle_final_turn", _settle)
    monkeypatch.setattr(ui_sync, "finish_turn_chrome", lambda app: None)

    child = _cancelled_child_task()

    class _Host:
        def snapshot(self, sid: str) -> Any:
            return SimpleNamespace(status=SimpleNamespace(value="paused"))

        async def resume(self, sid: str, *, on_turn: Any) -> HostSubmission:
            return HostSubmission(child)

    runtime = object()
    controller = SimpleNamespace(
        host=_Host(),
        runtime=runtime,
        active_session_id="s1",
        app=SimpleNamespace(active_session_id="s1"),
    )
    await command_flow.resume_run(controller)
    assert len(settled) == 1
    assert settled[0].status is LoopStatus.CANCELLED
    assert settled[0].stop_reason == "cancelled"


@pytest.mark.asyncio
async def test_command_flow_resume_run_reraises_when_caller_cancelled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sake.app.tui import command_flow, ui_sync
    from sake.host import HostSubmission

    settled: list[Any] = []

    async def _settle(app, final_loop, sid, runtime, **kwargs):
        settled.append(final_loop)

    monkeypatch.setattr(command_flow, "settle_final_turn", _settle)
    monkeypatch.setattr(ui_sync, "finish_turn_chrome", lambda app: None)
    child = asyncio.create_task(asyncio.sleep(3600))
    started = asyncio.Event()

    class _Host:
        def snapshot(self, sid: str) -> Any:
            return SimpleNamespace(status=SimpleNamespace(value="paused"))

        async def resume(self, sid: str, *, on_turn: Any) -> HostSubmission:
            started.set()
            return HostSubmission(child)

    runtime = object()
    controller = SimpleNamespace(
        host=_Host(),
        runtime=runtime,
        active_session_id="s1",
        app=SimpleNamespace(active_session_id="s1"),
    )
    task = asyncio.create_task(command_flow.resume_run(controller))
    await asyncio.wait_for(started.wait(), timeout=1.0)
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert settled == []
    await asyncio.gather(child, return_exceptions=True)

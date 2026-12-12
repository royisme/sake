"""Tests for TUI PromptSuggestion slot, five guards, three-way Tab, and hints."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from rich.cells import cell_len
from textual.widgets import OptionList

from sake import config
from sake.agent.harness.ask import Choice, Question
from sake.agent.runtime.events import PromptSuggestion
from sake.agent.runtime.tape import TapeEntryKind
from sake.app.build import build_app_runtime
from sake.app.commands.picker import PickerOption, PickerRequest
from sake.app.tui import SakeApp, ui_sync
from sake.app.tui.approval_panel import ApprovalPanel
from sake.app.tui.key_hints import KeyHint, KeyHintBar, hints_for_state
from sake.app.tui.live_sessions import switch_session
from sake.app.tui.slash_complete import SlashAutocomplete
from sake.app.tui.suggestion import _PROMPT_SUGGESTION_NOTICE, sanitize_suggestion
from sake.app.tui.views.dock import DockView
from sake.host import HostRunSnapshot, HostRunStatus
from sake.provider.client import ProviderClient
from sake.provider.types import (
    Choice as CompletionChoice,
)
from sake.provider.types import (
    CompletionResponse,
    FinishReason,
    Message,
    MessageInput,
    Role,
    StreamEvent,
)
from sake.session import FileTapeStore


def _build_app(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    store: FileTapeStore | None = None,
) -> SakeApp:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(
        tmp_path,
        store=store or FileTapeStore(tmp_path / "sessions"),
        trusted=True,
    )
    return SakeApp(runtime=runtime, workspace=tmp_path, trusted=True)


def _anchor(app: SakeApp) -> int:
    anchor = PromptSuggestion.anchor_of(app.runtime.record.tape)
    assert anchor is not None
    return anchor


def _plain_hints(app: SakeApp) -> str:
    return app.query_one("#key-hints", KeyHintBar).render().plain


def test_sanitize_suggestion_handles_multiline_quotes_width_and_slash() -> None:
    assert sanitize_suggestion("") == ""
    assert sanitize_suggestion("   \n\t \n") == ""
    assert (
        sanitize_suggestion('\n  "Run pytest now"  \nsecond line') == "Run pytest now"
    )
    assert sanitize_suggestion("  'Check git diff' ") == "Check git diff"
    assert sanitize_suggestion('""') == ""
    assert sanitize_suggestion("  /help  ") == ""
    assert sanitize_suggestion('  "/model"  ') == ""

    wide = "你好世界" * 40
    truncated = sanitize_suggestion(wide, max_cells=120)
    assert cell_len(truncated) <= 120
    assert truncated != ""
    assert sanitize_suggestion("abc", max_cells=0) == ""


def test_hints_for_state_places_tab_accept_first_only_when_idle_or_done() -> None:
    idle_left, _ = hints_for_state("idle", suggestion=True)
    assert idle_left[0] == KeyHint("Tab", "Accept")
    assert idle_left[1] == KeyHint("Enter", "Send")

    done_narrow, _ = hints_for_state("done", narrow=True, suggestion=True)
    assert done_narrow == [KeyHint("Tab", "Accept"), KeyHint("Enter", "Send")]

    warn_left, _ = hints_for_state("idle", context_warn=True, suggestion=True)
    assert warn_left == [
        KeyHint("Tab", "Accept"),
        KeyHint("/compact", "Compact"),
        KeyHint("/new", "New session"),
    ]

    for busy in ("thinking", "running", "awaiting", "failed", "interrupted"):
        assert hints_for_state(busy, suggestion=True) == hints_for_state(busy)

    bar = KeyHintBar("idle")
    bar.set_suggestion(True)
    assert "Tab Accept" in bar.build_text("idle", 120, suggestion=True).plain
    bar.set_state("done")
    assert bar._suggestion is True


@pytest.mark.asyncio
async def test_five_guards_and_single_process_notify(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _build_app(tmp_path, monkeypatch)
    notices: list[str] = []

    async with app.run_test(size=(120, 28)) as pilot:
        await pilot.pause()
        orig_notify = pilot.app.notify
        pilot.app.notify = lambda msg, *a, **kw: (
            notices.append(str(msg)),
            orig_notify(msg, *a, **kw),
        )[-1]

        rt = pilot.app.runtime
        rt.record.tape.append_user("first question")
        sid = rt.record.meta.id
        anchor = _anchor(pilot.app)
        bus = rt.session.bus
        dock = pilot.app.query_one("#dock", DockView)
        composer = dock.composer

        assert bus.has_listener(PromptSuggestion) is True

        # Empty sanitized text does not set suggestion or notify.
        await bus.emit(PromptSuggestion(sid, anchor, '  "/help"  '))
        await pilot.pause()
        assert composer.suggestion == ""
        assert notices == []

        # Guard 1: wrong session id.
        await bus.emit(PromptSuggestion("other-session", anchor, "Run tests"))
        await pilot.pause()
        assert composer.suggestion == ""

        # Guard 2: stale anchor.
        await bus.emit(PromptSuggestion(sid, anchor + 999, "Run tests"))
        await pilot.pause()
        assert composer.suggestion == ""

        # Guard 3: non-idle/done state.
        sm = pilot.app.controller._transcript.state_machine
        sm.start_turn("busy")
        await bus.emit(PromptSuggestion(sid, anchor, "Run tests"))
        await pilot.pause()
        assert composer.suggestion == ""
        sm.complete_turn()
        ui_sync.sync_chrome(pilot.app.controller)

        # Guard 4: host snapshot RUNNING even if transcript is done.
        real_host = pilot.app.host
        pilot.app.host = SimpleNamespace(
            snapshot=lambda _sid: HostRunSnapshot(
                session_id=sid, status=HostRunStatus.RUNNING
            )
        )
        await bus.emit(PromptSuggestion(sid, anchor, "Run tests"))
        await pilot.pause()
        assert composer.suggestion == ""
        pilot.app.host = real_host

        # Guard 5a: non-empty composer.
        composer.text = "draft"
        await bus.emit(PromptSuggestion(sid, anchor, "Run tests"))
        await pilot.pause()
        assert composer.suggestion == ""
        composer.text = ""

        # Guard 5b: input history browsing mode.
        await pilot.press("up")
        await pilot.pause()
        assert composer.input_history_browsing is True
        composer.text = ""
        await bus.emit(PromptSuggestion(sid, anchor, "Run tests"))
        await pilot.pause()
        assert composer.suggestion == ""
        composer.reset_input_history()

        # Guard 5c: slash dropdown open.
        await pilot.press(*"/he")
        await pilot.pause()
        assert dock.slash_complete.display is True
        await bus.emit(PromptSuggestion(sid, anchor, "Run tests"))
        await pilot.pause()
        assert composer.suggestion == ""
        dock.hide_slash_complete()
        composer.text = ""

        # Guard 5d: dock picker open.
        picker = dock.dock_picker
        picker_task = asyncio.create_task(
            picker.ask_nullable(
                PickerRequest(
                    prompt="Pick",
                    options=[PickerOption(label="one", value="1")],
                )
            )
        )
        await pilot.pause()
        assert picker.is_open is True
        await bus.emit(PromptSuggestion(sid, anchor, "Run tests"))
        await pilot.pause()
        assert composer.suggestion == ""
        picker.query_one(OptionList).focus()
        await pilot.press("escape")
        await pilot.pause()
        assert await picker_task is None

        # Guard 5e: approval panel open.
        panel = dock.approval_panel
        assert isinstance(panel, ApprovalPanel)
        q = Question(
            prompt="Allow tool `bash`?\n\nls",
            options=[
                Choice(label="Once", value="once"),
                Choice(label="Deny", value="deny"),
            ],
        )
        approval_task = asyncio.create_task(pilot.app.ask_user(q))
        await pilot.pause()
        await pilot.pause()
        assert panel.is_open is True
        await bus.emit(PromptSuggestion(sid, anchor, "Run tests"))
        await pilot.pause()
        assert composer.suggestion == ""
        await pilot.press("n")
        await asyncio.wait_for(approval_task, timeout=2.0)
        await pilot.pause()

        # Valid delivery: displays suggestion and notifies exactly once.
        await bus.emit(PromptSuggestion(sid, anchor, '  "Run pytest"  \nextra'))
        await pilot.pause()
        assert composer.suggestion == "Run pytest"
        assert notices == [_PROMPT_SUGGESTION_NOTICE]
        assert _plain_hints(pilot.app).startswith("Tab Accept")

        # Second valid delivery does not notify again.
        await bus.emit(PromptSuggestion(sid, anchor, "Check ruff"))
        await pilot.pause()
        assert composer.suggestion == "Check ruff"
        assert notices == [_PROMPT_SUGGESTION_NOTICE]


@pytest.mark.asyncio
async def test_three_way_tab_right_arrow_and_conservative_enter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _build_app(tmp_path, monkeypatch)

    async with app.run_test(size=(120, 28)) as pilot:
        await pilot.pause()
        rt = pilot.app.runtime
        rt.record.tape.append_user("hello")
        sid = rt.record.meta.id
        anchor = _anchor(pilot.app)
        dock = pilot.app.query_one("#dock", DockView)
        composer = dock.composer
        ac = pilot.app.query_one("#slash-complete", SlashAutocomplete)

        submitted: list[str] = []
        pilot.app.controller._start_turn = lambda text, **_kw: submitted.append(text)

        # Case 4: Tab with no suggestion and no dropdown swallows key and keeps focus.
        await pilot.press("tab")
        await pilot.pause()
        assert pilot.app.focused is composer
        assert composer.text == ""

        # Case 1: Slash dropdown visible with selection -> Tab completes command.
        await pilot.press(*"/he")
        await pilot.pause()
        assert ac.display is True
        assert ac.selected_command == "help"
        await pilot.press("tab")
        await pilot.pause()
        assert ac.display is False
        assert composer.text == "/help "
        assert pilot.app.focused is composer
        composer.text = ""

        # Case 2: Empty-state slash dropdown (/zzzz) ignores ghost & keeps focus.
        await pilot.press(*"/zzzz")
        await pilot.pause()
        assert ac.display is True
        assert ac.selected_command is None
        composer.suggestion = "should not insert"
        await pilot.press("tab")
        await pilot.pause()
        assert composer.text == "/zzzz"
        assert pilot.app.focused is composer
        dock.hide_slash_complete()
        composer.text = ""
        composer.suggestion = ""

        # D2=A: Enter on empty composer with ghost suggestion does nothing.
        await rt.session.bus.emit(PromptSuggestion(sid, anchor, "Run full suite"))
        await pilot.pause()
        assert composer.suggestion == "Run full suite"
        await pilot.press("enter")
        await pilot.pause()
        assert submitted == []
        assert composer.text == ""
        assert composer.suggestion == "Run full suite"

        # Case 3: Tab accepts ghost suggestion without submitting, clearing hint.
        await pilot.press("tab")
        await pilot.pause()
        assert submitted == []
        assert composer.text == "Run full suite"
        assert composer.suggestion == ""
        assert "Tab Accept" not in _plain_hints(pilot.app)
        composer.text = ""

        # Right arrow uses native TextArea acceptance.
        await rt.session.bus.emit(PromptSuggestion(sid, anchor, "Inspect logs"))
        await pilot.pause()
        assert composer.suggestion == "Inspect logs"
        await pilot.press("right")
        await pilot.pause()
        assert submitted == []
        assert composer.text == "Inspect logs"
        assert composer.suggestion == ""
        assert "Tab Accept" not in _plain_hints(pilot.app)


@pytest.mark.asyncio
async def test_suggestion_toggled_debounce_clear_points_and_session_rebind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = FileTapeStore(tmp_path / "sessions")
    app = _build_app(tmp_path, monkeypatch, store=store)

    async with app.run_test(size=(120, 28)) as pilot:
        await pilot.pause()
        dock = pilot.app.query_one("#dock", DockView)
        composer = dock.composer
        toggles: list[bool] = []
        orig_set_suggestion = dock.key_hints.set_suggestion
        dock.key_hints.set_suggestion = lambda active: (
            toggles.append(active),
            orig_set_suggestion(active),
        )[-1]

        rt = pilot.app.runtime
        rt.record.tape.append_user("prompt 1")
        sid = rt.record.meta.id
        anchor = _anchor(pilot.app)

        # Prefix typing consumes suggestion without re-posting SuggestionToggled.
        await rt.session.bus.emit(PromptSuggestion(sid, anchor, "run pytest"))
        await pilot.pause()
        assert toggles == [True]
        assert "Tab Accept" in _plain_hints(pilot.app)

        await pilot.press(*"run ")
        await pilot.pause()
        assert composer.suggestion == "pytest"
        assert toggles == [True]
        assert "Tab Accept" in _plain_hints(pilot.app)

        # Clear point 1: submission clears residual suggestion.
        started: list[str] = []
        pilot.app.controller._start_turn = lambda text, **_kw: started.append(text)
        await pilot.press("enter")
        await pilot.pause()
        assert started == ["run "]
        assert composer.text == ""
        assert composer.suggestion == ""
        assert toggles == [True, False]
        assert "Tab Accept" not in _plain_hints(pilot.app)

        # Clear point 2: non-idle/done apply_turn_state clears suggestion.
        await rt.session.bus.emit(PromptSuggestion(sid, anchor, "next task"))
        await pilot.pause()
        assert composer.suggestion == "next task"
        dock.apply_turn_state("thinking")
        await pilot.pause()
        assert composer.suggestion == ""
        dock.apply_turn_state("idle")
        await pilot.pause()

        # Clear point 4: history recall clears suggestion.
        await rt.session.bus.emit(PromptSuggestion(sid, anchor, "before history"))
        await pilot.pause()
        assert composer.suggestion == "before history"
        await pilot.press("up")
        await pilot.pause()
        assert composer.text == "prompt 1"
        assert composer.suggestion == ""
        composer.reset_input_history()
        composer.text = ""

        # Clear point 3: switch_session clears suggestion & rebinds bus.
        old_bus = rt.session.bus
        assert old_bus.has_listener(PromptSuggestion) is True
        await rt.session.bus.emit(PromptSuggestion(sid, anchor, "stale before switch"))
        await pilot.pause()
        assert composer.suggestion == "stale before switch"

        second = store.create(cwd=tmp_path, title="second")
        await switch_session(pilot.app.controller, second.meta.id)
        await pilot.pause()
        assert composer.suggestion == ""
        assert old_bus.has_listener(PromptSuggestion) is False
        new_bus = pilot.app.runtime.session.bus
        assert new_bus is not old_bus
        assert new_bus.has_listener(PromptSuggestion) is True

        # /reload rebinds PromptSuggestion listener to the rebuilt bus.
        pre_reload_bus = pilot.app.runtime.session.bus
        await pilot.app.submit_text("/reload")
        await pilot.pause()
        post_reload_bus = pilot.app.runtime.session.bus
        assert post_reload_bus is not pre_reload_bus
        assert pre_reload_bus.has_listener(PromptSuggestion) is False
        assert post_reload_bus.has_listener(PromptSuggestion) is True


class _E2EStubProvider(ProviderClient):
    def __init__(
        self,
        *,
        stream_replies: list[str] | None = None,
        side_replies: list[str] | None = None,
    ) -> None:
        super().__init__({"provider": "openai", "model": "stub-default"})
        self._stream_replies = list(stream_replies or ["Main turn done."])
        self._side_replies = list(side_replies or ["Run pytest next"])
        self.stream_calls: list[str | None] = []
        self.completion_calls: list[str | None] = []

    async def create_chat_completion(
        self,
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> CompletionResponse:
        del messages, kwargs
        self.completion_calls.append(model)
        reply = self._side_replies.pop(0) if self._side_replies else "NONE"
        return CompletionResponse(
            choices=[
                CompletionChoice(
                    message=Message(role=Role.ASSISTANT, content=reply),
                    finish_reason=FinishReason.STOP,
                )
            ]
        )

    async def stream_chat_completion(
        self,
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamEvent]:
        del messages, kwargs
        self.stream_calls.append(model)
        reply = self._stream_replies.pop(0) if self._stream_replies else "Done."
        yield StreamEvent(type="text", delta=reply)
        yield StreamEvent(
            type="done",
            response=CompletionResponse(
                choices=[
                    CompletionChoice(
                        message=Message(role=Role.ASSISTANT, content=reply),
                        finish_reason=FinishReason.STOP,
                    )
                ]
            ),
        )


async def _wait_extension_tasks(app: SakeApp) -> None:
    assert app.runtime is not None
    manager = app.runtime.extension_manager
    assert manager is not None
    while True:
        tasks = [task for ctx in manager.contexts for task in list(ctx._tasks.values())]
        if not tasks:
            break
        await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.asyncio
async def test_e2e_prompt_suggest_closed_loop_with_fast_slot_untrusted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    config.save_prefs(config.Prefs(role_models={"fast": "stub-fast"}))

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    provider = _E2EStubProvider(
        stream_replies=["Tests are ready.", "All tests passed."],
        side_replies=["Run pytest next", "NONE"],
    )
    runtime = build_app_runtime(
        workspace,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=provider,
        trusted=False,
    )
    app = SakeApp(runtime=runtime, workspace=workspace, trusted=False)
    notices: list[str] = []

    async with app.run_test(size=(120, 28)) as pilot:
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()

        orig_notify = pilot.app.notify
        pilot.app.notify = lambda msg, *a, **kw: (
            notices.append(str(msg)),
            orig_notify(msg, *a, **kw),
        )[-1]

        dock = pilot.app.query_one("#dock", DockView)
        composer = dock.composer
        dock.focus_input()

        await pilot.press(*"Check the project")
        await pilot.press("enter")
        await pilot.app.workers.wait_for_complete()
        await _wait_extension_tasks(pilot.app)
        await pilot.pause()

        assert len(provider.stream_calls) == 1
        assert provider.completion_calls == ["stub-fast"]
        assert composer.suggestion == "Run pytest next"
        assert _plain_hints(pilot.app).startswith("Tab Accept")
        assert notices == [_PROMPT_SUGGESTION_NOTICE]
        assert not (workspace / ".sake").exists()

        entries = runtime.record.tape.entries
        finish_indices = [
            i
            for i, entry in enumerate(entries)
            if entry.kind_value == TapeEntryKind.EVENT
            and entry.payload.get("type") == "loop.finish"
            and entry.payload.get("data", {}).get("status") == "completed"
        ]
        assert len(finish_indices) == 1
        assert [
            (entry.kind_value, entry.payload.get("type"))
            for entry in entries[finish_indices[0] + 1 :]
        ] == [
            (TapeEntryKind.EVENT, "trace.turn_outcome"),
            (TapeEntryKind.EVENT, "host.run_state"),
        ]
        assert not any(
            "PromptSuggestion" in str(entry.kind_value)
            or "PromptSuggestion" in str(entry.payload)
            or "Run pytest next" in str(entry.payload)
            for entry in entries
        )
        assert (
            sum(1 for entry in entries if entry.kind_value == TapeEntryKind.USER) == 1
        )
        assert (
            sum(1 for entry in entries if entry.kind_value == TapeEntryKind.ASSISTANT)
            == 1
        )

        # Tab accepts into composer.text without starting a new turn.
        await pilot.press("tab")
        await pilot.pause()
        assert composer.text == "Run pytest next"
        assert composer.suggestion == ""
        assert len(provider.stream_calls) == 1

        # Enter sends the accepted prompt and clears suggestion.
        await pilot.press("enter")
        await pilot.pause()
        assert composer.suggestion == ""
        await pilot.app.workers.wait_for_complete()
        await _wait_extension_tasks(pilot.app)
        await pilot.pause()

        assert len(provider.stream_calls) == 2
        assert composer.suggestion == ""
        assert any(
            entry.kind_value == TapeEntryKind.USER
            and entry.payload.get("content") == "Run pytest next"
            for entry in runtime.record.tape.entries
        )


@pytest.mark.asyncio
async def test_e2e_prompt_suggest_default_makes_zero_side_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    provider = _E2EStubProvider(stream_replies=["Done."])
    runtime = build_app_runtime(
        workspace,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=provider,
        trusted=False,
    )
    app = SakeApp(runtime=runtime, workspace=workspace, trusted=False)

    async with app.run_test(size=(120, 28)) as pilot:
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()

        dock = pilot.app.query_one("#dock", DockView)
        dock.focus_input()
        await pilot.press(*"Say hi")
        await pilot.press("enter")
        await pilot.app.workers.wait_for_complete()
        await _wait_extension_tasks(pilot.app)
        await pilot.pause()

        assert len(provider.stream_calls) == 1
        assert provider.completion_calls == []
        assert dock.composer.suggestion == ""


@pytest.mark.parametrize("clear_key", ["backspace", "ctrl+c"])
@pytest.mark.asyncio
async def test_clearing_prefix_draft_clears_residual_ghost_suggestion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clear_key: str
) -> None:
    app = _build_app(tmp_path, monkeypatch)

    async with app.run_test(size=(120, 28)) as pilot:
        await pilot.pause()
        rt = pilot.app.runtime
        rt.record.tape.append_user("hello")
        sid = rt.record.meta.id
        anchor = _anchor(pilot.app)
        dock = pilot.app.query_one("#dock", DockView)
        composer = dock.composer
        dock.focus_input()

        await rt.session.bus.emit(PromptSuggestion(sid, anchor, "Run pytest next"))
        await pilot.pause()
        assert composer.suggestion == "Run pytest next"
        assert dock.key_hints._suggestion is True

        await pilot.press("R")
        await pilot.pause()
        assert composer.text == "R"
        assert composer.suggestion == "un pytest next"
        assert dock.key_hints._suggestion is True

        await pilot.press(clear_key)
        await pilot.pause()
        assert composer.text == ""
        assert composer.suggestion == ""
        assert dock.key_hints._suggestion is False
        assert "Tab Accept" not in _plain_hints(pilot.app)

        await pilot.press("tab")
        await pilot.pause()
        assert composer.text == ""
        assert composer.suggestion == ""

"""Regression tests for three code-review findings (branch feat/tui-pickers).

Fix 1 — ask_nullable first-session regression (dock_picker.py):
  Selecting the FIRST option in ask_nullable must return its id, not None.
  Esc must still return None.

Fix 2 — empty slash-dropdown must not swallow Enter (widgets.py Composer):
  When the dropdown is visible but has no highlighted command (e.g. "/nope"),
  pressing Enter must NOT be swallowed — the turn must still start.

Fix 3 — allow_custom belongs to Question, not to DockPicker.ask() (ask.py /
         router.py / dock_picker.py):
  - A Question with allow_custom=True rendered by DockPicker shows the sentinel
    and custom typing still resolves correctly.
  - question.options never contains the __custom__ sentinel for a non-DockPicker
    consumer.
  - _pick_model with a stub ask_user that returns the first option returns a
    real model id, never __custom__.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from textual.widgets import Input, OptionList

from sake.agent.harness.ask import Choice as AskChoice
from sake.agent.harness.ask import Question, auto_deny
from sake.app.build import build_app_runtime
from sake.app.tui import SakeApp
from sake.app.tui.dock_picker import CUSTOM, DockPicker
from sake.session import FileTapeStore

# ---------------------------------------------------------------------------
# Fix 1 — ask_nullable: first session must be selectable, Esc returns None
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ask_nullable_first_option_is_selectable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Selecting the first option in ask_nullable returns its id, not None.

    Regression: _cancel_value was set to options[0].value when no deny option
    existed, so ask_nullable returned None whenever the user selected the first
    item — the first session could never be resumed.
    """
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    app = SakeApp(runtime=runtime)

    async with app.run_test() as pilot:
        await pilot.pause()
        picker = pilot.app.query_one("#dock-picker", DockPicker)
        q = Question(
            prompt="Resume session",
            options=[
                AskChoice(label="Session A", value="session-aaa"),
                AskChoice(label="Session B", value="session-bbb"),
            ],
        )
        task = asyncio.ensure_future(picker.ask_nullable(q))
        await pilot.pause()

        # Select the first option (highlighted by default) with Enter.
        ol = picker.query_one("#picker-options", OptionList)
        ol.highlighted = 0
        await pilot.press("enter")
        await pilot.pause()

        result = await asyncio.wait_for(task, timeout=2.0)
        # Must be the first session id — NOT None.
        assert result == "session-aaa", (
            f"Expected 'session-aaa' but got {result!r}. "
            "First option was misidentified as cancel sentinel."
        )


@pytest.mark.asyncio
async def test_ask_nullable_esc_returns_none(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Esc on ask_nullable still returns None — cancellation must work."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    app = SakeApp(runtime=runtime)

    async with app.run_test() as pilot:
        await pilot.pause()
        picker = pilot.app.query_one("#dock-picker", DockPicker)
        q = Question(
            prompt="Resume session",
            options=[
                AskChoice(label="Session A", value="session-aaa"),
                AskChoice(label="Session B", value="session-bbb"),
            ],
        )
        task = asyncio.ensure_future(picker.ask_nullable(q))
        await pilot.pause()

        await pilot.press("escape")
        await pilot.pause()

        result = await asyncio.wait_for(task, timeout=2.0)
        assert result is None, f"Expected None on Esc, got {result!r}."


@pytest.mark.asyncio
async def test_ask_nullable_second_option_is_selectable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Selecting the second option in ask_nullable returns its id (sanity check)."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    app = SakeApp(runtime=runtime)

    async with app.run_test() as pilot:
        await pilot.pause()
        picker = pilot.app.query_one("#dock-picker", DockPicker)
        q = Question(
            prompt="Resume session",
            options=[
                AskChoice(label="Session A", value="session-aaa"),
                AskChoice(label="Session B", value="session-bbb"),
            ],
        )
        task = asyncio.ensure_future(picker.ask_nullable(q))
        await pilot.pause()

        ol = picker.query_one("#picker-options", OptionList)
        ol.highlighted = 1
        await pilot.press("enter")
        await pilot.pause()

        result = await asyncio.wait_for(task, timeout=2.0)
        assert result == "session-bbb"


# ---------------------------------------------------------------------------
# Fix 2 — empty-state slash dropdown must not swallow Enter
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_unknown_slash_command_enter_submits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Enter with an unknown /command in the composer submits the turn.

    Regression: when the autocomplete dropdown was visible but showed the
    empty-state row (no matching command), Enter was swallowed (prevent_default
    + action_select_current posted nothing) and the composer never submitted.
    """
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    app = SakeApp(runtime=runtime)

    async with app.run_test() as pilot:
        await pilot.pause()

        # Track whether a turn was started.
        started: list[str] = []
        original_start = pilot.app.controller._start_turn

        def _capture(text: str, **_kw) -> None:
            started.append(text)
            return original_start(text, **_kw)

        pilot.app.controller._start_turn = _capture  # type: ignore[method-assign]

        # Put an unknown slash command in the composer — dropdown shows but has
        # no highlighted (matched) command.
        composer = pilot.app.query_one("#prompt-input")
        composer.text = "/nope"
        composer.post_message(composer.TextChanged("/nope"))
        await pilot.pause()

        # Confirm the dropdown is visible but has no matching options.
        ac = pilot.app.query_one("#slash-complete")
        assert ac.display is True
        assert ac.selected_command is None, (
            "Expected no highlighted command for '/nope'. "
            "If the command now exists, use a different unknown name."
        )

        # Press Enter — must NOT be swallowed.
        await pilot.press("enter")
        await pilot.pause()

        assert len(started) == 1, (
            f"Expected 1 turn started, got {len(started)}. "
            "Enter was probably swallowed by the empty-state dropdown."
        )
        assert started[0] == "/nope"


# ---------------------------------------------------------------------------
# Fix 3 — allow_custom belongs to Question, not DockPicker.ask() parameter
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_question_allow_custom_drives_dock_picker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DockPicker shows the sentinel and custom typing resolves when allow_custom=True.

    The mechanism is now question.allow_custom — no allow_custom= kwarg on ask().
    """
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    app = SakeApp(runtime=runtime)

    async with app.run_test() as pilot:
        await pilot.pause()
        picker = pilot.app.query_one("#dock-picker", DockPicker)
        q = Question(
            prompt="Pick model",
            options=[
                AskChoice(label="model-a", value="model-a"),
                AskChoice(label="model-b", value="model-b"),
            ],
            allow_custom=True,
        )
        task = asyncio.ensure_future(picker.ask(q))
        await pilot.pause()

        ol = picker.query_one("#picker-options", OptionList)
        # 2 real options + 1 sentinel appended by DockPicker
        assert ol.option_count == 3
        last_opt = ol.get_option_at_index(ol.option_count - 1)
        assert str(last_opt.id) == CUSTOM

        # Select the sentinel to enter custom input mode
        ol.highlighted = ol.option_count - 1
        await pilot.press("enter")
        await pilot.pause()

        # Type a model and confirm
        ci = picker.query_one("#picker-custom-input", Input)
        ci.value = "my-new-model"
        await pilot.press("enter")
        await pilot.pause()

        result = await asyncio.wait_for(task, timeout=2.0)
        assert result == "my-new-model"


def test_question_allow_custom_not_in_options() -> None:
    """The __custom__ sentinel is NOT placed in question.options for non-DockPicker.

    auto_deny and any other non-TUI consumer receive only the real options —
    the CUSTOM sentinel never leaks into the options list from the router.
    """
    q = Question(
        prompt="Choose model",
        options=[
            AskChoice(label="model-x", value="model-x"),
            AskChoice(label="model-y", value="model-y"),
        ],
        allow_custom=True,
    )
    option_values = [c.value for c in q.options]
    assert CUSTOM not in option_values, (
        f"CUSTOM sentinel must not appear in question.options; got {option_values}"
    )


@pytest.mark.asyncio
async def test_pick_model_stub_ask_user_returns_real_model_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_pick_model with a stub ask_user that picks the first option returns a real id.

    Regression: _pick_model previously appended CUSTOM as a Choice in options,
    so auto_deny (which falls back to options[0]) could return '__custom__' if
    the first option happened to be the sentinel.  Now the sentinel is never in
    options; the stub picks options[0] which is always a real model id.
    """
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    from sake.app.commands import SlashCommandRouter

    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))

    # Stub ask_user: always returns the first option's value.
    async def first_option(question: Question) -> str:
        return question.options[0].value

    router = SlashCommandRouter(runtime, ask_user=first_option)

    # Stub _available_models to return a known list.
    async def fake_models(profile: str) -> list[str]:
        return ["real-model-1", "real-model-2"]

    router._available_models = fake_models  # type: ignore[method-assign]

    result = await router._pick_model("test-profile")
    assert result == "real-model-1", (
        f"Expected real model id, got {result!r}. "
        "CUSTOM sentinel must not appear in question.options."
    )
    assert result != CUSTOM, "Got __custom__ sentinel — Fix 3 regression."


@pytest.mark.asyncio
async def test_auto_deny_with_allow_custom_question_returns_real_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """auto_deny on an allow_custom Question returns a real model id, not __custom__.

    This verifies the contract that non-DockPicker consumers (headless server,
    ACP path) can never get CUSTOM back even on questions with allow_custom=True.
    """
    q = Question(
        prompt="Choose model",
        options=[
            AskChoice(label="model-x", value="model-x"),
            AskChoice(label="model-y", value="model-y"),
        ],
        allow_custom=True,
    )
    result = await auto_deny(q)
    assert result in ("model-x", "model-y"), f"Expected real model, got {result!r}"
    assert result != CUSTOM

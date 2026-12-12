"""Tests for the custom-model-entry feature.

Covers:
- DockPicker with allow_custom=True: sentinel appended, input mode activated
- DockPicker: typing custom name + Enter resolves with trimmed typed string
- DockPicker: empty Enter in input mode does not resolve
- DockPicker: Esc in input mode returns cancel sentinel
- DockPicker: prompt label rendered when question.prompt is set
- DockPicker: CUSTOM sentinel in options (appended externally) activates input mode
- _pick_model: custom sentinel present; choosing it + typing resolves with typed string
- LoginScreen._show_models: sentinel appended; choosing it swaps to custom input
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from textual.widgets import Input, OptionList, Static

from sake.agent.harness.ask import Choice as AskChoice
from sake.agent.harness.ask import Question
from sake.app.build import build_app_runtime
from sake.app.tui import SakeApp
from sake.app.tui.dock_picker import CUSTOM, DockPicker
from sake.session import FileTapeStore

# ---------------------------------------------------------------------------
# DockPicker - allow_custom behaviour
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_dock_picker_allow_custom_appends_sentinel(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When allow_custom=True, the option list ends with the custom sentinel."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    app = SakeApp(runtime=runtime)
    async with app.run_test() as pilot:
        await pilot.pause()
        picker = pilot.app.query_one("#dock-picker", DockPicker)
        q = Question(
            prompt="Pick model",
            options=[
                AskChoice(label="claude-3", value="claude-3"),
                AskChoice(label="claude-4", value="claude-4"),
            ],
            allow_custom=True,
        )
        task = asyncio.ensure_future(picker.ask(q))
        await pilot.pause()
        ol = picker.query_one("#picker-options", OptionList)
        # 2 real options + 1 sentinel
        assert ol.option_count == 3
        last_opt = ol.get_option_at_index(ol.option_count - 1)
        assert str(last_opt.id) == CUSTOM
        # cancel the task cleanly
        await pilot.press("escape")
        await pilot.pause()
        await asyncio.wait_for(task, timeout=2.0)


@pytest.mark.asyncio
async def test_dock_picker_custom_sentinel_activates_input_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Selecting the custom sentinel hides the list and shows the Input."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    app = SakeApp(runtime=runtime)
    async with app.run_test() as pilot:
        await pilot.pause()
        picker = pilot.app.query_one("#dock-picker", DockPicker)
        q = Question(
            prompt="Pick model",
            options=[
                AskChoice(label="claude-3", value="claude-3"),
                AskChoice(label="claude-4", value="claude-4"),
            ],
            allow_custom=True,
        )
        task = asyncio.ensure_future(picker.ask(q))
        await pilot.pause()

        ol = picker.query_one("#picker-options", OptionList)
        # Navigate to the last option (the sentinel) and select it
        ol.highlighted = ol.option_count - 1
        await pilot.press("enter")
        await pilot.pause()

        # Option list should be hidden; Input should be visible and focused
        assert not ol.display
        ci = picker.query_one("#picker-custom-input", Input)
        assert ci.has_class("visible")

        # cancel cleanly
        await pilot.press("escape")
        await pilot.pause()
        await asyncio.wait_for(task, timeout=2.0)


@pytest.mark.asyncio
async def test_dock_picker_custom_typing_resolves(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Typing a model name and pressing Enter resolves with the trimmed string."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    app = SakeApp(runtime=runtime)
    async with app.run_test() as pilot:
        await pilot.pause()
        picker = pilot.app.query_one("#dock-picker", DockPicker)
        q = Question(
            prompt="Pick model",
            options=[
                AskChoice(label="claude-3", value="claude-3"),
                AskChoice(label="claude-4", value="claude-4"),
            ],
            allow_custom=True,
        )
        task = asyncio.ensure_future(picker.ask(q))
        await pilot.pause()

        # Select the sentinel
        ol = picker.query_one("#picker-options", OptionList)
        ol.highlighted = ol.option_count - 1
        await pilot.press("enter")
        await pilot.pause()

        # Set the custom model name and confirm with Enter
        ci = picker.query_one("#picker-custom-input", Input)
        ci.value = "my-custom-model-v2"
        await pilot.press("enter")
        await pilot.pause()

        result = await asyncio.wait_for(task, timeout=2.0)
        assert result == "my-custom-model-v2"
        assert picker.styles.display == "none"


@pytest.mark.asyncio
async def test_dock_picker_custom_empty_enter_does_not_resolve(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Empty Enter in input mode is a no-op — the future stays pending."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    app = SakeApp(runtime=runtime)
    async with app.run_test() as pilot:
        await pilot.pause()
        picker = pilot.app.query_one("#dock-picker", DockPicker)
        q = Question(
            prompt="Pick model",
            options=[
                AskChoice(label="claude-3", value="claude-3"),
                AskChoice(label="claude-4", value="claude-4"),
            ],
            allow_custom=True,
        )
        task = asyncio.ensure_future(picker.ask(q))
        await pilot.pause()

        # Select the sentinel to enter input mode
        ol = picker.query_one("#picker-options", OptionList)
        ol.highlighted = ol.option_count - 1
        await pilot.press("enter")
        await pilot.pause()

        # Press Enter with empty input — future must stay pending
        await pilot.press("enter")
        await pilot.pause()
        assert not task.done(), "Future resolved on empty Enter — should not"

        # clean up with Esc
        await pilot.press("escape")
        await pilot.pause()
        await asyncio.wait_for(task, timeout=2.0)


@pytest.mark.asyncio
async def test_dock_picker_esc_in_custom_mode_returns_cancel_sentinel(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Esc while in custom-input mode returns the cancel sentinel."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    app = SakeApp(runtime=runtime)
    async with app.run_test() as pilot:
        await pilot.pause()
        picker = pilot.app.query_one("#dock-picker", DockPicker)
        q = Question(
            prompt="Pick model",
            options=[
                AskChoice(label="claude-3", value="claude-3"),
                AskChoice(label="claude-4", value="claude-4"),
            ],
            allow_custom=True,
        )
        task = asyncio.ensure_future(picker.ask(q))
        await pilot.pause()

        # Enter custom mode
        ol = picker.query_one("#picker-options", OptionList)
        ol.highlighted = ol.option_count - 1
        await pilot.press("enter")
        await pilot.pause()

        # Esc in input mode — should cancel
        await pilot.press("escape")
        await pilot.pause()
        result = await asyncio.wait_for(task, timeout=2.0)
        # cancel sentinel = options[0].value (no "deny" in list)
        assert result == "claude-3"
        assert picker.styles.display == "none"


@pytest.mark.asyncio
async def test_dock_picker_prompt_rendered(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When question.prompt is non-empty, the prompt Static becomes visible."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    app = SakeApp(runtime=runtime)
    async with app.run_test() as pilot:
        await pilot.pause()
        picker = pilot.app.query_one("#dock-picker", DockPicker)
        q = Question(
            prompt="Choose your fighter",
            options=[
                AskChoice(label="A", value="a"),
                AskChoice(label="B", value="b"),
            ],
        )
        task = asyncio.ensure_future(picker.ask(q))
        await pilot.pause()

        label = picker.query_one("#picker-prompt", Static)
        assert label.has_class("visible")
        # render() returns a Content object; str() gives us the plain text
        assert "Choose your fighter" in str(label.render())

        await pilot.press("escape")
        await pilot.pause()
        await asyncio.wait_for(task, timeout=2.0)


@pytest.mark.asyncio
async def test_dock_picker_custom_sentinel_via_options(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CUSTOM sentinel appended externally (via Question options) activates input."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    app = SakeApp(runtime=runtime)
    async with app.run_test() as pilot:
        await pilot.pause()
        picker = pilot.app.query_one("#dock-picker", DockPicker)
        # Sentinel appended externally — same pattern as _pick_model in router.py
        q = Question(
            prompt="Choose model",
            options=[
                AskChoice(label="model-a", value="model-a"),
                AskChoice(label="+ Custom model…", value=CUSTOM),
            ],
        )
        task = asyncio.ensure_future(picker.ask(q))
        await pilot.pause()

        # Select the sentinel (second option)
        ol = picker.query_one("#picker-options", OptionList)
        ol.highlighted = 1
        await pilot.press("enter")
        await pilot.pause()

        # Should be in custom mode
        assert not ol.display
        ci = picker.query_one("#picker-custom-input", Input)
        assert ci.has_class("visible")

        ci2 = picker.query_one("#picker-custom-input", Input)
        ci2.value = "typed-model"
        await pilot.press("enter")
        await pilot.pause()
        result = await asyncio.wait_for(task, timeout=2.0)
        assert result == "typed-model"


# ---------------------------------------------------------------------------
# LoginScreen: custom model sentinel in model list
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_login_show_models_includes_custom_sentinel(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_show_models with a model list always appends the custom sentinel."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    from sake.app.tui.screens.modals.login import LoginScreen

    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    app = SakeApp(runtime=runtime)
    async with app.run_test() as pilot:
        screen = LoginScreen()
        await pilot.app.push_screen(screen)
        await pilot.pause()

        await screen._show_models(["glm-4", "glm-5"])
        await pilot.pause()

        ol = screen.query_one("#login-models", OptionList)
        # 2 real models + sentinel
        assert ol.option_count == 3
        last = ol.get_option_at_index(2)
        assert str(last.id) == LoginScreen._CUSTOM_OPT_ID


@pytest.mark.asyncio
async def test_login_custom_sentinel_swaps_to_input(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Selecting the custom sentinel in the login model list shows the custom Input."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    from sake.app.tui.screens.modals.login import LoginScreen

    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    app = SakeApp(runtime=runtime)
    async with app.run_test() as pilot:
        screen = LoginScreen()
        screen._name = "work"
        await pilot.app.push_screen(screen)
        await pilot.pause()

        await screen._show_models(["glm-4"])
        await pilot.pause()

        # There should be 2 options: "glm-4" and the custom sentinel
        ol = screen.query_one("#login-models", OptionList)
        assert ol.option_count == 2

        # Trigger custom model selection (last option)
        ol.highlighted = ol.option_count - 1
        await pilot.press("enter")
        await pilot.pause()

        # Custom Input should now be present
        ci = screen.query_one("#login-custom-model", Input)
        assert ci is not None


@pytest.mark.asyncio
async def test_login_custom_input_saves_typed_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Typing a model in the custom input and clicking Save dismisses with it."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    import sake.auth as sake_auth
    from sake.app.tui.screens.modals.login import LoginScreen

    monkeypatch.setattr(sake_auth, "select_model", lambda *a, **kw: None)

    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    app = SakeApp(runtime=runtime)
    dismissed: list[dict[str, str] | None] = []

    async with app.run_test() as pilot:
        screen = LoginScreen()
        screen._name = "work"
        await pilot.app.push_screen(screen, callback=dismissed.append)
        await pilot.pause()

        await screen._show_models(["glm-4"])
        await pilot.pause()

        # Select the custom sentinel to swap to input form
        ol = screen.query_one("#login-models", OptionList)
        ol.highlighted = ol.option_count - 1
        await pilot.press("enter")
        await pilot.pause()

        # Set value in custom input and click Save
        ci = screen.query_one("#login-custom-model", Input)
        ci.value = "my-special-model"
        await pilot.click("#login-save-custom")
        await pilot.pause()

        assert len(dismissed) == 1
        assert dismissed[0] is not None
        assert dismissed[0]["model"] == "my-special-model"
        assert dismissed[0]["profile"] == "work"


# ---------------------------------------------------------------------------
# _pick_model: custom sentinel in router
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_pick_model_custom_entry_in_list(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_pick_model appends CUSTOM sentinel; when chosen, typed string is returned."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    from sake.app.commands import SlashCommandRouter

    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    app = SakeApp(runtime=runtime)

    async with app.run_test() as pilot:
        await pilot.pause()
        picker = pilot.app.query_one("#dock-picker", DockPicker)

        # Mock _available_models to return a known list
        async def fake_models(profile: str) -> list[str]:
            return ["model-x", "model-y"]

        # Build router wired to the app's DockPicker via ask_user
        router = SlashCommandRouter(runtime, ask_user=pilot.app.ask_user)
        router._available_models = fake_models  # type: ignore[method-assign]

        # Run _pick_model concurrently; pilot drives the picker
        task = asyncio.ensure_future(router._pick_model("myprofile"))
        await pilot.pause()
        await pilot.pause()

        # Picker should be visible with 3 options: 2 real models + sentinel
        ol = picker.query_one("#picker-options", OptionList)
        assert ol.option_count == 3

        # Navigate to and select the CUSTOM sentinel
        ol.highlighted = ol.option_count - 1
        await pilot.press("enter")
        await pilot.pause()

        # Set the custom model name and confirm
        ci = picker.query_one("#picker-custom-input", Input)
        ci.value = "openai/gpt-4.1"
        await pilot.press("enter")
        await pilot.pause()

        result = await asyncio.wait_for(task, timeout=2.0)
        assert result == "openai/gpt-4.1"


# ---------------------------------------------------------------------------
# searchable: filter input over a wide option set
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_searchable_shows_filter_and_focuses_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A searchable Question mounts a visible filter input that takes focus."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    app = SakeApp(runtime=runtime)
    async with app.run_test() as pilot:
        await pilot.pause()
        picker = pilot.app.query_one("#dock-picker", DockPicker)
        q = Question(
            prompt="Pick model",
            options=[
                AskChoice(label="deepseek-r1", value="deepseek-r1"),
                AskChoice(label="deepseek-v3", value="deepseek-v3"),
                AskChoice(label="gpt-4o", value="gpt-4o"),
            ],
            searchable=True,
        )
        task = asyncio.ensure_future(picker.ask(q))
        await pilot.pause()

        fi = picker.query_one("#picker-filter-input", Input)
        assert fi.has_class("visible")
        # Full list (3) renders under the filter, none filtered out yet
        ol = picker.query_one("#picker-options", OptionList)
        assert ol.option_count == 3

        await pilot.press("escape")
        await pilot.pause()
        await asyncio.wait_for(task, timeout=2.0)


@pytest.mark.asyncio
async def test_non_searchable_hides_filter_input(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A non-searchable Question (sessions/tool-approval) keeps the filter hidden."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    app = SakeApp(runtime=runtime)
    async with app.run_test() as pilot:
        await pilot.pause()
        picker = pilot.app.query_one("#dock-picker", DockPicker)
        q = Question(
            prompt="Approve?",
            options=[
                AskChoice(label="Allow", value="allow"),
                AskChoice(label="Deny", value="deny"),
            ],
        )
        task = asyncio.ensure_future(picker.ask(q))
        await pilot.pause()

        fi = picker.query_one("#picker-filter-input", Input)
        assert not fi.has_class("visible")

        await pilot.press("escape")
        await pilot.pause()
        await asyncio.wait_for(task, timeout=2.0)


@pytest.mark.asyncio
async def test_filter_narrows_then_restores_on_clear(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Typing narrows the list by substring; clearing restores all options."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    app = SakeApp(runtime=runtime)
    async with app.run_test() as pilot:
        await pilot.pause()
        picker = pilot.app.query_one("#dock-picker", DockPicker)
        q = Question(
            prompt="Pick model",
            options=[
                AskChoice(label="deepseek-r1", value="deepseek-r1"),
                AskChoice(label="deepseek-v3", value="deepseek-v3"),
                AskChoice(label="gpt-4o", value="gpt-4o"),
            ],
            searchable=True,
            allow_custom=True,
        )
        task = asyncio.ensure_future(picker.ask(q))
        await pilot.pause()

        fi = picker.query_one("#picker-filter-input", Input)
        ol = picker.query_one("#picker-options", OptionList)

        # 3 models + 1 custom sentinel = 4 before filtering
        assert ol.option_count == 4

        # Type "deepseek" — narrows to the two deepseek models + sentinel
        fi.value = "deepseek"
        await pilot.pause()
        assert ol.option_count == 3

        # Clear the filter — full list restored
        fi.value = ""
        await pilot.pause()
        assert ol.option_count == 4

        await pilot.press("escape")
        await pilot.pause()
        await asyncio.wait_for(task, timeout=2.0)


@pytest.mark.asyncio
async def test_enter_in_filter_confirms_highlighted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Enter in the filter input selects the highlighted option, not a no-op."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    app = SakeApp(runtime=runtime)
    async with app.run_test() as pilot:
        await pilot.pause()
        picker = pilot.app.query_one("#dock-picker", DockPicker)
        q = Question(
            prompt="Pick model",
            options=[
                AskChoice(label="deepseek-r1", value="deepseek-r1"),
                AskChoice(label="deepseek-v3", value="deepseek-v3"),
                AskChoice(label="gpt-4o", value="gpt-4o"),
            ],
            searchable=True,
        )
        task = asyncio.ensure_future(picker.ask(q))
        await pilot.pause()

        fi = picker.query_one("#picker-filter-input", Input)
        # Narrow to deepseek models; highlighted (index 0) is deepseek-r1
        fi.value = "deepseek"
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()

        result = await asyncio.wait_for(task, timeout=2.0)
        assert result == "deepseek-r1"

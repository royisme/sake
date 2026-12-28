"""``/effort``: levels, saving, slider and shortcuts, plus visible menu rows."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

from sake import config
from sake.app.build import build_app_runtime
from sake.app.commands.catalog import query_command_completions
from sake.app.commands.effort_cmd import step_effort
from sake.app.commands.picker import SESSION_ONLY, PickerOption, PickerRequest
from sake.app.commands.router import SlashCommandRouter
from sake.app.inline.picker import inline_pick_async
from sake.app.level_track import layout_track
from sake.app.tui import SakeApp
from sake.app.tui.key_hints import KeyHintBar
from sake.app.tui.level_slider import LevelSlider
from sake.app.tui.menu_list import POINTER
from sake.app.tui.slash_complete import SlashAutocomplete
from sake.app.tui.widgets import Composer
from sake.provider.model_registry import effort_levels, fit_effort
from sake.provider.types import ReasoningLevel
from sake.session import FileTapeStore

ALL_LEVELS = "claude-opus-4-8"
NO_XHIGH = "claude-opus-4-6"


@pytest.fixture
def runtime(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "sake"))
    monkeypatch.delenv("NO_COLOR", raising=False)
    built = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    built.model = ALL_LEVELS
    return built


def _router(runtime: Any, answer: str | None = None) -> tuple[SlashCommandRouter, list]:
    requests: list[PickerRequest] = []

    async def pick(request: PickerRequest) -> str | None:
        requests.append(request)
        return answer

    return SlashCommandRouter(runtime, frontend="tui", picker=pick), requests


def test_levels_follow_the_model() -> None:
    assert [lv.value for lv in effort_levels(NO_XHIGH)] == [
        "low",
        "medium",
        "high",
        "max",
    ]
    assert fit_effort(NO_XHIGH, ReasoningLevel.XHIGH) is ReasoningLevel.HIGH
    assert fit_effort(NO_XHIGH, ReasoningLevel.NONE) is ReasoningLevel.NONE
    assert ReasoningLevel.NONE not in effort_levels("some-unknown-model")


@pytest.mark.asyncio
async def test_named_level_is_saved_per_model(runtime: Any) -> None:
    router, _ = _router(runtime)
    message = (await router.run("/effort high")).message
    assert message.startswith(f"Effort set to high and saved for {ALL_LEVELS}.")
    assert config.load_prefs().model_effort == {ALL_LEVELS: "high"}
    assert runtime.effective_reasoning() is ReasoningLevel.HIGH

    runtime.model = NO_XHIGH
    assert runtime.effective_reasoning() is not ReasoningLevel.HIGH
    message = (await router.run("/effort xhigh")).message
    assert message.startswith(f"{NO_XHIGH} has no xhigh level. Effort set to high")

    await router.run("/effort auto")
    assert config.load_prefs().model_effort == {ALL_LEVELS: "high"}


@pytest.mark.asyncio
async def test_max_lasts_one_session(runtime: Any) -> None:
    router, _ = _router(runtime)
    assert "for this session" in (await router.run("/effort max")).message
    assert config.load_prefs().model_effort == {}
    assert (await router.run("/effort status")).message == "Effort: max (this session)"


@pytest.mark.asyncio
async def test_invalid_level_changes_nothing(runtime: Any) -> None:
    router, _ = _router(runtime)
    before = runtime.effective_reasoning()
    assert "Unknown effort level" in (await router.run("/effort turbo")).message
    assert runtime.effective_reasoning() is before


@pytest.mark.asyncio
async def test_slider_request_and_answers(runtime: Any) -> None:
    router, requests = _router(runtime, f"{SESSION_ONLY}xhigh")
    await router.run("/effort")
    assert requests[0].slider
    assert requests[0].initial == "low"
    assert [o.value for o in requests[0].options] == [
        "low",
        "medium",
        "high",
        "xhigh",
        "max",
    ]
    assert runtime.effective_reasoning() is ReasoningLevel.XHIGH
    assert config.load_prefs().model_effort == {}

    router, _ = _router(runtime, "medium")
    await router.run("/effort")
    assert runtime.effective_reasoning() is ReasoningLevel.MEDIUM
    assert config.load_prefs().model_effort == {ALL_LEVELS: "medium"}

    router, _ = _router(runtime, None)
    assert (await router.run("/effort")).message == ""


@pytest.mark.asyncio
async def test_old_name_runs_but_is_not_offered(runtime: Any) -> None:
    router, _ = _router(runtime)
    assert "Effort set to high" in (await router.run("/reasoning high")).message
    assert "/effort" in (await router.run("/help reasoning")).message
    names = [i.name for i in query_command_completions("re", frontend="tui")]
    assert "reasoning" not in names


def test_step_stops_at_both_ends(runtime: Any) -> None:
    assert step_effort(runtime, -1) == "Effort: low (lowest)"
    assert step_effort(runtime, 1) == "Effort: medium (this session)"
    runtime.set_reasoning(ReasoningLevel.MAX)
    assert step_effort(runtime, 1) == "Effort: max (highest)"


def test_marker_sits_over_the_chosen_label() -> None:
    labels = ["low", "medium", "high", "xhigh", "max"]
    for width in (30, 60, 200):
        for index, label in enumerate(labels):
            track = layout_track(labels, index, width)
            row = "".join(track.labels)
            start = row.index(label, sum(len(c) for c in track.labels[:index]))
            assert start <= len(track.rail[0]) < start + len(label)
            assert len(track.ends) == len("".join(track.rail)) == len(row)


@pytest.mark.asyncio
async def test_inline_slider_moves_and_marks_session_only() -> None:
    request = PickerRequest(
        prompt="Effort",
        options=[PickerOption(v, v, v) for v in ("low", "medium", "high")],
        slider=True,
        initial="medium",
    )
    for keys, expected in (
        ("\x1b[C\x1b[C\r", "high"),
        ("\x1b[Ds", f"{SESSION_ONLY}low"),
    ):
        with create_pipe_input() as pipe:
            pipe.send_text(keys)
            chosen = await inline_pick_async(request, input=pipe, output=DummyOutput())
        assert chosen == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("theme", ["sake-ink", "sake-paper"])
async def test_selected_menu_row_has_pointer_and_bar(runtime: Any, theme: str) -> None:
    app = SakeApp(runtime=runtime)
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        app.theme = theme
        app.query_one(Composer).focus()
        await pilot.press("slash", "r", "e", "down")
        await pilot.pause()
        menu = app.query_one(SlashAutocomplete)
        assert menu.highlighted == 1
        chosen, other = menu.render_line(1), menu.render_line(0)
        assert chosen.text.startswith(POINTER)
        assert not other.text.startswith(POINTER)
        chosen_bg = {seg.style.bgcolor for seg in chosen if seg.style}
        assert len(chosen_bg) == 1
        assert chosen_bg.isdisjoint({seg.style.bgcolor for seg in other if seg.style})
        assert not any(seg.style and seg.style.dim for seg in chosen)
        hints = app.query_one(KeyHintBar)
        assert "Select" in str(hints.render())
        await pilot.press("escape")
        await pilot.pause()
        assert "Select" not in str(hints.render())


@pytest.mark.asyncio
async def test_tui_slider_and_shortcuts(runtime: Any) -> None:
    app = SakeApp(runtime=runtime)
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        app.query_one(Composer).focus()
        await pilot.press("shift+up")
        assert runtime.effective_reasoning() is ReasoningLevel.MEDIUM
        await pilot.press("ctrl+x", "equals_sign")
        assert runtime.effective_reasoning() is ReasoningLevel.HIGH
        await pilot.press("ctrl+x", "minus", "shift+down")
        assert runtime.effective_reasoning() is ReasoningLevel.LOW
        assert app.query_one(Composer).text == ""

        await pilot.press(*"/effort".replace("/", ""), "home", "slash", "enter")
        for _ in range(50):
            await pilot.pause(0.02)
            if isinstance(app.focused, LevelSlider):
                break
        assert isinstance(app.focused, LevelSlider)
        await pilot.press("right", "right", "enter")
        for _ in range(50):
            await pilot.pause(0.02)
            if config.load_prefs().model_effort:
                break
        assert config.load_prefs().model_effort == {ALL_LEVELS: "high"}
        assert isinstance(app.focused, Composer)

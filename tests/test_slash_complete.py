"""Tests for the slash-command autocomplete.

Layer 1 (pure, no Textual mount): the filtering helper — prefix match, empty
result, the "drop on space" rule, and insertion-order preservation.

Layer 2 (Textual app, pilot): the dock-level show/hide + key dispatch — typing
``/`` reveals the dropdown, ``/sw`` filters it, enter selects and submits,
escape hides it, and plain text keeps it hidden.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from sake.app.commands.dispatch import COMMANDS
from sake.app.tui import SakeApp
from sake.app.tui.slash_complete import _filtered_commands
from sake.session import FileTapeStore

# --- Layer 1: pure filtering ----------------------------------------------


def test_filtered_all_commands_on_bare_slash() -> None:
    """A bare ``/`` matches every visible built-in command for the TUI."""
    names = [n for n, _ in _filtered_commands("/")]
    expected = [
        name
        for name, entry in COMMANDS.items()
        if not entry.hidden and not entry.inline_only
    ]
    assert names == expected


def test_filtered_prefix_match_is_case_insensitive() -> None:
    names = [n for n, _ in _filtered_commands("/SW")]
    assert names == ["switch", "swarm"]


def test_filtered_prefix_drops_on_space() -> None:
    """Once a space is typed the command name is settled — no autocomplete."""
    assert _filtered_commands("/switch prof") == []
    assert _filtered_commands("/ ") == []


def test_filtered_no_match_returns_empty() -> None:
    assert _filtered_commands("/nope") == []


def test_filtered_strips_leading_slash() -> None:
    # The helper is robust to being called with or without the leading slash.
    assert [n for n, _ in _filtered_commands("sw")] == ["switch", "swarm"]


def test_filtered_carries_description() -> None:
    pairs = dict(_filtered_commands("/quit"))
    assert pairs["quit"]  # description is non-empty for every command
    # every command in the table has a description now
    assert all(entry.description for entry in COMMANDS.values())


def test_profile_in_bare_slash_list() -> None:
    """/profile appears in the full command list shown by a bare ``/``."""
    names = [n for n, _ in _filtered_commands("/")]
    assert "profile" in names


def test_filtered_prefix_prof_matches_profile() -> None:
    """``/prof`` prefix matches ``profile``."""
    names = [n for n, _ in _filtered_commands("/prof")]
    assert "profile" in names


# --- Layer 2: app show/hide + key dispatch --------------------------------


def _build_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SakeApp:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    from sake.app.build import build_app_runtime

    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    return SakeApp(runtime=runtime)


@pytest.mark.asyncio
async def test_typing_slash_shows_dropdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test() as pilot:
        composer = pilot.app.query_one("#prompt-input")
        composer.text = "/"
        composer.post_message(composer.TextChanged("/"))
        await pilot.pause()
        ac = pilot.app.query_one("#slash-complete")
        assert ac.display is True
        # every visible TUI command is offered (hidden aliases / inline-only excluded)
        assert ac.option_count == len(_filtered_commands("/"))


@pytest.mark.asyncio
async def test_typing_prefix_filters_dropdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test() as pilot:
        composer = pilot.app.query_one("#prompt-input")
        composer.text = "/sw"
        composer.post_message(composer.TextChanged("/sw"))
        await pilot.pause()
        ac = pilot.app.query_one("#slash-complete")
        assert ac.display is True
        assert ac.option_count == 2  # "switch" + "swarm"


@pytest.mark.asyncio
async def test_plain_text_hides_dropdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test() as pilot:
        composer = pilot.app.query_one("#prompt-input")
        # show first
        composer.text = "/"
        composer.post_message(composer.TextChanged("/"))
        await pilot.pause()
        # then type non-slash
        composer.text = "hello"
        composer.post_message(composer.TextChanged("hello"))
        await pilot.pause()
        ac = pilot.app.query_one("#slash-complete")
        assert ac.display is False


@pytest.mark.asyncio
async def test_space_after_command_hides_dropdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test() as pilot:
        composer = pilot.app.query_one("#prompt-input")
        composer.text = "/switch prof"
        composer.post_message(composer.TextChanged("/switch prof"))
        await pilot.pause()
        assert pilot.app.query_one("#slash-complete").display is False


@pytest.mark.asyncio
async def test_escape_hides_dropdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test() as pilot:
        composer = pilot.app.query_one("#prompt-input")
        composer.text = "/"
        composer.post_message(composer.TextChanged("/"))
        await pilot.pause()
        assert pilot.app.query_one("#slash-complete").display is True

        await pilot.press("escape")
        await pilot.pause()
        assert pilot.app.query_one("#slash-complete").display is False


@pytest.mark.asyncio
async def test_enter_selects_and_submits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test() as pilot:
        composer = pilot.app.query_one("#prompt-input")
        composer.text = "/qu"  # matches "quit" only
        composer.post_message(composer.TextChanged("/qu"))
        await pilot.pause()
        ac = pilot.app.query_one("#slash-complete")
        assert ac.option_count == 1

        await pilot.press("enter")
        await pilot.pause()
        # dropdown hidden after selection
        assert pilot.app.query_one("#slash-complete").display is False
        # The Selected handler filled "/quit" and submitted it, and the dock
        # submit handler resets text to "". An empty composer means the submit
        # path ran — the selection was applied.
        assert composer.text == ""


@pytest.mark.asyncio
async def test_tab_completes_without_executing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tab fills ``/<cmd> `` into the composer, hides dropdown, does NOT submit."""
    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test() as pilot:
        composer = pilot.app.query_one("#prompt-input")
        composer.text = "/qu"  # matches "quit" only
        composer.post_message(composer.TextChanged("/qu"))
        await pilot.pause()
        ac = pilot.app.query_one("#slash-complete")
        assert ac.display is True

        # Track whether a turn was started (it must NOT be for Tab).
        started: list[str] = []
        original_start = pilot.app.controller._start_turn

        def _capture(text: str, **_kw) -> None:
            started.append(text)
            return original_start(text, **_kw)

        pilot.app.controller._start_turn = _capture  # type: ignore[method-assign]

        await pilot.press("tab")
        await pilot.pause()

        # Dropdown hidden.
        assert pilot.app.query_one("#slash-complete").display is False
        # Composer filled with trailing space — ready to accept arguments.
        assert composer.text == "/quit "
        # No turn was started.
        assert started == []


@pytest.mark.asyncio
async def test_up_down_moves_highlight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """↑/↓ moves the highlighted option without closing the dropdown."""
    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test() as pilot:
        composer = pilot.app.query_one("#prompt-input")
        composer.text = "/"
        composer.post_message(composer.TextChanged("/"))
        await pilot.pause()
        ac = pilot.app.query_one("#slash-complete")
        assert ac.display is True
        initial = ac.highlighted

        await pilot.press("down")
        await pilot.pause()
        assert ac.highlighted != initial
        assert ac.display is True  # still open

        before_up = ac.highlighted
        await pilot.press("up")
        await pilot.pause()
        assert ac.highlighted != before_up


@pytest.mark.asyncio
async def test_enter_with_dropdown_executes_highlighted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Enter with the dropdown open executes the highlighted command (same as click)."""
    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test() as pilot:
        composer = pilot.app.query_one("#prompt-input")
        composer.text = "/sw"  # matches "switch" and "swarm"
        composer.post_message(composer.TextChanged("/sw"))
        await pilot.pause()
        ac = pilot.app.query_one("#slash-complete")
        assert ac.option_count == 2

        await pilot.press("enter")
        await pilot.pause()
        # Dropdown closed and composer cleared (turn was started).
        assert pilot.app.query_one("#slash-complete").display is False
        assert composer.text == ""

"""Tests for the token theme, session bar, and key hint bar."""

from __future__ import annotations

from collections.abc import Generator
from types import SimpleNamespace
from typing import Any

import pytest
from rich.cells import cell_len

from sake.app.tui.key_hints import KeyHint, KeyHintBar, hints_for_state
from sake.app.tui.session_bar import SessionBar, SessionBarData, build_session_bar_data
from sake.app.tui.theme import (
    SAKE_DARK_THEME,
    SAKE_LIGHT_THEME,
    build_textual_themes,
    get_theme,
    is_no_color,
    load_tokens,
    theme_for_app,
)


@pytest.fixture(autouse=True)
def _clear_no_color(monkeypatch: pytest.MonkeyPatch) -> Generator[None, None, None]:
    monkeypatch.delenv("NO_COLOR", raising=False)
    yield


def test_load_tokens_reads_bundled_file() -> None:
    tokens = load_tokens()
    assert tokens["typography"]["tui_prose_max_cols"] == 100
    assert set(tokens["themes"]) == {"dark", "light"}


def test_theme_resolves_roles_and_tokens_per_mode() -> None:
    tokens = load_tokens()
    dark = get_theme("dark")
    light = get_theme("light")
    assert dark.raw("agent_identity") == tokens["themes"]["dark"]["teal"]
    assert light.raw("agent_identity") == tokens["themes"]["light"]["teal"]
    assert dark.raw("fg") == tokens["themes"]["dark"]["fg"]
    assert dark.prose_max_cols == 100
    assert dark.context_warn_threshold == 0.8


def test_theme_unknown_token_raises_key_error() -> None:
    with pytest.raises(KeyError):
        get_theme().raw("no_such_token_xyz")


def test_theme_state_visuals() -> None:
    theme = get_theme()
    thinking = theme.state("thinking")
    assert thinking.glyph
    assert thinking.label == "Thinking"
    assert thinking.animated is True
    assert theme.state_color("thinking") == theme.raw(thinking.color_token)
    warn = theme.state("context_warn")
    assert warn.threshold == 0.8
    assert theme.context_warn_threshold == warn.threshold


def test_theme_no_color_suppresses_colors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NO_COLOR", "1")
    assert is_no_color() is True
    theme = get_theme(no_color=True)
    assert theme.get("fg") == ""
    assert theme.state_color("done") == ""
    assert theme.style("fg", bold=True) == "bold"
    assert theme.style("fg", bg="bg", italic=True) == "italic"
    assert theme.style() == ""
    assert theme.state("done").glyph


def test_theme_no_color_defaults_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NO_COLOR", "1")
    assert get_theme().no_color is True
    monkeypatch.delenv("NO_COLOR")
    assert get_theme().no_color is False


def test_theme_style_includes_color_and_modifiers() -> None:
    theme = get_theme()
    style = theme.style("fg", bg="bg", bold=True)
    assert theme.raw("fg") in style
    assert f"on {theme.raw('bg')}" in style
    assert "bold" in style


def test_theme_for_app_detects_light() -> None:
    dark_app = SimpleNamespace(
        current_theme=SimpleNamespace(dark=True), theme="sake-dark"
    )
    light_app = SimpleNamespace(current_theme=SimpleNamespace(dark=False), theme="x")
    named = SimpleNamespace(current_theme=None, theme="tokyo-day")
    assert theme_for_app(dark_app).mode == "dark"
    assert theme_for_app(light_app).mode == "light"
    assert theme_for_app(named).mode == "light"


def test_build_textual_themes_from_tokens() -> None:
    tokens = load_tokens()
    dark, light = build_textual_themes()
    assert (dark.name, light.name) == (SAKE_DARK_THEME, SAKE_LIGHT_THEME)
    assert dark.dark is True
    assert light.dark is False
    assert dark.primary == tokens["themes"]["dark"]["blue"]
    assert light.panel == tokens["themes"]["light"]["bg_deep"]
    assert dark.variables["text-muted"] == tokens["themes"]["dark"]["muted"]
    assert light.variables["border"] == tokens["themes"]["light"]["border"]
    assert (
        dark.variables["block-cursor-foreground"]
        == tokens["themes"]["dark"]["on_accent"]
    )


def _sample_data(**overrides: Any) -> SessionBarData:
    values: dict[str, Any] = {
        "project": "mybot",
        "session_label": "Session #12",
        "turn_number": 3,
        "model": "claude-sonnet-4-8",
        "provider": "Anthropic",
    }
    values.update(overrides)
    return SessionBarData(**values)


def test_session_bar_wide_shows_left_and_right() -> None:
    text = SessionBar.build_text(_sample_data(), 120)
    plain = text.plain
    assert "✦ sake" in plain
    assert "mybot" in plain
    assert "Session #12" in plain
    assert "Turn 3" in plain
    assert "/model" in plain
    assert "claude-sonnet-4-8" in plain
    assert "via Anthropic" in plain
    assert text.cell_len <= 120


def test_session_bar_width_zero_shows_both_sides() -> None:
    plain = SessionBar.build_text(_sample_data(), 0).plain
    assert "/model" in plain
    assert "Turn 3" in plain


def test_session_bar_narrow_hides_model_section() -> None:
    text = SessionBar.build_text(_sample_data(), 60)
    assert "/model" not in text.plain
    assert "mybot" in text.plain
    assert text.cell_len <= 60


def test_session_bar_narrow_drops_suffix_then_truncates() -> None:
    data = _sample_data(
        project="一个很长的项目名称用于截断测试", session_label="Session #99"
    )
    text = SessionBar.build_text(data, 20)
    assert text.cell_len <= 20
    assert "…" in text.plain
    assert "Session" not in text.plain


def test_session_bar_wide_overflow_hides_right() -> None:
    data = _sample_data(model="m" * 120)
    text = SessionBar.build_text(data, 100)
    assert "/model" not in text.plain
    assert text.cell_len <= 100


def test_session_bar_no_color_keeps_text() -> None:
    text = SessionBar.build_text(_sample_data(), 120, get_theme(no_color=True))
    assert "mybot" in text.plain
    assert all("#" not in str(span.style) for span in text.spans)


def test_session_bar_widget_update_data_and_update() -> None:
    bar = SessionBar(_sample_data())
    bar.update_data(_sample_data(project="other"))
    assert bar._data.project == "other"
    bar.update(_sample_data(project="third"))
    assert bar._data.project == "third"


def test_build_session_bar_data_from_runtime() -> None:
    runtime = SimpleNamespace(
        record=SimpleNamespace(meta=SimpleNamespace(cwd="/tmp/workspaces/mybot")),
        model="some-unknown-model-xyz",
        provider=SimpleNamespace(METADATA=SimpleNamespace(name="anthropic")),
        session_id="abcdef1234567890",
    )
    data = build_session_bar_data(runtime, turn_number=2)
    assert data.project == "mybot"
    assert data.turn_number == 2
    assert data.session_label == "abcdef12"
    assert data.model == "some-unknown-model-xyz"
    assert data.provider


def test_build_session_bar_data_session_index_label() -> None:
    runtime = SimpleNamespace(
        record=SimpleNamespace(meta=SimpleNamespace(cwd="/tmp/proj")),
        model=None,
        provider=None,
    )
    data = build_session_bar_data(runtime, session_index=7)
    assert data.project == "proj"
    assert data.session_label == "Session #7"
    assert data.model is None


def test_hints_idle_default_and_narrow() -> None:
    left, right = hints_for_state("idle")
    assert left == [
        KeyHint("Enter", "Send"),
        KeyHint("Ctrl+J", "Newline"),
        KeyHint("↑", "History"),
        KeyHint("Ctrl+V", "Paste image"),
    ]
    assert right == KeyHint("F1", "Shortcuts")
    narrow_left, narrow_right = hints_for_state("idle", narrow=True)
    assert narrow_left == left[:2]
    assert narrow_right == KeyHint("F1", "Help")


def test_hints_context_warn_overrides_idle_and_done() -> None:
    for state in ("idle", "done"):
        left, right = hints_for_state(state, context_warn=True)
        assert left == [KeyHint("/compact", "Compact"), KeyHint("/new", "New session")]
        assert right == KeyHint("F1", "Shortcuts")


def test_hints_thinking_and_running() -> None:
    assert hints_for_state("thinking") == (
        [KeyHint("Esc Esc", "Stop"), KeyHint("Ctrl+O", "Reasoning")],
        None,
    )
    assert hints_for_state("thinking", narrow=True) == (
        [KeyHint("Esc Esc", "Stop")],
        KeyHint("?", "Help"),
    )
    assert hints_for_state("running") == (
        [
            KeyHint("Esc Esc", "Interrupt"),
            KeyHint("Ctrl+B", "Background"),
            KeyHint("Ctrl+O", "Full output"),
        ],
        None,
    )
    assert hints_for_state("running", narrow=True) == (
        [KeyHint("Esc Esc", "Interrupt")],
        KeyHint("?", "Help"),
    )


def test_hints_awaiting_failed_interrupted() -> None:
    assert hints_for_state("awaiting") == (
        [
            KeyHint("y", "Allow once"),
            KeyHint("a", "Allow session"),
            KeyHint("e", "Edit"),
            KeyHint("n", "Deny"),
        ],
        None,
    )
    assert hints_for_state("awaiting", narrow=True) == hints_for_state("awaiting")
    failed, failed_right = hints_for_state("failed")
    assert failed_right is None
    assert failed == [
        KeyHint("Alt+R", "Retry"),
        KeyHint("Alt+F", "Fix with sake"),
        KeyHint("Ctrl+O", "Full stderr"),
    ]
    narrow_failed, _ = hints_for_state("failed", narrow=True)
    assert narrow_failed == failed[:2]
    assert hints_for_state("interrupted") == (
        [KeyHint("Enter", "Continue"), KeyHint("/undo", "Undo turn")],
        None,
    )
    assert hints_for_state("unknown-state") == ([], None)


def test_key_hint_bar_text_wide_right_aligns_help() -> None:
    text = KeyHintBar.build_text("idle", 120)
    assert "Enter Send" in text.plain
    assert "F1 Shortcuts" in text.plain
    assert text.plain.endswith("Shortcuts")
    assert text.cell_len == 120


def test_key_hint_bar_narrow_drops_trailing_hints() -> None:
    text = KeyHintBar.build_text("idle", 40)
    assert "Paste image" not in text.plain
    assert cell_len(text.plain) <= 40


def test_key_hint_bar_overflow_drops_items() -> None:
    text = KeyHintBar.build_text("running", 20)
    assert text.cell_len <= 20
    assert "Interrupt" in text.plain


def test_key_hint_bar_context_warn_text() -> None:
    text = KeyHintBar.build_text("done", 120, context_warn=True)
    assert "/compact Compact" in text.plain
    assert "/new New session" in text.plain


def test_key_hint_bar_widget_set_state() -> None:
    bar = KeyHintBar("idle")
    bar.set_state("awaiting")
    assert bar._state == "awaiting"
    bar.set_state("failed")
    assert bar._state == "failed"

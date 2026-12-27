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
    DEFAULT_THEME,
    SAKE_DARK_THEME,
    SAKE_INK_THEME,
    SAKE_LIGHT_THEME,
    SAKE_PAPER_THEME,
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
    assert set(tokens["themes"]) == {"ink", "paper", "dark", "light"}
    for palette in tokens["themes"].values():
        assert len(palette) == 24


def test_load_tokens_ink_and_paper_palettes_match_spec() -> None:
    tokens = load_tokens()
    assert tokens["themes"]["ink"] == {
        "bg_deep": "#151716",
        "bg": "#1D201F",
        "surface": "#262A28",
        "raised": "#303431",
        "border": "#383E3B",
        "border_strong": "#515B55",
        "scroll_thumb": "#717C74",
        "on_accent": "#17211F",
        "fg": "#D8D4C8",
        "fg2": "#B9BAAE",
        "muted": "#9EA397",
        "blue": "#92B6DF",
        "cyan": "#89C5D3",
        "green": "#A6C68E",
        "magenta": "#C5ABD9",
        "orange": "#E4AB78",
        "red": "#F09083",
        "yellow": "#DCB877",
        "teal": "#80CBBB",
        "tint_blue": "#253039",
        "tint_yellow": "#353026",
        "tint_red": "#392826",
        "tint_green": "#273329",
        "tint_orange": "#382E25",
    }
    assert tokens["themes"]["paper"] == {
        "bg_deep": "#E6DFD0",
        "bg": "#F3EDDF",
        "surface": "#ECE5D6",
        "raised": "#E3DCCB",
        "border": "#D8CFBC",
        "border_strong": "#AFA58F",
        "scroll_thumb": "#8A806F",
        "on_accent": "#F3EDDF",
        "fg": "#39372F",
        "fg2": "#555449",
        "muted": "#615E54",
        "blue": "#345785",
        "cyan": "#245D70",
        "green": "#42622F",
        "magenta": "#744E78",
        "orange": "#954C18",
        "red": "#9B3831",
        "yellow": "#795212",
        "teal": "#17635A",
        "tint_blue": "#DFE5E5",
        "tint_yellow": "#EDE1C5",
        "tint_red": "#EEDAD2",
        "tint_green": "#E1E7D2",
        "tint_orange": "#EEDFC8",
    }
    assert tokens["roles"]
    assert tokens["states"]


def test_theme_resolves_roles_and_tokens_per_mode() -> None:
    tokens = load_tokens()
    ink = get_theme("ink")
    paper = get_theme("paper")
    dark = get_theme("dark")
    light = get_theme("light")
    assert get_theme().mode == "ink"
    assert ink.raw("agent_identity") == tokens["themes"]["ink"]["teal"]
    assert paper.raw("agent_identity") == tokens["themes"]["paper"]["teal"]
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
    assert theme_for_app(light_app).mode == "paper"
    assert theme_for_app(named).mode == "paper"


def test_theme_for_app_exact_and_third_party_fallback() -> None:
    cases = {
        "sake-ink": (True, "ink"),
        "sake-paper": (False, "paper"),
        "sake-dark": (True, "dark"),
        "sake-light": (False, "light"),
    }
    for name, (is_dark, mode) in cases.items():
        app = SimpleNamespace(current_theme=SimpleNamespace(dark=is_dark), theme=name)
        assert theme_for_app(app).mode == mode
    third_party_dark = SimpleNamespace(
        current_theme=SimpleNamespace(dark=True), theme="nord"
    )
    third_party_paper = SimpleNamespace(
        current_theme=SimpleNamespace(dark=True), theme="washi-paper"
    )
    assert theme_for_app(third_party_dark).mode == "ink"
    assert theme_for_app(third_party_paper).mode == "paper"


def test_build_textual_themes_from_tokens() -> None:
    tokens = load_tokens()
    built = build_textual_themes()
    assert [theme.name for theme in built] == [
        SAKE_INK_THEME,
        SAKE_PAPER_THEME,
        SAKE_DARK_THEME,
        SAKE_LIGHT_THEME,
    ]
    by_name = {theme.name: theme for theme in built}
    dark = by_name[SAKE_DARK_THEME]
    light = by_name[SAKE_LIGHT_THEME]
    assert by_name[SAKE_INK_THEME].dark is True
    assert by_name[SAKE_PAPER_THEME].dark is False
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
    assert DEFAULT_THEME == "sake-ink"
    assert SAKE_INK_THEME == "sake-ink"
    assert SAKE_PAPER_THEME == "sake-paper"
    for theme in built:
        assert "underline" in theme.variables["link-style"]
        for level in range(1, 7):
            assert "underline" not in theme.variables[f"markdown-h{level}-text-style"]
        colors = tokens["themes"][
            {
                SAKE_INK_THEME: "ink",
                SAKE_PAPER_THEME: "paper",
                SAKE_DARK_THEME: "dark",
                SAKE_LIGHT_THEME: "light",
            }[theme.name]
        ]
        assert theme.variables["border-strong"] == colors["border_strong"]
        assert theme.variables["text-secondary"] == colors["fg2"]
        assert theme.variables["link-color"] == colors["blue"]
        assert theme.variables["markdown-h1-color"] == colors["fg"]
        assert theme.variables["markdown-h1-background"] == "transparent"
        assert theme.variables["markdown-h6-color"] == colors["muted"]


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
    text = SessionBar.build_text(_sample_data(title="My Title"), 120)
    plain = text.plain
    assert "✦ sake" in plain
    assert "mybot / My Title" in plain
    assert "Session #12" not in plain
    assert "Turn 3" not in plain
    assert "/model" not in plain
    assert "claude-sonnet-4-8" in plain
    assert "via Anthropic" not in plain
    assert text.cell_len <= 120


def test_session_bar_width_zero_shows_both_sides() -> None:
    plain = SessionBar.build_text(_sample_data(), 0).plain
    assert "/model" not in plain
    assert "Turn 3" not in plain
    assert "claude-sonnet-4-8" in plain


def test_session_bar_narrow_shows_compact_model() -> None:
    text = SessionBar.build_text(_sample_data(), 60)
    assert "/model" not in text.plain
    assert "via Anthropic" not in text.plain
    assert "mybot" in text.plain
    assert "claude-sonnet-4-8" in text.plain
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
    assert left == [KeyHint("Shift+Tab", "Mode")]
    assert right == KeyHint("?", "Shortcuts")
    narrow_left, narrow_right = hints_for_state("idle", narrow=True)
    assert narrow_left == left
    assert narrow_right == KeyHint("?", "Help")


def test_hints_context_warn_overrides_idle_and_done() -> None:
    for state in ("idle", "done"):
        left, right = hints_for_state(state, context_warn=True)
        assert left == [KeyHint("/compact", "Compact"), KeyHint("/new", "New session")]
        assert right == KeyHint("?", "Shortcuts")


def test_hints_thinking_and_running() -> None:
    assert hints_for_state("thinking") == (
        [
            KeyHint("Esc Esc", "Stop"),
            KeyHint("Enter", "Steer"),
            KeyHint("Ctrl+Q", "Queue"),
            KeyHint("Ctrl+O", "Details"),
        ],
        None,
    )
    assert hints_for_state("thinking", narrow=True) == (
        [KeyHint("Esc Esc", "Stop")],
        KeyHint("?", "Help"),
    )
    assert hints_for_state("running") == (
        [
            KeyHint("Esc Esc", "Stop"),
            KeyHint("Enter", "Steer"),
            KeyHint("Ctrl+Q", "Queue"),
            KeyHint("Ctrl+B", "Background"),
            KeyHint("Ctrl+O", "Details"),
        ],
        None,
    )
    assert hints_for_state("running", narrow=True) == (
        [KeyHint("Esc Esc", "Stop")],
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


def test_key_hint_bar_text_wide_ends_with_help() -> None:
    text = KeyHintBar.build_text("idle", 120, context_warn=True)
    assert "/compact Compact" in text.plain
    assert "? Shortcuts" in text.plain
    assert text.plain.endswith("Shortcuts")
    assert text.cell_len < 120


def test_key_hint_bar_narrow_drops_trailing_hints() -> None:
    text = KeyHintBar.build_text("idle", 40)
    assert "Paste image" not in text.plain
    assert cell_len(text.plain) <= 40


def test_key_hint_bar_overflow_drops_items() -> None:
    text = KeyHintBar.build_text("running", 20)
    assert text.cell_len <= 20
    assert "Esc Esc Stop" in text.plain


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

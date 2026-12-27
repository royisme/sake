"""Tests for the Claude-Code-style status bar (pure render, telemetry, and builder)."""

from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from rich.cells import cell_len

from sake import config
from sake.agent.runtime.tape import InMemoryTape, TapeEntryKind
from sake.app.build import build_app_runtime
from sake.app.tui import statusbar_data
from sake.app.tui.statusbar import (
    CONTEXT_WINDOW,
    StatusBar,
    StatusBarData,
    _git_branch_cached,
    _git_cache,
    _git_info_cached,
    _parse_git_status,
    build_status_data,
    format_context_bar,
    format_cost,
    format_cwd,
    format_tokens,
    resolve_context_window,
    sum_usage,
    summarize_usage,
)
from sake.app.tui.statusbar_format import format_model_parts, format_pct, shorten_cwd
from sake.app.tui.theme import get_theme
from sake.provider.types import (
    Choice,
    CompletionResponse,
    CompletionUsage,
    PromptTokensDetails,
)
from sake.provider.types.enums import Provider, ReasoningLevel
from sake.session import FileTapeStore

WIDTH = 80


def _lines(data: StatusBarData, width: int = WIDTH) -> list[str]:
    return StatusBar._build_text(data, width).plain.split("\n")


def _fake_runtime(
    cwd: str,
    used: int,
    *,
    profile: str | None = "zai",
    model: str | None = "glm-5.1",
    tape: Any = None,
    provider: Any = None,
    reasoning: ReasoningLevel | None = None,
    compose_active: bool = False,
    compact_fraction: float | None = None,
    idle_compact_at_tokens: int = 0,
) -> Any:
    compact_policy = SimpleNamespace(compact_at_context_fraction=compact_fraction)
    session_cfg = SimpleNamespace(
        compact_policy=compact_policy,
        idle_compact_at_tokens=idle_compact_at_tokens,
    )
    rt = SimpleNamespace(
        record=SimpleNamespace(
            meta=SimpleNamespace(cwd=cwd),
            tape=tape if tape is not None else InMemoryTape(),
        ),
        session=SimpleNamespace(config=session_cfg),
        run_state=SimpleNamespace(compose_active=compose_active),
        profile=profile,
        model=model,
        provider=provider,
        estimate_context_tokens=lambda: used,
    )
    if reasoning is not None:
        rt.effective_reasoning = lambda: reasoning
    return rt


@pytest.mark.parametrize("width", [0, 5, 10, 20, 40, 60, 72, 80, 100, 120, 140])
def test_always_one_physical_row_and_fits_width(width: int) -> None:
    data = StatusBarData(
        pwd="~/software/myproject/python/mybot",
        branch="feat/ux-statusbar-claudecode",
        git_dirty=True,
        profile="local",
        model="local/qwen4-sc117-iq2xs",
        reasoning="high",
        ctx_used=48_000,
        ctx_pct=24.0,
        ctx_window=200_000,
        token_in=12_400,
        token_out=3_100,
        cache_hit_pct=85,
        cost=0.042,
        auto_compact=True,
        run_state="running",
        mode_badge="PLAN",
    )
    rows = _lines(data, width=width)
    assert len(rows) == 1
    if width > 0:
        assert cell_len(rows[0]) <= width


@pytest.mark.parametrize(
    ("state", "glyph", "label"),
    [
        ("idle", "○", "Ready"),
        ("thinking", "◐", "Thinking"),
        ("running", "●", "Running"),
        ("awaiting", "◆", "Awaiting"),
        ("done", "○", "Ready"),
        ("failed", "✗", "Failed"),
        ("interrupted", "⊘", "Interrupted"),
    ],
)
def test_all_turn_states_show_glyph_label_elapsed_and_errors(
    state: str, glyph: str, label: str
) -> None:
    data = StatusBarData(
        pwd="~/proj",
        turn_state=state,
        state_elapsed_s=2.1,
        error_count=3,
        ctx_used=48_000,
        ctx_pct=24.0,
        ctx_window=200_000,
        token_in=1_000,
        token_out=200,
    )
    row = _lines(data, width=120)[0]
    assert glyph in row
    if state == "failed":
        assert "3 errors" in row
    else:
        assert label in row
    if state in ("thinking", "running"):
        assert "2.1s" in row
    assert "ctx 24%" in row
    assert "↑" not in row and "↓" not in row and "cached" not in row
    if state in ("thinking", "running"):
        assert "Esc Esc Stop" in row
    if state in ("idle", "done"):
        assert "F1 Help" in row


def test_pwd_branch_and_git_dirty_indicator(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NO_COLOR", raising=False)
    assert "~/proj" not in _lines(StatusBarData(pwd="~/proj"), width=120)[0]
    row = _lines(StatusBarData(pwd="~/proj", branch="main"), width=120)[0]
    assert "⎇ main" in row
    assert "dirty" not in row

    dirty_data = StatusBarData(pwd="~/proj", branch="main", git_dirty=True)
    text = StatusBar._build_text(dirty_data, 120)
    assert "⎇ main" in text.plain
    assert "● dirty" in text.plain
    yellow = get_theme(no_color=False).get("yellow")
    assert any(
        text.plain[span.start : span.end] == " ● dirty" and str(span.style) == yellow
        for span in text.spans
    )


def test_shortens_path_preserving_branch() -> None:
    data = StatusBarData(
        pwd="~/software/myproject/python/mybot",
        branch="feat/ux-statusbar-claudecode",
        git_dirty=True,
        profile="local",
        model="local/qwen4-sc117-iq2xs",
        ctx_used=48_000,
        ctx_pct=24.0,
        ctx_window=200_000,
        token_in=12_400,
        token_out=3_100,
    )
    row = _lines(data, width=140)[0]
    assert "~/software/myproject/python/mybot" not in row
    assert "⎇ feat/ux-statusbar-claudecode" in row
    assert "● dirty" in row
    assert "ctx 24%" in row and "▰" not in row
    assert "↑" not in row and "$" not in row
    narrower = _lines(data, width=100)[0]
    assert cell_len(narrower) <= 100
    assert "⎇ feat/ux-statusbar-claudecode" in narrower


def test_truncates_extremely_long_path() -> None:
    long_pwd = "~/" + "a" * 200
    rows = _lines(StatusBarData(pwd=long_pwd), width=20)
    assert len(rows) == 1
    assert cell_len(rows[0]) <= 20


def test_ctx_flush_right_and_model_not_rendered() -> None:
    data = StatusBarData(
        pwd="~",
        ctx_pct=0.0,
        ctx_used=0,
        ctx_window=128_000,
        profile="zai",
        provider_label="zai",
        model="glm-5.1",
        reasoning="high",
    )
    row = _lines(data, WIDTH)[0]
    assert "ctx" in row and "0%" in row
    assert "glm-5.1" not in row
    assert "high" not in row


def test_drops_model_when_too_narrow() -> None:
    data = StatusBarData(pwd="~", ctx_pct=50.0, model="verylongmodelname")
    rows = _lines(data, width=10)
    assert len(rows) == 1
    assert "verylongmodelname" not in rows[0]


@pytest.mark.parametrize("width", [5, 10, 20, 40, 60, 72, 80, 100])
def test_progressive_narrow_degradation_keeps_status_glyph(width: int) -> None:
    data = StatusBarData(
        pwd="~/software/myproject/python/mybot",
        branch="feat/x",
        git_dirty=True,
        ctx_used=48_000,
        ctx_pct=24.0,
        ctx_window=200_000,
        token_in=12_400,
        token_out=3_100,
        turn_state="running",
        state_elapsed_s=1.0,
    )
    row = _lines(data, width=width)[0]
    assert cell_len(row) <= width
    assert "●" in row
    if width >= 40:
        assert "⎇ feat/x" in row
    if width < 84:
        assert "Ready" not in row and "Running" not in row
        assert "▰" not in row


@pytest.mark.parametrize(
    ("model", "profile", "provider_lbl", "reasoning", "expected"),
    [
        (
            "local/qwen4-sc117-iq2xs",
            "local",
            None,
            None,
            ("[local]", "qwen4-sc117-iq2xs", None),
        ),
        (
            "local/qwen4-sc117-iq2xs",
            "local",
            "openai",
            None,
            ("[local]", "qwen4-sc117-iq2xs", None),
        ),
        (
            "qwen4-sc117-iq2xs",
            "local",
            None,
            None,
            ("[local]", "qwen4-sc117-iq2xs", None),
        ),
        ("gpt-5", "work", "OpenAI", "high", ("(OpenAI)", "gpt-5", "high")),
        ("xai/grok-2", "default", "xai", None, ("(xai)", "grok-2", None)),
        ("glm-5.1", "zai", "zai", "none", ("(zai)", "glm-5.1", None)),
        ("some-model", None, None, "medium", (None, "some-model", "medium")),
        (None, "local", "openai", "high", (None, None, None)),
    ],
)
def test_format_model_parts_deduplicates_prefixes(
    model: str | None,
    profile: str | None,
    provider_lbl: str | None,
    reasoning: str | None,
    expected: tuple[str | None, str | None, str | None],
) -> None:
    assert (
        format_model_parts(
            model,
            profile=profile,
            provider_label=provider_lbl,
            reasoning=reasoning,
        )
        == expected
    )


def test_ctx_gauge_known_window_wide_and_medium() -> None:
    data = StatusBarData(pwd="~", ctx_used=48_000, ctx_pct=24.0, ctx_window=200_000)
    wide = _lines(data, width=120)[0]
    assert "ctx 24%" in wide
    assert "▰" not in wide and "48k" not in wide
    medium = _lines(data, width=60)[0]
    assert "ctx 24%" in medium
    assert "▰" not in medium


def test_ctx_gauge_handles_missing_used_or_window() -> None:
    no_used = _lines(
        StatusBarData(pwd="~", ctx_pct=0.0, ctx_window=200_000), width=120
    )[0]
    assert "ctx 0%" in no_used
    assert "▰" not in no_used
    pct_only = _lines(StatusBarData(pwd="~", ctx_pct=75.0), width=120)[0]
    assert "ctx 75%" in pct_only
    assert "▰" not in pct_only
    unknown_used = _lines(StatusBarData(pwd="~", ctx_used=14_200, ctx_window=None))[0]
    assert "ctx 14.2k" in unknown_used
    assert "/200k" not in unknown_used and "200k" not in unknown_used
    fresh_unknown = _lines(StatusBarData(pwd="~", ctx_used=0, ctx_window=None))[0]
    assert "ctx 0" in fresh_unknown
    omitted = _lines(StatusBarData(pwd="~", ctx_used=None, ctx_pct=None))[0]
    assert "ctx " not in omitted


def test_ctx_turns_yellow_at_80_plus(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NO_COLOR", raising=False)
    yellow = get_theme(no_color=False).get("yellow")
    for pct, expect_yellow in [(0.0, False), (79.9, False), (80.0, True), (95.0, True)]:
        text = StatusBar._build_text(
            StatusBarData(
                pwd="~", ctx_pct=pct, ctx_used=int(pct * 2000), ctx_window=200_000
            ),
            120,
        )
        styles = {str(s.style) for s in text.spans}
        assert (yellow in styles) is expect_yellow
        bar_styles = [
            str(s.style)
            for s in text.spans
            if text.plain[s.start : s.end].startswith("▰")
            or text.plain[s.start : s.end].startswith("▱")
        ]
        if expect_yellow and bar_styles:
            assert yellow in bar_styles or yellow in styles


def test_tokens_and_width_degradation() -> None:
    bare = _lines(StatusBarData(pwd="~", ctx_pct=0.0))[0]
    assert not any(tok in bare for tok in ("↑", "↓", "$"))
    full_data = StatusBarData(
        pwd="~",
        ctx_used=48_000,
        ctx_pct=24.0,
        ctx_window=200_000,
        token_in=12_400,
        token_out=3_100,
        cache_hit_pct=85,
        cost=0.042,
    )
    wide = _lines(full_data, width=120)[0]
    assert "ctx 24%" in wide
    assert "↑" not in wide and "cached" not in wide and "$" not in wide
    tight = _lines(full_data, width=38)[0]
    assert cell_len(tight) <= 38
    assert "↑" not in tight


@pytest.mark.parametrize("width", [0, 120])
@pytest.mark.parametrize("cache_hit_pct", [None, 0, 86])
def test_tokens_show_only_positive_cache_hits(
    width: int, cache_hit_pct: int | None
) -> None:
    data = StatusBarData(
        pwd="~", token_in=88_900, token_out=308, cache_hit_pct=cache_hit_pct
    )
    row = _lines(data, width=width)[0]
    assert "↑" not in row and "↓" not in row and "cached" not in row


def test_wide_tier_drops_cache_before_tokens() -> None:
    data = StatusBarData(
        pwd="~/" + "a" * 52,
        branch="main",
        git_dirty=True,
        mode_badge="PLAN",
        token_in=88_900,
        token_out=308,
        cache_hit_pct=86,
    )
    wide_row = _lines(data, width=120)[0]
    assert "↑" not in wide_row and "cached" not in wide_row
    assert "⎇ main ● dirty PLAN" in wide_row
    row = _lines(data, width=100)[0]
    assert "↑" not in row
    assert "cached" not in row
    assert "⎇ main ● dirty PLAN" in row
    assert cell_len(row) <= 100


def test_session_tape_cache_hits_reach_status_bar(tmp_path: Path) -> None:
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    runtime.record.tape.append_user("hello")
    runtime.record.tape.append_assistant_response(
        CompletionResponse(
            choices=[Choice()],
            usage=CompletionUsage(
                prompt_tokens=88_900,
                completion_tokens=308,
                prompt_tokens_details=PromptTokensDetails(cached_tokens=76_454),
            ),
        ),
    )

    data = build_status_data(runtime)
    assert data.cache_hit_pct == 86
    assert data.token_in == 88_900 and data.token_out == 308
    assert "↑" not in _lines(data, width=160)[0]


def test_mode_badge_and_run_states() -> None:
    idle_row = _lines(StatusBarData(pwd="~", ctx_used=0), width=120)[0]
    assert "Ready" in idle_row
    running_row = _lines(
        StatusBarData(pwd="~", ctx_used=1_000, run_state="running", mode_badge="PLAN"),
        width=120,
    )[0]
    assert "PLAN" in running_row
    assert "●" in running_row and "Running" in running_row
    failed = StatusBarData(pwd="~", ctx_used=1_000, run_state="failed")
    assert "✗" in _lines(failed, width=120)[0]


def test_dark_light_and_no_color_themes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NO_COLOR", raising=False)
    data = StatusBarData(
        pwd="~/proj", ctx_pct=24.0, ctx_used=48_000, ctx_window=200_000
    )
    dark = StatusBar._build_text(data, 120, theme=get_theme("dark", no_color=False))
    light = StatusBar._build_text(data, 120, theme=get_theme("light", no_color=False))
    assert dark.plain == light.plain
    assert {str(s.style) for s in dark.spans} != {str(s.style) for s in light.spans}
    monkeypatch.setenv("NO_COLOR", "1")
    plain_theme = get_theme(no_color=True)
    no_color = StatusBar._build_text(data, 120, theme=plain_theme)
    assert no_color.plain == dark.plain
    assert all(not s.style or str(s.style) == "" for s in no_color.spans)
    assert "○" in no_color.plain and "Ready" in no_color.plain


def test_format_helpers_boundaries() -> None:
    assert format_tokens(0) == "0"
    assert format_tokens(842) == "842"
    assert format_tokens(3_000) == "3.0k"
    assert format_tokens(9_200) == "9.2k"
    assert format_tokens(12_000) == "12k"
    assert format_tokens(14_200) == "14.2k"
    assert format_tokens(48_000) == "48k"
    assert format_tokens(200_000) == "200k"
    assert format_tokens(2_400_000) == "2.4M"
    assert format_tokens(50_000_000) == "50M"

    assert format_pct(0.0) == "0%"
    assert format_pct(1.4) == "1.4%"
    assert format_pct(5.0) == "5%"
    assert format_pct(24.4) == "24%"

    assert format_cost(0.0002) == "<$0.001"
    assert format_cost(0.004) == "$0.004"
    assert format_cost(0.042) == "$0.042"
    assert format_cost(0.10) == "$0.10"
    assert format_cost(1.234) == "$1.23"

    assert format_context_bar(-10.0) == "▱" * 10
    assert format_context_bar(24.0) == "▰▰" + "▱" * 8
    assert format_context_bar(100.0) == "▰" * 10
    assert format_context_bar(150.0) == "▰" * 10
    assert len(format_context_bar(50.0)) == 10


def test_format_cwd_and_shorten_cwd() -> None:
    home = Path.home()
    assert format_cwd(str(home / "proj" / "x")) == "~/proj/x"
    assert format_cwd(str(home)) == "~"
    assert format_cwd("/etc/hosts") == "/etc/hosts"

    assert shorten_cwd("~/software/myproject/python/mybot", 20) == "~/…/python/mybot"
    assert shorten_cwd("~/software/myproject/python/mybot", 12) == "~/…/mybot"
    assert shorten_cwd("~/software/myproject/python/mybot", 6) == "mybot"
    assert shorten_cwd("/Volumes/N-Code/python/mybot", 10) == "/…/mybot"
    assert shorten_cwd("a/b/mybot", 7) == "…/mybot"
    assert shorten_cwd("mybot", 1) == "…"
    assert shorten_cwd("mybot", 0) == ""
    assert cell_len(shorten_cwd("~/中文目录/测试项目", 8)) <= 8


def test_parse_git_status_variants() -> None:
    assert _parse_git_status("# branch.head main\n") == ("main", False)
    assert _parse_git_status("# branch.head feat/x\n1 .M N... 100644 foo.py\n") == (
        "feat/x",
        True,
    )
    assert _parse_git_status("# branch.head main\n? new.txt\n") == ("main", True)
    assert _parse_git_status("# branch.head (detached)\n") == ("HEAD", False)
    assert _parse_git_status("") == (None, False)


def test_git_info_cached_real_repo_dirty_and_non_repo(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _git_cache is statusbar_data._git_cache
    _git_cache.clear()
    non_repo = tmp_path / "plain"
    non_repo.mkdir()
    assert _git_info_cached(str(non_repo)) == (None, False)
    assert _git_branch_cached(str(non_repo)) is None

    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "-C", str(repo), "init", "-b", "main"], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "config", "user.email", "test@example.com"], check=True
    )
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "Test"], check=True)
    (repo / "a.txt").write_text("hello", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "a.txt"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "init"], check=True)

    _git_cache.clear()
    assert _git_info_cached(str(repo)) == ("main", False)
    assert _git_branch_cached(str(repo)) == "main"

    (repo / "a.txt").write_text("changed", encoding="utf-8")
    _git_cache.clear()
    assert _git_info_cached(str(repo)) == ("main", True)

    _git_cache.clear()

    def _boom(*_args: Any, **_kwargs: Any) -> Any:
        raise subprocess.TimeoutExpired(cmd="git", timeout=0.5)

    monkeypatch.setattr(subprocess, "run", _boom)
    assert _git_info_cached(str(repo)) == (None, False)
    _git_cache.clear()


def test_sum_usage_backwards_compatibility() -> None:
    assert sum_usage(InMemoryTape()) == (None, None)

    tape = InMemoryTape()
    for p, c in [(1000, 250), (5000, 1000), (9000, None)]:
        tape.append_assistant_response(
            CompletionResponse(
                choices=[Choice()],
                usage=CompletionUsage(prompt_tokens=p, completion_tokens=c),
            )
        )
    assert sum_usage(tape) == (15_000, 1250)

    first_id = tape.entries[0].id
    tape.rewind(first_id)
    assert sum_usage(tape) == (15_000, 1250)


def test_summarize_usage_cost_and_kv_cache_extraction() -> None:
    tape = InMemoryTape()
    tape.append_assistant_response(
        CompletionResponse(
            choices=[Choice()],
            usage=CompletionUsage(
                prompt_tokens=10_000,
                completion_tokens=2_000,
                prompt_tokens_details=PromptTokensDetails(cached_tokens=8_000),
            ),
        ),
        model="gpt-4o",
    )
    tape.append(
        TapeEntryKind.USAGE,
        {
            "usage": {
                "prompt_tokens": 10_000,
                "completion_tokens": 1_000,
                "cache_read_input_tokens": 9_000,
            },
            "model": "gpt-4o",
        },
    )
    summary = summarize_usage(tape, model="unknown-fallback")
    assert summary.token_in == 20_000
    assert summary.token_out == 3_000
    assert summary.cached_read_tokens == 17_000
    assert summary.cache_hit_pct == 85
    assert summary.cost is not None and summary.cost > 0

    local_tape = InMemoryTape()
    local_tape.append(
        TapeEntryKind.USAGE,
        {
            "usage": {
                "prompt_tokens": 4_000,
                "completion_tokens": 500,
                "cached_tokens": 2_000,
            }
        },
    )
    local_summary = summarize_usage(local_tape, model="local/qwen4-sc117-iq2xs")
    assert local_summary.token_in == 4_000
    assert local_summary.token_out == 500
    assert local_summary.cache_hit_pct == 50
    assert local_summary.cost is None

    explicit_cost_tape = InMemoryTape()
    explicit_cost_tape.append(
        TapeEntryKind.USAGE,
        {"usage": {"prompt_tokens": 500, "completion_tokens": 100, "cost": 0.015}},
    )
    explicit = summarize_usage(explicit_cost_tape, model="custom-proxy")
    assert explicit.cost == pytest.approx(0.015)


def test_resolve_context_window_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    auth = SimpleNamespace(
        profiles={
            "local": SimpleNamespace(
                model_windows={
                    "local/qwen4-sc117-iq2xs": 131_072,
                    "stripped-model": 65_536,
                },
                context_window=32_768,
            ),
            "invalid": SimpleNamespace(
                model_windows={"m": True},
                context_window=-10,
            ),
        }
    )
    monkeypatch.setattr(config, "load_auth", lambda: auth)

    assert resolve_context_window("local/qwen4-sc117-iq2xs", "local") == 131_072
    assert resolve_context_window("local/stripped-model", "local") == 65_536
    assert resolve_context_window("local/other-model", "local") == 32_768
    assert resolve_context_window("glm-5.1", "invalid") == 202_752
    assert resolve_context_window("local/unknown", "invalid") is None
    assert resolve_context_window("local/unknown", None) is None
    assert CONTEXT_WINDOW == 200_000

    def _corrupt_auth() -> Any:
        raise ValueError("bad json")

    monkeypatch.setattr(config, "load_auth", _corrupt_auth)
    assert resolve_context_window("glm-5.1", "local") == 202_752
    assert resolve_context_window("local/unknown", "local") is None


def test_build_status_data_fresh_session_never_fabricates_window_or_pct(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(config, "load_auth", lambda: SimpleNamespace(profiles={}))
    rt = _fake_runtime(
        str(Path.home() / "proj"),
        used=2_800,
        profile="local",
        model="local/qwen4-sc117-iq2xs",
    )
    data = build_status_data(rt)
    assert data.ctx_window is None
    assert data.ctx_used is None
    assert data.ctx_pct is None
    assert data.token_in is None
    assert data.token_out is None
    assert data.cost is None
    assert data.auto_compact is False

    rendered = StatusBar._build_text(data, width=100).plain
    assert "/200k" not in rendered
    assert "1.4%" not in rendered
    assert "(auto)" not in rendered
    assert "$0.000" not in rendered
    assert "qwen4-sc117-iq2xs" not in rendered
    assert "Ready" in rendered
    assert "ctx " not in rendered


def test_build_status_data_after_turns_uses_real_context_and_telemetry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(config, "load_auth", lambda: SimpleNamespace(profiles={}))
    tape = InMemoryTape()
    tape.append_user("hello")
    tape.append_assistant_response(
        CompletionResponse(
            choices=[Choice()],
            usage=CompletionUsage(
                prompt_tokens=12_000,
                completion_tokens=3_000,
                prompt_tokens_details=PromptTokensDetails(cached_tokens=6_000),
            ),
        ),
        model="gpt-4o",
    )
    rt = _fake_runtime(
        str(Path.home() / "proj"),
        used=20_000,
        profile="work",
        model="gpt-4o",
        tape=tape,
        provider=SimpleNamespace(METADATA=SimpleNamespace(name=Provider.OPENAI)),
        reasoning=ReasoningLevel.HIGH,
        compose_active=True,
        compact_fraction=0.8,
    )
    data = build_status_data(rt)
    assert data.pwd == "~/proj"
    assert data.ctx_window == 128_000
    assert data.ctx_used == 20_000
    assert data.ctx_pct == round(20_000 / 128_000 * 100, 1)
    assert data.token_in == 12_000
    assert data.token_out == 3_000
    assert data.cache_hit_pct == 50
    assert data.cost is not None and data.cost > 0
    assert data.provider_label == "openai"
    assert data.reasoning == "high"
    assert data.mode_badge == "COMPOSE"
    assert data.auto_compact is True

    unknown_tape = InMemoryTape()
    unknown_tape.append_user("hi")
    unknown_rt = _fake_runtime(
        str(Path.home()),
        used=14_200,
        profile="local",
        model="local/qwen4-sc117-iq2xs",
        tape=unknown_tape,
        reasoning=ReasoningLevel.NONE,
    )
    unknown_data = build_status_data(unknown_rt, mode_badge="PLAN")
    assert unknown_data.ctx_window is None
    assert unknown_data.ctx_used == 14_200
    assert unknown_data.ctx_pct is None
    assert unknown_data.reasoning is None
    assert unknown_data.mode_badge == "PLAN"
    assert "ctx 14.2k" in _lines(unknown_data, width=100)[0]
    assert "/200k" not in _lines(unknown_data, width=100)[0]


def test_build_status_data_host_run_states_and_provider_label_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(config, "load_auth", lambda: SimpleNamespace(profiles={}))

    class _Host:
        def __init__(self, status: str, reason: str | None) -> None:
            self._snap = SimpleNamespace(
                status=SimpleNamespace(value=status),
                reason=reason,
            )

        def snapshot(self, _sid: str) -> Any:
            return self._snap

    provider = SimpleNamespace(METADATA=SimpleNamespace(name=Provider.OPENAI))
    rt = _fake_runtime(
        str(Path.cwd()),
        used=0,
        profile="zai",
        model="glm-5.1",
        provider=provider,
        idle_compact_at_tokens=50_000,
    )
    running = build_status_data(
        rt, host=_Host("running", "user_submission"), active_session_id="s1"
    )
    assert running.provider_label == "zai"
    assert running.run_state == "running"
    assert running.run_reason == "user_submission"
    assert running.auto_compact is True

    idle = build_status_data(rt, host=_Host("idle", None), active_session_id="s1")
    assert idle.run_state is None

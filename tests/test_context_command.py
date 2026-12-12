"""Tests for ``/context`` command honest context-window reporting."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from sake import config
from sake.app.build import build_app_runtime
from sake.app.commands.context import context_view
from sake.app.commands.router import SlashCommandRouter
from sake.app.tui.statusbar import build_status_data
from sake.provider.types import (
    Choice,
    CompletionResponse,
    CompletionUsage,
    FinishReason,
    Message,
    PromptTokensDetails,
    Role,
)
from sake.session import FileTapeStore
from tests.test_tui import FakeProvider


def _fake_runtime(
    breakdown: dict[str, int],
    *,
    model: str | None = "local/qwen4-sc117-iq2xs",
    profile: str | None = "local",
) -> Any:
    return SimpleNamespace(
        model=model,
        profile=profile,
        context_token_breakdown=lambda: breakdown,
    )


def _no_profiles() -> Any:
    return SimpleNamespace(profiles={})


def test_context_view_known_registry_window(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "load_auth", _no_profiles)
    rt = _fake_runtime(
        {"system": 2_000, "user": 1_000, "assistant": 500, "compaction": 0},
        model="gpt-4o",
        profile="work",
    )
    out = context_view(rt)
    assert "Context window      3,500 / 128,000 (2.7%)" in out
    assert "[" in out and "]" in out
    assert "System prompt" in out
    assert "User messages" in out
    assert "Assistant" in out
    assert "Compaction" not in out
    assert "Free space" in out
    assert "124,500" in out


def test_context_view_unknown_window_never_fabricates_200k(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(config, "load_auth", _no_profiles)
    rt = _fake_runtime(
        {"system": 8_000, "user": 4_200, "assistant": 2_000, "memory": 0},
        model="local/qwen4-sc117-iq2xs",
        profile="local",
    )
    out = context_view(rt)
    assert (
        "Context used        14,200 tokens "
        "(window unknown — set with /provider window <profile> <size>)"
    ) in out
    assert "200,000" not in out
    assert "Free space" not in out
    assert "System prompt" in out
    assert "User messages" in out
    assert "Assistant" in out
    assert "Meta context" not in out


def test_context_view_unknown_window_handles_zero_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(config, "load_auth", _no_profiles)
    rt = _fake_runtime(
        {"system": 0, "user": 0},
        model="local/qwen4-sc117-iq2xs",
        profile="local",
    )
    out = context_view(rt)
    assert (
        "Context used        0 tokens "
        "(window unknown — set with /provider window <profile> <size>)"
    ) in out
    assert "200,000" not in out


def test_context_view_honors_profile_model_window_and_profile_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    auth = SimpleNamespace(
        profiles={
            "local": SimpleNamespace(
                model_windows={"local/qwen4-sc117-iq2xs": 131_072},
                context_window=65_536,
            )
        }
    )
    monkeypatch.setattr(config, "load_auth", lambda: auth)

    per_model = context_view(
        _fake_runtime(
            {"system": 10_000},
            model="local/qwen4-sc117-iq2xs",
            profile="local",
        )
    )
    assert "Context window      10,000 / 131,072" in per_model

    profile_default = context_view(
        _fake_runtime(
            {"system": 10_000},
            model="local/other-model",
            profile="local",
        )
    )
    assert "Context window      10,000 / 65,536" in profile_default


def test_context_view_clamps_bar_when_usage_exceeds_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(config, "load_auth", _no_profiles)
    rt = _fake_runtime({"system": 150_000}, model="gpt-4o", profile="work")
    out = context_view(rt)
    assert f"  [{'█' * 48}]" in out
    assert "Free space" in out
    assert "      0    0.0%" in out


@pytest.mark.asyncio
async def test_context_command_and_statusbar_agree_for_unknown_local_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=FakeProvider([]),
    )
    runtime.profile, runtime.model = "local", "local/qwen4-sc117-iq2xs"

    out = (await SlashCommandRouter(runtime).run("/context")).message
    assert "window unknown" in out
    assert "200,000" not in out

    status = build_status_data(runtime)
    assert status.ctx_window is None
    assert status.ctx_pct is None


@pytest.mark.asyncio
async def test_context_view_summarizes_side_queries_after_real_calls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setattr(config, "load_auth", _no_profiles)
    usage = CompletionUsage(
        prompt_tokens=100,
        completion_tokens=10,
        prompt_tokens_details=PromptTokensDetails(cached_tokens=25),
    )
    response = CompletionResponse(
        choices=[
            Choice(
                message=Message(role=Role.ASSISTANT, content="suggestion"),
                finish_reason=FinishReason.STOP,
            )
        ],
        usage=usage,
    )
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=FakeProvider([response, response]),
    )
    runtime.profile, runtime.model = "local", "local/qwen4-sc117-iq2xs"
    runtime.role_models["fast"] = "fast-model"

    before = context_view(runtime)
    assert "Side queries" not in before
    assert await runtime.side_query("one", caller="prompt_suggest") == "suggestion"
    assert await runtime.side_query("two", caller="memory_selector") == "suggestion"

    out = context_view(runtime)
    assert out.startswith(before)
    assert "Side queries: 2 calls" in out
    assert "failed" not in out
    assert "↑200 in ↓20 out" in out
    assert "· 25% cached" in out
    assert "prompt_suggest=1" in out
    assert "memory_selector=1" in out

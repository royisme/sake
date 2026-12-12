"""Model-role slot table (A-P1: mechanism only) + UX/persistence (A-P3) +
A-P4: resolve_role_runtime wired into compaction and judge."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from sake import auth, config
from sake.app.commands.roles_cmd import handle_roles, pick_model_action
from sake.roles import ROLE_SLOT_SET, ROLE_SLOTS, resolve_role_model

# ---------------------------------------------------------------------------
# A-P1: mechanism tests (unchanged)
# ---------------------------------------------------------------------------


def test_taxonomy_is_the_nine_reference_slots() -> None:
    assert ROLE_SLOTS == (
        "default",
        "fast",
        "thinking",
        "vision",
        "plan",
        "designer",
        "commit",
        "subtask",
        "advisor",
    )
    assert set(ROLE_SLOTS) == ROLE_SLOT_SET
    assert len(ROLE_SLOT_SET) == len(ROLE_SLOTS)  # no dup names


def test_resolve_returns_assigned_spec_including_cross_provider() -> None:
    table = {"fast": "google@gemini-3-flash", "thinking": "sonnet"}
    assert resolve_role_model("fast", table) == "google@gemini-3-flash"
    assert resolve_role_model("thinking", table) == "sonnet"


def test_unassigned_and_unknown_slots_fall_back_to_none() -> None:
    assert resolve_role_model("fast", {}) is None  # unassigned
    assert resolve_role_model("fast", {"fast": ""}) is None  # empty spec
    assert resolve_role_model("nonsense", {"fast": "x"}) is None  # unknown slot


# ---------------------------------------------------------------------------
# A-P3: auth.select_role persistence
# ---------------------------------------------------------------------------


def test_select_role_persists_spec(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "sake"))
    auth.select_role("fast", "google@gemini-3-flash")
    assert config.load_prefs().role_models["fast"] == "google@gemini-3-flash"


def test_select_role_clear_removes_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "sake"))
    auth.select_role("fast", "google@gemini-3-flash")
    auth.select_role("fast", None)
    assert "fast" not in config.load_prefs().role_models


def test_select_role_cross_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "sake"))
    auth.select_role("thinking", "anthropic@claude-opus-4-5")
    assert config.load_prefs().role_models["thinking"] == "anthropic@claude-opus-4-5"


# ---------------------------------------------------------------------------
# A-P3: /roles command handler
# ---------------------------------------------------------------------------


def _make_router(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    profile: str = "myprofile",
    models: list[str] | None = None,
) -> MagicMock:
    """Minimal mock router for roles_cmd tests."""
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "sake"))
    # Provide a minimal auth.json with one profile so config.load_auth works.
    auth_dir = Path(tmp_path / "sake")
    auth_dir.mkdir(parents=True, exist_ok=True)
    import json

    auth_data = {
        "profiles": {
            profile: {
                "provider": "anthropic",
                "api_key": "k",
                "model": "claude-3-sonnet-20240229",
                "base_url": None,
            }
        }
    }
    (auth_dir / "auth.json").write_text(json.dumps(auth_data), encoding="utf-8")

    runtime = MagicMock()
    runtime.workspace = tmp_path
    runtime.model = "current-model"

    router = MagicMock()
    router.runtime = runtime
    router._available_models = AsyncMock(return_value=models or ["model-a", "model-b"])
    return router


@pytest.mark.asyncio
async def test_roles_cancel_at_slot_picker_returns_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Esc at the first picker (auto_deny → options[0] = cancel) returns the table."""
    router = _make_router(tmp_path, monkeypatch)
    # auto_deny pattern: ask_user returns first option = "__cancel__"
    router.ask_user = AsyncMock(return_value="__cancel__")
    result = await handle_roles(router, [])
    assert "Role assignments" in result.message
    assert "FAST" in result.message


@pytest.mark.asyncio
async def test_roles_slot_profile_model_persists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Full three-step flow assigns profile@model to the slot."""
    router = _make_router(tmp_path, monkeypatch, profile="myprofile", models=["gpt-4o"])
    responses = iter(["fast", "myprofile", "gpt-4o"])

    async def fake_ask(q: object) -> str:
        return next(responses)

    router.ask_user = fake_ask
    result = await handle_roles(router, [])
    assert result.message == "Set fast → myprofile@gpt-4o"
    assert config.load_prefs().role_models["fast"] == "myprofile@gpt-4o"


@pytest.mark.asyncio
async def test_roles_unset_clears_slot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Choosing '(unset → default)' at profile step clears the slot."""
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "sake"))
    # pre-assign
    auth.select_role("plan", "myprofile@some-model")

    router = _make_router(tmp_path, monkeypatch)
    responses = iter(["plan", "__unset__"])

    async def fake_ask(q: object) -> str:
        return next(responses)

    router.ask_user = fake_ask
    result = await handle_roles(router, [])
    assert "Cleared" in result.message
    assert "plan" not in config.load_prefs().role_models


@pytest.mark.asyncio
async def test_roles_cancel_at_profile_step_is_noop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    router = _make_router(tmp_path, monkeypatch)
    responses = iter(["fast", "__cancel__"])

    async def fake_ask(q: object) -> str:
        return next(responses)

    router.ask_user = fake_ask
    result = await handle_roles(router, [])
    assert "No change" in result.message
    assert "fast" not in config.load_prefs().role_models


@pytest.mark.asyncio
async def test_roles_cancel_at_model_step_is_noop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    router = _make_router(tmp_path, monkeypatch)
    responses = iter(["fast", "myprofile", "__cancel__"])

    async def fake_ask(q: object) -> str:
        return next(responses)

    router.ask_user = fake_ask
    result = await handle_roles(router, [])
    assert "No change" in result.message
    assert "fast" not in config.load_prefs().role_models


# ---------------------------------------------------------------------------
# A-P3: /models follow-up action picker
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_models_followup_switch_switches_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Follow-up "__switch__" triggers the existing switch logic."""
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "sake"))

    runtime = MagicMock()
    runtime.model = "old-model"
    runtime.switch_provider = MagicMock()
    router = MagicMock()
    router.runtime = runtime
    router.ask_user = AsyncMock(return_value="__switch__")

    monkeypatch.setattr(auth, "select_model", MagicMock())
    monkeypatch.setattr(auth, "current_client", MagicMock(return_value=MagicMock()))

    result = await pick_model_action(router, "myprofile", "new-model")
    assert "Switched" in result.message
    auth.select_model.assert_called_once_with("myprofile", "new-model")
    runtime.switch_provider.assert_called_once()


@pytest.mark.asyncio
async def test_models_followup_switch_same_model_is_noop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If chosen model == current model, switch is a no-op display."""
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "sake"))

    runtime = MagicMock()
    runtime.model = "same-model"
    router = MagicMock()
    router.runtime = runtime
    router.ask_user = AsyncMock(return_value="__switch__")

    result = await pick_model_action(router, "myprofile", "same-model")
    assert "myprofile@same-model" in result.message
    assert "Switched" not in result.message


@pytest.mark.asyncio
async def test_models_followup_set_role_does_not_switch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """'Set as FAST' persists role assignment but does NOT switch the main model."""
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "sake"))

    runtime = MagicMock()
    runtime.model = "current-model"
    router = MagicMock()
    router.runtime = runtime
    router.ask_user = AsyncMock(return_value="role:fast")

    result = await pick_model_action(router, "myprofile", "gpt-4o")
    assert result.message == "Set fast → myprofile@gpt-4o"
    assert config.load_prefs().role_models["fast"] == "myprofile@gpt-4o"
    # main model NOT switched
    runtime.switch_provider.assert_not_called()


# ---------------------------------------------------------------------------
# A-P4: judge wired to THINKING slot via _rebuild_judge_fn
# ---------------------------------------------------------------------------


def _make_fake_provider(responses: list[Any] | None = None) -> Any:
    """Minimal FakeProvider for judge tests (mirrors test_compaction convention)."""
    from sake.provider.types.provider_config import ProviderConfig

    class _FakeProvider:
        def __init__(self) -> None:
            self.config = ProviderConfig()

        def request_options(self, **_kwargs: Any) -> dict[str, Any]:
            return {}

    return _FakeProvider()


def test_rebuild_judge_uses_thinking_slot_when_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_rebuild_judge_fn closure picks up the THINKING slot model when assigned."""
    from sake.agent.judge import JudgeService
    from sake.app.build import _rebuild_judge_fn, build_app_runtime
    from sake.session import FileTapeStore

    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "sake"))
    session_provider = _make_fake_provider()
    thinking_provider = _make_fake_provider()
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=session_provider,
    )
    runtime.profile = "anthropic"
    runtime.model = "claude-opus-4-8"
    runtime.role_models = {"thinking": "google@gemini-2.5-pro"}

    seen: list[tuple[str, str | None]] = []

    def fake_factory(name: str, model: str | None = None) -> object:
        seen.append((name, model))
        return thinking_provider

    runtime.client_for_profile_fn = fake_factory

    rebuild = _rebuild_judge_fn()
    judge = rebuild(runtime)
    assert isinstance(judge, JudgeService)
    assert judge._provider is thinking_provider
    assert judge._model == "gemini-2.5-pro"


def test_rebuild_judge_unset_thinking_uses_session_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_rebuild_judge_fn falls back to session provider+model when thinking unset."""
    from sake.agent.judge import JudgeService
    from sake.app.build import _rebuild_judge_fn, build_app_runtime
    from sake.session import FileTapeStore

    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "sake"))
    provider = _make_fake_provider()
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=provider,
    )
    runtime.profile = "anthropic"
    runtime.model = "claude-opus-4-8"
    # role_models empty → thinking unassigned

    rebuild = _rebuild_judge_fn()
    judge = rebuild(runtime)
    assert isinstance(judge, JudgeService)
    assert judge._provider is provider
    assert judge._model == "claude-opus-4-8"


def test_rebuild_judge_no_provider_returns_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_rebuild_judge_fn returns None when session has no provider wired."""
    from sake.app.build import _rebuild_judge_fn, build_app_runtime
    from sake.session import FileTapeStore

    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "sake"))
    # No provider passed → session.provider is None
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))

    rebuild = _rebuild_judge_fn()
    result = rebuild(runtime)
    assert result is None


# ---------------------------------------------------------------------------
# /profile headless fallback (_cmd_profile)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_cmd_profile_lists_builtin_profiles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Headless ``_cmd_profile`` lists discovered profile names including builtins."""
    from sake.app.build import build_app_runtime
    from sake.app.commands import SlashCommandRouter
    from sake.session import FileTapeStore

    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "sake"))
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    router = SlashCommandRouter(runtime)

    result = await router._cmd_profile([])
    # "coding" is always the synthetic built-in default.
    assert "coding" in result.message
    # The result lists the heading.
    assert "Available agent personas" in result.message


@pytest.mark.asyncio
async def test_cmd_profile_lists_workspace_profiles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Workspace profiles under .sake/profiles/ appear in ``_cmd_profile`` output."""
    from sake.app.build import build_app_runtime
    from sake.app.commands import SlashCommandRouter
    from sake.session import FileTapeStore

    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "sake"))

    # Create a workspace profile named "analyst".
    profile_dir = tmp_path / ".sake" / "profiles" / "analyst"
    profile_dir.mkdir(parents=True)
    (profile_dir / "profile.toml").write_text('tools = ["read"]\n', encoding="utf-8")

    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    router = SlashCommandRouter(runtime)

    result = await router._cmd_profile([])
    assert "analyst" in result.message
    assert "coding" in result.message

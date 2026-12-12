"""Tests for the ``sake telegram`` sub-app (Slice 5)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from sake import config
from sake.cli_telegram import Candidate, telegram_app
from sake.server.telegram import TelegramError

runner = CliRunner()

_VALID_TOKEN = "123:abcdefghijklmnopqrstuvwxyz0123456789"
_OTHER_TOKEN = "999:zyxwvutsrqponmlkjihgfedcba9876543210"


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Redirect SAKE_HOME and strip telegram env vars for every test."""
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    for var in (
        "TELEGRAM_BOT_TOKEN",
        "TELEGRAM_ALLOWED_USERS",
        "TELEGRAM_GROUP_ALLOWED_CHATS",
    ):
        monkeypatch.delenv(var, raising=False)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _patch_get_me(
    monkeypatch: pytest.MonkeyPatch,
    result: dict[str, Any] | Exception,
) -> None:
    """Patch _get_me to return *result* (or raise if it's an Exception)."""

    async def fake_get_me(token: str) -> dict[str, Any]:
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr("sake.cli_telegram._get_me", fake_get_me)


def _patch_poll_409(monkeypatch: pytest.MonkeyPatch) -> None:
    """Patch _poll_candidates to raise a 409 Conflict error."""

    async def fake_poll(
        token: str, offset: int | None
    ) -> tuple[list[Candidate], int | None]:
        raise TelegramError("Conflict: terminated by other getUpdates request")

    monkeypatch.setattr("sake.cli_telegram._poll_candidates", fake_poll)


# ---------------------------------------------------------------------------
# setup: happy path
# ---------------------------------------------------------------------------


def test_setup_happy_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """Token validated, candidates detected, policy written."""
    _patch_get_me(monkeypatch, {"username": "mybot"})

    batch = [
        Candidate("user", 111, "Roy"),
        Candidate("group", -100222, "Team"),
    ]

    async def fake_poll(
        token: str, offset: int | None
    ) -> tuple[list[Candidate], int | None]:
        return batch, None

    monkeypatch.setattr("sake.cli_telegram._poll_candidates", fake_poll)

    result = runner.invoke(
        telegram_app,
        ["setup"],
        input=f"{_VALID_TOKEN}\ny\ny\nn\n",
    )

    assert result.exit_code == 0, result.output
    # Token saved to auth.json
    auth = config.load_auth()
    assert auth.telegram_bot_token == _VALID_TOKEN
    # Policy written
    prefs = config.load_prefs()
    assert prefs.telegram is not None
    assert prefs.telegram.allowed_users == [111]
    assert prefs.telegram.group_allowed_chats == [-100222]
    # Bot info echoed with t.me link
    assert "t.me/mybot" in result.output


# ---------------------------------------------------------------------------
# setup: bad token format
# ---------------------------------------------------------------------------


def test_setup_bad_token_format_three_attempts() -> None:
    """Three format failures -> exit 1, nothing written."""
    result = runner.invoke(
        telegram_app,
        ["setup"],
        input="badtoken1\nbadtoken2\nbadtoken3\n",
    )

    assert result.exit_code == 1
    assert "Invalid token format" in result.output
    # auth.json should not exist (nothing written)
    assert not config._auth_path().exists()


# ---------------------------------------------------------------------------
# setup: get_me error then success
# ---------------------------------------------------------------------------


def test_setup_get_me_error_then_success(monkeypatch: pytest.MonkeyPatch) -> None:
    """First getMe fails (counts as attempt), second succeeds."""
    calls = [0]

    async def fake_get_me(token: str) -> dict[str, Any]:
        calls[0] += 1
        if calls[0] == 1:
            raise TelegramError("Unauthorized")
        return {"username": "mybot"}

    monkeypatch.setattr("sake.cli_telegram._get_me", fake_get_me)
    _patch_poll_409(monkeypatch)

    result = runner.invoke(
        telegram_app,
        ["setup"],
        input=f"{_VALID_TOKEN}\n{_VALID_TOKEN}\n",
    )

    assert result.exit_code == 0, result.output
    assert "Telegram error: Unauthorized" in result.output
    assert "t.me/mybot" in result.output
    assert calls[0] == 2


# ---------------------------------------------------------------------------
# setup: 409 conflict
# ---------------------------------------------------------------------------


def test_setup_409_conflict(monkeypatch: pytest.MonkeyPatch) -> None:
    """409 from getUpdates -> wizard completes, prefs written, warning present."""
    _patch_get_me(monkeypatch, {"username": "mybot"})
    _patch_poll_409(monkeypatch)

    result = runner.invoke(
        telegram_app,
        ["setup"],
        input=f"{_VALID_TOKEN}\n",
    )

    assert result.exit_code == 0, result.output
    assert "stop 'sake serve'" in result.output
    # Prefs still written (empty policy)
    prefs = config.load_prefs()
    assert prefs.telegram is not None
    # Empty allowed_users warning present
    assert "allowed_users is empty" in result.output


# ---------------------------------------------------------------------------
# setup: preserves existing allowed users
# ---------------------------------------------------------------------------


def test_setup_preserves_existing_allowed_users(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Existing allowed_users are preserved; new ids merged and sorted."""
    config.save_prefs(config.Prefs(telegram=config.TelegramPolicy(allowed_users=[111])))
    _patch_get_me(monkeypatch, {"username": "mybot"})

    async def fake_poll(
        token: str, offset: int | None
    ) -> tuple[list[Candidate], int | None]:
        return [Candidate("user", 222, "Bob")], None

    monkeypatch.setattr("sake.cli_telegram._poll_candidates", fake_poll)

    result = runner.invoke(
        telegram_app,
        ["setup"],
        input=f"{_VALID_TOKEN}\ny\nn\n",
    )

    assert result.exit_code == 0, result.output
    prefs = config.load_prefs()
    assert prefs.telegram is not None
    assert prefs.telegram.allowed_users == [111, 222]


# ---------------------------------------------------------------------------
# setup: env token differs
# ---------------------------------------------------------------------------


def test_setup_env_token_differs_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    """When env token differs from entered, warn env wins at runtime."""
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", _OTHER_TOKEN)
    _patch_get_me(monkeypatch, {"username": "mybot"})
    _patch_poll_409(monkeypatch)

    result = runner.invoke(
        telegram_app,
        ["setup"],
        input=f"n\n{_VALID_TOKEN}\n",
    )

    assert result.exit_code == 0, result.output
    assert "env wins at runtime" in result.output
    # Saved token is the entered one, not the env one
    auth = config.load_auth()
    assert auth.telegram_bot_token == _VALID_TOKEN


# ---------------------------------------------------------------------------
# status
# ---------------------------------------------------------------------------


def test_status_missing_token() -> None:
    """No token -> 'missing' + setup hint."""
    result = runner.invoke(telegram_app, ["status"])

    assert result.exit_code == 0
    assert "missing" in result.output
    assert "sake telegram setup" in result.output


def test_status_with_auth_token(monkeypatch: pytest.MonkeyPatch) -> None:
    """Token from auth.json -> @username, last-4 shown, full token hidden."""
    config.save_auth(config.Auth(telegram_bot_token=_VALID_TOKEN))
    _patch_get_me(monkeypatch, {"username": "mybot"})

    result = runner.invoke(telegram_app, ["status"])

    assert result.exit_code == 0, result.output
    assert "@mybot" in result.output
    assert "6789" in result.output  # last 4 chars
    assert _VALID_TOKEN not in result.output  # full token never shown


# ---------------------------------------------------------------------------
# allow / allow-group
# ---------------------------------------------------------------------------


def test_allow_adds_user() -> None:
    """Fresh allow -> user in list."""
    result = runner.invoke(telegram_app, ["allow", "123"])

    assert result.exit_code == 0
    assert "123" in result.output
    prefs = config.load_prefs()
    assert prefs.telegram is not None
    assert 123 in prefs.telegram.allowed_users


def test_allow_duplicate_exits_zero() -> None:
    """Duplicate allow -> 'already allowed', exit 0."""
    config.save_prefs(config.Prefs(telegram=config.TelegramPolicy(allowed_users=[123])))

    result = runner.invoke(telegram_app, ["allow", "123"])

    assert result.exit_code == 0
    assert "already allowed" in result.output


def test_allow_group_negative_id() -> None:
    """allow-group with negative chat id works (-- separator for Click)."""
    result = runner.invoke(telegram_app, ["allow-group", "--", "-100222"])

    assert result.exit_code == 0, result.output
    prefs = config.load_prefs()
    assert prefs.telegram is not None
    assert -100222 in prefs.telegram.group_allowed_chats


# ---------------------------------------------------------------------------
# serve fallback: auth.json token
# ---------------------------------------------------------------------------


def test_serve_telegram_with_auth_token(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """serve --channel telegram uses auth.json token when env is unset."""
    config.save_auth(config.Auth(telegram_bot_token=_VALID_TOKEN))

    served = {"called": False}

    async def fake_serve(self: Any) -> None:
        served["called"] = True

    monkeypatch.setattr("sake.server.host.ServerHost.serve", fake_serve)

    from sake.cli import app as main_app

    result = runner.invoke(
        main_app,
        ["serve", "--channel", "telegram", "--workspace", str(tmp_path)],
    )

    assert result.exit_code == 0, result.output
    assert served["called"] is True


def test_serve_telegram_without_token_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """No env token, no auth.json token -> BadParameter with setup hint."""
    from sake.cli import app as main_app

    result = runner.invoke(
        main_app,
        ["serve", "--channel", "telegram", "--workspace", str(tmp_path)],
    )

    assert result.exit_code != 0
    assert "telegram setup" in result.output

"""``/config`` and ``/voice``: reading, changing, and resetting settings."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

from sake import config
from sake.app.commands.config_cmd import handle_config
from sake.app.commands.effects import OpenVoiceSetupEffect, RetryVoiceEffect
from sake.app.commands.picker import PickerRequest
from sake.app.commands.settings_catalog import SETTINGS, lookup
from sake.app.commands.voice_cmd import handle_voice, save_service
from sake.statusline_config import StatusLinePrefs
from sake.voice_config import VoicePrefs, VoiceService


def _router(workspace: Path, *answers: str | None) -> Any:
    pending = list(answers)

    async def picker(_request: PickerRequest) -> str | None:
        return pending.pop(0)

    return SimpleNamespace(
        runtime=SimpleNamespace(workspace=workspace),
        frontend="tui",
        picker=picker if answers else None,
    )


async def _config(router: Any, line: str) -> str:
    return (await handle_config(router, line.split())).message


async def test_every_setting_exists_and_lists(tmp_path: Path) -> None:
    blocks: dict[str, Any] = {
        "": config.Prefs,
        "voice": VoicePrefs,
        "status_line": StatusLinePrefs,
    }
    for setting in SETTINGS:
        block, _, leaf = setting.key.rpartition(".")
        model = blocks[block]
        assert leaf in model.model_fields
        assert lookup(tmp_path, setting) == (setting.default, "default")
    text = await _config(_router(tmp_path), "list")
    assert all(setting.key in text for setting in SETTINGS)


async def test_set_get_unset_across_scopes(tmp_path: Path) -> None:
    router = _router(tmp_path)
    assert "(global)" in await _config(router, "set voice.revise off")
    assert config.effective_prefs(tmp_path).voice == VoicePrefs(revise=False)
    assert "on (project)" in await _config(router, "set --project voice.revise true")
    note = await _config(router, "set voice.revise off")
    assert "which wins here" in note
    assert "off (global)" in await _config(router, "unset --project voice.revise")
    assert "on (default)" in await _config(router, "unset voice.revise")


async def test_lists_join_scopes_and_keep_phrases(tmp_path: Path) -> None:
    router = _router(tmp_path)
    await _config(router, "set voice.vocabulary Claude Code, pytest")
    text = await _config(router, "set --project voice.vocabulary sake, pytest")
    assert "Claude Code, pytest, sake (global + project)" in text


async def test_bad_input_changes_nothing(tmp_path: Path) -> None:
    router = _router(tmp_path)
    config.save_prefs(config.Prefs(model="m", max_steps=5))
    for line in (
        "set max_steps many",
        "set max_steps 0",
        "set codemode maybe",
        "set voice.service ghost",
        "set voice.revise_role ghost",
        "set voice.max_seconds 9999",
        "set --project theme x",
    ):
        assert "not changed" in await _config(router, line), line
    assert "Did you mean voice.language" in await _config(router, "get voice.langage")
    assert (await _config(router, "set max_steps")).startswith("Usage")
    assert config.load_prefs() == config.Prefs(model="m", max_steps=5)


async def test_picker_edits_the_scope_it_showed(tmp_path: Path) -> None:
    config.save_project_prefs(tmp_path, config.Prefs(codemode="on"))
    result = await handle_config(_router(tmp_path, "codemode", "only"), [])
    assert "codemode = only (project)" in result.message
    result = await handle_config(_router(tmp_path, "codemode", "__reset__"), [])
    assert "off (default)" in result.message
    assert (await handle_config(_router(tmp_path, None), [])).message == ""


async def test_voice_command(tmp_path: Path) -> None:
    router = _router(tmp_path)
    assert "not set up" in (await handle_voice(router, [])).message
    result = await handle_voice(_router(tmp_path, "unused"), [])
    assert isinstance(result.effect, OpenVoiceSetupEffect)
    save_service("a", VoiceService(kind="openai", model="m1", api_key="secret"))
    save_service("b", VoiceService(kind="command", command="run"))
    status = (await handle_voice(router, ["status"])).message
    assert "Voice input is on: b (run)" in status and "fast is unset" in status
    assert "now uses a" in (await handle_voice(_router(tmp_path, "a"), [])).message
    assert "off" in (await handle_voice(router, ["off"])).message
    assert "is on: a (m1)" in (await handle_voice(router, ["on"])).message
    assert isinstance((await handle_voice(router, ["retry"])).effect, RetryVoiceEffect)
    assert "Unknown" in (await handle_voice(router, ["use", "zzz"])).message
    assert "Removed" in (await handle_voice(router, ["remove", "a"])).message
    assert "secret" not in (config.config_dir() / "auth.json").read_text()
    assert "not set up" in (await handle_voice(router, ["status"])).message
    router.frontend = "inline"
    assert "only available" in (await handle_voice(router, [])).message

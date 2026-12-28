"""Handler for ``/voice``: choose, add and switch voice-input services."""

from __future__ import annotations

from typing import TYPE_CHECKING

from sake import config
from sake.app.commands.effects import (
    EditVoicePromptEffect,
    OpenVoiceSetupEffect,
    RetryVoiceEffect,
)
from sake.app.commands.picker import PickerOption, PickerRequest
from sake.app.commands.types import CommandResult
from sake.app.voice.prompt_store import is_custom, save_prompt
from sake.voice_config import (
    DEFAULT_VOICE_KEY,
    RevisionMode,
    VoicePrefs,
    VoiceService,
)

if TYPE_CHECKING:
    from sake.app.commands.router import SlashCommandRouter

_USAGE = (
    "Usage: /voice [setup | use <name> | remove <name> | mode [clean | article] | "
    "prompt [reset] <clean | article> | on | off | retry | status]"
)
_SETUP = "__setup__"
_TOGGLE = "__toggle__"
_MODE = "__mode__"


def _describe(service: VoiceService) -> str:
    return service.model or service.command or service.kind


def _edit(**changes: object) -> None:
    prefs = config.load_prefs()
    current = prefs.voice or VoicePrefs()
    prefs.voice = current.model_copy(update=changes)
    config.save_prefs(prefs)


def save_service(name: str, service: VoiceService) -> None:
    """Persist ``service`` as ``name`` and make it the one in use."""
    store = config.load_auth()
    store.voice_services[name] = service
    config.save_auth(store)
    _edit(service=name, enabled=True)


def status_text(router: SlashCommandRouter) -> str:
    """Describe the effective voice setup in a few lines."""
    voice = config.effective_prefs(router.runtime.workspace).voice or VoicePrefs()
    services = config.load_auth().voice_services
    service = services.get(voice.service or "")
    if service is None:
        return "Voice input is not set up. Run /voice setup to add a speech service."
    state = "on" if voice.active else "off"
    lines = [
        f"Voice input is {state}: {voice.service} ({_describe(service)})",
        f"  Key        {voice.key or DEFAULT_VOICE_KEY} starts and stops; Esc cancels",
        f"  Language   {voice.language or 'detected'}",
        f"  Revision   {_revision_text(router, voice)}",
        f"  Terms      {', '.join(voice.vocabulary) or 'none'}",
        "Change these with /config.",
    ]
    return "\n".join(lines)


def _mode_of(voice: VoicePrefs) -> RevisionMode:
    return voice.mode or "clean"


def _revision_text(router: SlashCommandRouter, voice: VoicePrefs) -> str:
    """Say what happens after recognition, on which model, with whose prompt."""
    if voice.revise is False:
        return "off"
    mode = _mode_of(voice)
    if mode == "article":
        role = voice.article_role or "default"
    else:
        role = voice.revise_role or "fast"
    slots = config.effective_prefs(router.runtime.workspace).role_models
    if slots.get(role):
        model = f"{role} model"
    else:
        model = "main model" if role == "default" else f"main model ({role} is unset)"
    return f"{mode}, {model}, {'your' if is_custom(mode) else 'default'} prompt"


def _set_mode(router: SlashCommandRouter, mode: RevisionMode) -> CommandResult:
    # Choosing a mode asks for revision, so it also turns a disabled one on.
    _edit(mode=mode, revise=True)
    voice = config.effective_prefs(router.runtime.workspace).voice or VoicePrefs()
    if _mode_of(voice) != mode or voice.revise is False:
        return CommandResult(
            f"Saved {mode} mode, but this project's own settings override it. "
            "See /config voice."
        )
    what = (
        "your dictation becomes an article"
        if mode == "article"
        else "your words are only tidied up"
    )
    return CommandResult(
        f"Voice mode is {mode}: {what}. Edit its prompt with /voice prompt {mode}."
    )


def _use(name: str) -> CommandResult:
    if name not in config.load_auth().voice_services:
        return CommandResult(f"Unknown speech service: {name}. Run /voice to choose.")
    _edit(service=name, enabled=True)
    return CommandResult(f"Voice input now uses {name}.")


def _remove(name: str) -> CommandResult:
    store = config.load_auth()
    if store.voice_services.pop(name, None) is None:
        return CommandResult(f"Unknown speech service: {name}.")
    config.save_auth(store)
    voice = config.load_prefs().voice
    if voice is not None and voice.service == name:
        _edit(service=None)
    return CommandResult(f"Removed speech service {name} and its saved key.")


async def _menu(router: SlashCommandRouter) -> CommandResult:
    assert router.picker is not None
    voice = config.effective_prefs(router.runtime.workspace).voice or VoicePrefs()
    services = config.load_auth().voice_services
    options = [
        PickerOption(
            label=f"{'●' if name == voice.service else ' '} {name}"
            f"  ({_describe(service)})",
            value=name,
        )
        for name, service in services.items()
    ]
    options.append(PickerOption(label="+ Add a speech service", value=_SETUP))
    other: RevisionMode = "clean" if _mode_of(voice) == "article" else "article"
    options.append(PickerOption(label=f"Switch to {other} mode", value=_MODE))
    label = "Turn voice input off" if voice.active else "Turn voice input on"
    options.append(PickerOption(label=label, value=_TOGGLE))
    chosen = await router.picker(PickerRequest(prompt="Voice input", options=options))
    if chosen is None:
        return CommandResult("")
    if chosen == _SETUP:
        return CommandResult("", effect=OpenVoiceSetupEffect())
    if chosen == _MODE:
        return _set_mode(router, other)
    if chosen == _TOGGLE:
        return _switch(router, on=not voice.active)
    return _use(chosen)


def _switch(router: SlashCommandRouter, *, on: bool) -> CommandResult:
    _edit(enabled=on)
    return CommandResult(status_text(router) if on else "Voice input is off.")


async def handle_voice(router: SlashCommandRouter, args: list[str]) -> CommandResult:
    """Run ``/voice``; bare opens the menu, or setup when nothing is saved."""
    if router.frontend != "tui":
        return CommandResult("Voice input is only available in the interactive TUI.")
    match args:
        case []:
            if router.picker is None:
                return CommandResult(status_text(router))
            if not config.load_auth().voice_services:
                return CommandResult("", effect=OpenVoiceSetupEffect())
            return await _menu(router)
        case ["setup"]:
            return CommandResult("", effect=OpenVoiceSetupEffect())
        case ["retry"]:
            return CommandResult("", effect=RetryVoiceEffect())
        case ["status"]:
            return CommandResult(status_text(router))
        case ["on" | "off"]:
            return _switch(router, on=args[0] == "on")
        case ["mode"]:
            voice = config.effective_prefs(router.runtime.workspace).voice
            return CommandResult(f"Voice mode is {_mode_of(voice or VoicePrefs())}.")
        case ["mode", "clean" | "article" as mode]:
            return _set_mode(router, mode)
        case ["prompt", "clean" | "article" as mode]:
            return CommandResult("", effect=EditVoicePromptEffect(mode))
        case ["prompt", "reset", "clean" | "article" as mode]:
            save_prompt(mode, "")
            return CommandResult(f"The {mode} prompt is back to the default.")
        case ["use", name]:
            return _use(name)
        case ["remove", name]:
            return _remove(name)
    return CommandResult(_USAGE)

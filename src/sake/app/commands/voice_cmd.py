"""Handler for ``/voice``: choose, add and switch voice-input services."""

from __future__ import annotations

from typing import TYPE_CHECKING

from sake import config
from sake.app.commands.effects import OpenVoiceSetupEffect, RetryVoiceEffect
from sake.app.commands.picker import PickerOption, PickerRequest
from sake.app.commands.types import CommandResult
from sake.voice_config import DEFAULT_VOICE_KEY, VoicePrefs, VoiceService

if TYPE_CHECKING:
    from sake.app.commands.router import SlashCommandRouter

_USAGE = (
    "Usage: /voice [setup | use <name> | remove <name> | on | off | retry | status]"
)
_SETUP = "__setup__"
_TOGGLE = "__toggle__"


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
    role = voice.revise_role or "fast"
    slots = config.effective_prefs(router.runtime.workspace).role_models
    cleaner = f"{role} model" if slots.get(role) else f"main model ({role} is unset)"
    lines = [
        f"Voice input is {state}: {voice.service} ({_describe(service)})",
        f"  Key        {voice.key or DEFAULT_VOICE_KEY} starts and stops; Esc cancels",
        f"  Language   {voice.language or 'detected'}",
        f"  Clean-up   {'off' if voice.revise is False else cleaner}",
        f"  Terms      {', '.join(voice.vocabulary) or 'none'}",
        "Change these with /config.",
    ]
    return "\n".join(lines)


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
    label = "Turn voice input off" if voice.active else "Turn voice input on"
    options.append(PickerOption(label=label, value=_TOGGLE))
    chosen = await router.picker(PickerRequest(prompt="Voice input", options=options))
    if chosen is None:
        return CommandResult("")
    if chosen == _SETUP:
        return CommandResult("", effect=OpenVoiceSetupEffect())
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
        case ["use", name]:
            return _use(name)
        case ["remove", name]:
            return _remove(name)
    return CommandResult(_USAGE)

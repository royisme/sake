"""Form that adds one speech service, checked before it is saved."""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from typing import ClassVar

from textual import work
from textual.app import ComposeResult
from textual.binding import BindingType
from textual.containers import VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Input, Label, RadioButton, RadioSet

from sake import config
from sake.app.commands.voice_cmd import save_service
from sake.app.voice.services import OPENAI_BASE_URL, PRESETS, Preset, check_service
from sake.app.voice.types import SpeechServiceFactory, VoiceError
from sake.voice_config import VoiceService

_log = logging.getLogger(__name__)


def _matching_profile(base_url: str) -> str | None:
    """Name a saved OpenAI-type profile whose key belongs to ``base_url``."""
    target = base_url.rstrip("/")
    for name, profile in config.load_auth().profiles.items():
        url = (profile.base_url or OPENAI_BASE_URL).rstrip("/")
        if profile.provider == "openai" and profile.api_key and url == target:
            return name
    return None


def service_from_form(
    preset: Preset, *, model: str, base_url: str, api_key: str, command: str
) -> VoiceService:
    """Build the service; a blank key falls back to a profile or the environment."""
    if preset.kind == "command":
        if not command:
            raise VoiceError("Enter the command to run.")
        return VoiceService(kind=preset.kind, command=command)
    if not base_url.startswith(("https://", "http://")):
        raise VoiceError("Enter the base URL, starting with https://")
    service = VoiceService(kind=preset.kind, model=model or None, base_url=base_url)
    if api_key:
        service.api_key = api_key
    elif profile := _matching_profile(base_url):
        service.profile = profile
    elif preset.key_env and os.environ.get(preset.key_env):
        service.api_key_env = preset.key_env
    elif preset.key_env:
        raise VoiceError(f"Enter a key, or set ${preset.key_env} and leave it blank.")
    return service


class VoiceSetupScreen(ModalScreen[str | None]):
    """Resolves to the saved service's name, or ``None`` when cancelled."""

    CSS = """
    VoiceSetupScreen { align: center middle; }
    #voice-box {
        width: 90%;
        max-width: 68;
        min-width: 32;
        height: auto;
        max-height: 95%;
        padding: 1 2;
        background: $surface;
        border: round $primary;
    }
    #voice-hint, #voice-error { width: 100%; height: auto; }
    #voice-hint { color: $text-muted; }
    #voice-error { color: $error; }
    """

    BINDINGS: ClassVar[list[BindingType]] = [("escape", "cancel", "Cancel")]

    def __init__(self, factories: Mapping[str, SpeechServiceFactory]) -> None:
        super().__init__()
        self._factories = factories
        self._presets = [p for p in PRESETS if p.kind in factories]

    def compose(self) -> ComposeResult:
        with VerticalScroll(id="voice-box"):
            yield Label("Add a speech service")
            with RadioSet(id="voice-preset"):
                for index, preset in enumerate(self._presets):
                    yield RadioButton(preset.label, value=index == 0)
            yield Label("", id="voice-hint")
            yield Label("API key", classes="voice-api")
            yield Input(password=True, id="voice-api-key", classes="voice-api")
            yield Label("Model", classes="voice-api")
            yield Input(id="voice-model", classes="voice-api")
            yield Label("Base URL", classes="voice-api")
            yield Input(id="voice-base", classes="voice-api")
            yield Label("Command", classes="voice-command")
            yield Input(
                placeholder="whisper-cli -m model.bin -nt -f {file}",
                id="voice-command",
                classes="voice-command",
            )
            yield Label("", id="voice-error")
            yield Button("Check and save", variant="primary", id="voice-save")

    def on_mount(self) -> None:
        if self._presets:
            self._show(self._presets[0])
        self.query_one("#voice-preset").focus()

    def _value(self, selector: str) -> str:
        return self.query_one(selector, Input).value.strip()

    @property
    def _preset(self) -> Preset:
        index = self.query_one("#voice-preset", RadioSet).pressed_index
        return self._presets[max(0, index)]

    def _show(self, preset: Preset) -> None:
        self.query_one("#voice-hint", Label).update(preset.hint)
        self.query_one("#voice-model", Input).value = preset.model
        self.query_one("#voice-base", Input).value = preset.base_url
        # A key typed for one service must never be sent to another.
        self.query_one("#voice-api-key", Input).value = ""
        self.query_one("#voice-error", Label).update("")
        self.query(".voice-api").set(display=preset.kind != "command")
        self.query(".voice-command").set(display=preset.kind == "command")

    def on_radio_set_changed(self, _event: RadioSet.Changed) -> None:
        self._show(self._preset)

    def on_input_submitted(self, _event: Input.Submitted) -> None:
        self._save()

    def on_button_pressed(self, _event: Button.Pressed) -> None:
        self._save()

    def action_cancel(self) -> None:
        self.dismiss(None)

    @work(exclusive=True)
    async def _save(self) -> None:
        error = self.query_one("#voice-error", Label)
        if not self._presets:
            return
        preset = self._preset
        try:
            service = service_from_form(
                preset,
                model=self._value("#voice-model"),
                base_url=self._value("#voice-base"),
                api_key=self._value("#voice-api-key"),
                command=self._value("#voice-command"),
            )
            error.update("Checking…")
            await check_service(service, self._factories)
        except VoiceError as exc:
            # Service text can hold brackets, which Label would read as markup.
            error.update(str(exc).replace("[", r"\["))
            return
        except Exception:
            _log.exception("voice setup check failed for %s", preset.name)
            error.update("The check failed unexpectedly. See the sake log.")
            return
        save_service(preset.name, service)
        self.dismiss(preset.name)

"""Connects the UI-free voice controller to the dock, the keys, and settings."""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING, Any

from rich.text import Text
from textual.binding import Binding
from textual.timer import Timer

from sake import config
from sake.app.tui.views import DockView
from sake.app.voice.controller import VoiceController, VoiceSetup
from sake.app.voice.types import SpeechServiceFactory, VoiceError, VoicePhase
from sake.voice_config import DEFAULT_VOICE_KEY, VoicePrefs

if TYPE_CHECKING:
    from sake.app.tui.app import SakeApp

_PHASE_LABEL: dict[VoicePhase, str] = {
    "recording": "● Listening",
    "transcribing": "Transcribing…",
    "revising": "Cleaning up…",
}
_METER = " ▁▂▃▄▅▆▇█"
_NOTE_S = 5.0

BINDINGS = (
    Binding(
        DEFAULT_VOICE_KEY,
        "toggle_voice",
        "Voice input",
        id="voice",
        show=False,
        priority=True,
    ),
    # Live only while voice is busy (see check_action); otherwise Esc passes on.
    Binding("escape", "cancel_voice", show=False, priority=True),
)


def _voice_prefs(app: SakeApp) -> VoicePrefs:
    return config.effective_prefs(app.workspace).voice or VoicePrefs()


def speech_factories(app: SakeApp) -> dict[str, SpeechServiceFactory]:
    """Speech services the loaded extensions provide."""
    manager = getattr(app.runtime, "extension_manager", None)
    return manager.speech_services if manager is not None else {}


class DockVoiceSink:
    """Writes voice results into the composer and voice state into the dock."""

    def __init__(self, app: SakeApp) -> None:
        self._app = app
        self._note: Timer | None = None

    @property
    def _dock(self) -> DockView:
        # The base screen, because a modal may be open when a result arrives.
        return self._app.screen_stack[0].query_one("#dock", DockView)

    def set_state(
        self,
        phase: VoicePhase,
        *,
        level: float = 0.0,
        elapsed: float = 0.0,
        message: str = "",
    ) -> None:
        if message and phase == "error":
            self._app.notify(message, severity="warning", markup=False)
        native = getattr(self._dock, "set_voice_state", None)
        if callable(native):
            if phase == "error":
                # The toast above has the full text; leave nothing stuck here.
                phase, message = "idle", ""
            elif phase == "recording":
                message = f"{_key_label(self._app)} Finish · Esc Cancel"
            elif phase in _PHASE_LABEL:
                message = "Esc Cancel"
            native(phase, level=level, elapsed=elapsed, message=message)
            return
        bar = self._dock.key_hints
        if self._note is not None:
            self._note.stop()
            self._note = None
        label = _PHASE_LABEL.get(phase)
        if label is None:
            if phase == "idle" and message:
                # Not a toast: one would cover the words to be checked.
                bar.display = True
                bar.update(Text(message), layout=False)
                self._note = self._app.set_timer(_NOTE_S, self._restore_hints)
            else:
                self._restore_hints()
            return
        if phase == "recording":
            meter = _METER[round(level * (len(_METER) - 1))]
            key = _key_label(self._app)
            clock = f"{int(elapsed) // 60}:{int(elapsed) % 60:02d}"
            label = f"{label} {meter} {clock}  {key} Finish"
        bar.display = True
        bar.update(Text(f"{label}  Esc Cancel"), layout=False)

    def _restore_hints(self) -> None:
        bar = self._dock.key_hints
        bar._applied_text = Text()
        bar.set_state(bar._state, context_warn=bar._context_warn)

    def insert(self, text: str) -> Any:
        composer = self._dock.composer
        native = getattr(composer, "insert_dictation", None)
        if callable(native):
            return native(text)
        start = min(composer.selection)
        composer.history.checkpoint()
        result = composer.replace(text, *sorted(composer.selection))
        composer.history.checkpoint()
        return start, result.end_location

    def replace(self, handle: Any, expected: str, text: str) -> bool:
        composer = self._dock.composer
        start, end = handle
        native = getattr(composer, "replace_dictation", None)
        if callable(native):
            return bool(native(start, end, expected, text))
        if composer.get_text_range(start, end) != expected:
            return False
        composer.history.checkpoint()
        composer.replace(text, start, end)
        composer.history.checkpoint()
        return True


def _voice_key(app: SakeApp) -> str:
    return getattr(app, "voice_key", DEFAULT_VOICE_KEY)


def _key_label(app: SakeApp) -> str:
    """The recording key as hints spell it: ``Ctrl+G``."""
    return "+".join(part.capitalize() for part in _voice_key(app).split("+"))


def make_voice(app: SakeApp) -> VoiceController:
    """Build the controller; settings load per recording, so edits apply at once."""

    def load() -> VoiceSetup:
        prefs = _voice_prefs(app)
        service = config.load_auth().voice_services.get(prefs.service or "")
        if service is None:
            raise VoiceError("No speech service is set up. Run /voice setup.")
        return VoiceSetup(
            prefs=prefs,
            service=service,
            factories=speech_factories(app),
            side_query=getattr(app.runtime, "side_query", None),
            vocabulary=[*prefs.vocabulary, app.workspace.resolve().name],
        )

    return VoiceController(DockVoiceSink(app), load)


def configured_key(app: SakeApp) -> str:
    """The recording key, read once at startup; bad settings fall back."""
    with contextlib.suppress(OSError, ValueError):
        return _voice_prefs(app).key or DEFAULT_VOICE_KEY
    return DEFAULT_VOICE_KEY


def toggle(app: SakeApp) -> None:
    """Start or finish a recording, pointing to setup when there is none."""
    voice = app.voice
    if voice.busy or _voice_prefs(app).active:
        voice.toggle()
    elif _voice_prefs(app).service:
        app.notify("Voice input is off. Run /voice on.")
    else:
        app.notify("Voice input is not set up. Run /voice setup.")


async def open_setup(app: SakeApp) -> None:
    """Show the setup form and report what to press next."""
    from sake.app.tui.screens.modals.voice_setup import VoiceSetupScreen

    name = await app.push_screen_wait(VoiceSetupScreen(speech_factories(app)))
    if name is None:
        app.notify("Voice setup cancelled.")
        return
    from sake.app.voice.recorder import recorder_command

    message = f"Voice input is ready with {name}. Press {_key_label(app)} to talk."
    try:
        recorder_command(_voice_prefs(app).recorder)
    except VoiceError as exc:
        message = f"Saved {name}, but recording will not work yet. {exc}"
    app.notify(message, markup=False)


def retry(app: SakeApp) -> None:
    """Resend the last failed recording."""
    if not app.voice.retry():
        app.notify("There is no failed recording to send again.")

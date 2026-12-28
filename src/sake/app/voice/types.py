"""Contracts between the voice controller, speech services, and frontends."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from sake.voice_config import VoiceService

SAMPLE_RATE = 16_000

VoicePhase = Literal[
    "idle", "recording", "transcribing", "revising", "writing", "error"
]


class VoiceError(Exception):
    """A voice failure whose message is written for the person at the keyboard."""


@dataclass(frozen=True)
class SpeechRequest:
    """One finished recording: 16 kHz mono 16-bit WAV plus recognition hints."""

    wav: bytes
    languages: tuple[str, ...] = ()
    vocabulary: tuple[str, ...] = ()


class SpeechService(Protocol):
    """Turns one recording into text. Raise :class:`VoiceError` on failure."""

    async def transcribe(self, request: SpeechRequest) -> str: ...


SpeechServiceFactory = Callable[[VoiceService], SpeechService]


class VoiceSink(Protocol):
    """The frontend side: shows state and holds the editable text."""

    def set_state(
        self,
        phase: VoicePhase,
        *,
        level: float = 0.0,
        elapsed: float = 0.0,
        message: str = "",
    ) -> None: ...

    def insert(self, text: str) -> Any:
        """Insert ``text`` at the cursor and return a handle for ``replace``."""
        ...

    def replace(self, handle: Any, expected: str, text: str) -> bool:
        """Swap ``expected`` for ``text``; ``False`` if the person edited it."""
        ...

    def append(self, text: str) -> None:
        """Add ``text`` after everything else in the prompt."""
        ...

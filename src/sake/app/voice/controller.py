"""The voice state machine: record, transcribe, insert, then revise in place."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Coroutine, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from sake.app.voice.recorder import Recorder, is_silent, recorder_command, to_wav
from sake.app.voice.revise import SideQuery, revise
from sake.app.voice.services import build_service
from sake.app.voice.types import (
    SpeechRequest,
    SpeechServiceFactory,
    VoiceError,
    VoicePhase,
    VoiceSink,
)
from sake.voice_config import DEFAULT_MAX_SECONDS, VoicePrefs, VoiceService

logger = logging.getLogger(__name__)

_TICK_S = 0.1
_MIN_SECONDS = 0.3
_NO_AUDIO = (
    "No sound reached the microphone. Check the input device, "
    "and that this terminal may use the microphone."
)


@dataclass(frozen=True)
class VoiceSetup:
    """Everything one recording needs, resolved when it starts."""

    prefs: VoicePrefs
    service: VoiceService
    factories: Mapping[str, SpeechServiceFactory]
    side_query: SideQuery | None = None
    vocabulary: Sequence[str] = ()


class VoiceController:
    """Drive one recording at a time; settings are re-read for each one."""

    def __init__(self, sink: VoiceSink, load: Callable[[], VoiceSetup]) -> None:
        self._sink = sink
        self._load = load
        self._phase: VoicePhase = "idle"
        self._recorder: Recorder | None = None
        self._finished = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        # Kept in memory only, so a failed request does not lose what was said.
        self._unsent: bytes | None = None

    @property
    def phase(self) -> VoicePhase:
        return self._phase

    @property
    def busy(self) -> bool:
        return self._task is not None and not self._task.done()

    def _enter(self, phase: VoicePhase, **detail: Any) -> None:
        self._phase = phase
        self._sink.set_state(phase, **detail)

    def _run(self, work: Coroutine[Any, Any, None]) -> None:
        self._task = asyncio.create_task(self._guard(work))

    async def _guard(self, work: Coroutine[Any, Any, None]) -> None:
        try:
            await work
        except VoiceError as exc:
            hint = " Run /voice retry to send it again." if self._unsent else ""
            self._enter("error", message=f"{exc}{hint}")
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("voice input failed")
            self._enter("error", message="Voice input failed. See the sake log.")
        finally:
            recorder, self._recorder = self._recorder, None
            if recorder is not None:
                await recorder.cancel()

    def toggle(self) -> None:
        """Start a recording, or finish the current one."""
        if self._phase == "recording":
            self._finished.set()
            return
        if not self.busy:
            self._finished = asyncio.Event()
            self._run(self._record())

    def retry(self) -> bool:
        """Send the last failed recording again; ``False`` if there is none."""
        if self.busy or self._unsent is None:
            return False
        self._run(self._retry(self._unsent))
        return True

    def cancel(self) -> bool:
        """Abandon the current step; ``False`` when there was nothing to stop.

        Once the transcript is in the prompt it stays there: cancelling the
        revision keeps the words as they were recognised.
        """
        if not self.busy:
            return False
        assert self._task is not None
        self._task.cancel()
        self._unsent = None
        self._enter("idle")
        return True

    async def close(self) -> None:
        """Stop the microphone and wait for it, for application shutdown."""
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)

    async def _record(self) -> None:
        self._unsent = None
        setup = self._load()
        # Fail on a missing plugin now, not after the person has spoken.
        build_service(setup.service, setup.factories)
        recorder = Recorder(
            recorder_command(setup.prefs.recorder),
            max_seconds=setup.prefs.max_seconds or DEFAULT_MAX_SECONDS,
        )
        self._recorder = recorder
        self._enter("recording")
        await recorder.start(on_end=self._finished.set)
        while not self._finished.is_set():
            self._enter("recording", level=recorder.level, elapsed=recorder.elapsed)
            try:
                async with asyncio.timeout(_TICK_S):
                    await self._finished.wait()
            except TimeoutError:
                continue
        self._enter("transcribing", elapsed=recorder.elapsed)
        pcm = await recorder.stop()
        self._recorder = None
        if len(pcm) < _MIN_SECONDS * 32_000:
            self._enter("idle", message="Too short to transcribe.")
            return
        if await asyncio.to_thread(is_silent, pcm):
            raise VoiceError(_NO_AUDIO)
        self._unsent = to_wav(pcm)
        await self._transcribe(setup, self._unsent)

    async def _retry(self, wav: bytes) -> None:
        setup = self._load()
        self._enter("transcribing")
        await self._transcribe(setup, wav)

    async def _transcribe(self, setup: VoiceSetup, wav: bytes) -> None:
        service = build_service(setup.service, setup.factories)
        words = tuple(setup.vocabulary)
        raw = await service.transcribe(SpeechRequest(wav, setup.prefs.languages, words))
        self._unsent = None
        if not raw:
            self._enter("idle", message="No speech was recognised.")
            return
        handle = self._sink.insert(raw)
        if setup.prefs.revise is False or setup.side_query is None:
            self._enter("idle")
            return
        self._enter("revising")
        role = setup.prefs.revise_role or "fast"
        try:
            text = await revise(raw, setup.side_query, vocabulary=words, role=role)
        except Exception:
            logger.exception("voice revision failed")
            text = None
        if text is None:
            self._enter("idle", message="Kept the original words; revision failed.")
        elif text == raw:
            self._enter("idle")
        elif self._sink.replace(handle, raw, text):
            self._enter("idle", message="Revised. Ctrl+Z restores the original words.")
        else:
            self._enter("idle", message="Kept your edit instead of the revision.")

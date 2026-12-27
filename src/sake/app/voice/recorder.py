"""Microphone capture through whichever system recorder is installed."""

from __future__ import annotations

import array
import asyncio
import contextlib
import io
import math
import shlex
import shutil
import sys
import wave
from collections.abc import Callable, Sequence

from sake.app.voice.types import SAMPLE_RATE, VoiceError

_BYTES_PER_SECOND = SAMPLE_RATE * 2
# Long enough to answer macOS's first-use microphone prompt; Esc still cancels.
_START_TIMEOUT_S = 15.0
_STOP_TIMEOUT_S = 2.0
# Peak amplitude (of 32767) under which a recording is treated as silence. A
# denied macOS microphone permission yields exact zeros rather than an error.
_SILENCE_PEAK = 60

_RATE = str(SAMPLE_RATE)
_SOX = "-q -t raw -r {rate} -e signed -b 16 -c 1 -"
_LINUX: tuple[str, ...] = (
    "parec --raw --format=s16le --rate={rate} --channels=1",
    "arecord -q -t raw -f S16_LE -r {rate} -c 1",
    f"rec {_SOX}",
    "ffmpeg -nostdin -loglevel error -f pulse -i default -ac 1 -ar {rate} -f s16le -",
)
_MACOS: tuple[str, ...] = (
    f"rec {_SOX}",
    "ffmpeg -nostdin -loglevel error -f avfoundation -i :default "
    "-ac 1 -ar {rate} -f s16le -",
)


def install_hint() -> str:
    """Name the shortest way to get a recorder on this platform."""
    if sys.platform == "darwin":
        return "Install one with: brew install sox"
    return "Install one with: sudo apt install alsa-utils (or sox, ffmpeg)"


def recorder_command(override: str | None = None) -> list[str]:
    """Return the capture command: raw 16 kHz mono s16le on stdout."""
    if override:
        try:
            argv = shlex.split(override)
        except ValueError as exc:
            raise VoiceError(f"voice.recorder is not a valid command: {exc}") from exc
        if not argv or shutil.which(argv[0]) is None:
            raise VoiceError(f"voice.recorder was not found: {override}")
        return argv
    for template in _MACOS if sys.platform == "darwin" else _LINUX:
        argv = template.format(rate=_RATE).split()
        if shutil.which(argv[0]) is not None:
            return argv
    raise VoiceError(f"No audio recorder found. {install_hint()}")


def to_wav(pcm: bytes) -> bytes:
    """Wrap raw samples in a WAV container."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(SAMPLE_RATE)
        out.writeframes(pcm)
    return buffer.getvalue()


def _samples(pcm: bytes) -> array.array[int]:
    samples = array.array("h", pcm[: len(pcm) - len(pcm) % 2])
    if sys.byteorder == "big":
        samples.byteswap()
    return samples


def level_of(pcm: bytes) -> float:
    """Loudness of ``pcm`` on a 0-1 meter scale (-50 dBFS to 0 dBFS)."""
    samples = _samples(pcm)
    if not samples:
        return 0.0
    rms = math.sqrt(sum(s * s for s in samples) / len(samples))
    if rms < 1:
        return 0.0
    return min(1.0, max(0.0, 1 + 20 * math.log10(rms / 32768) / 50))


def is_silent(pcm: bytes) -> bool:
    """Whether nothing above the noise floor was captured."""
    samples = _samples(pcm)
    return not samples or max(max(samples), -min(samples)) < _SILENCE_PEAK


class Recorder:
    """One recording. ``start`` once, then ``stop`` or ``cancel`` once."""

    def __init__(self, argv: Sequence[str], *, max_seconds: int) -> None:
        self._argv = list(argv)
        self._max_bytes = max_seconds * _BYTES_PER_SECOND
        self._pcm = bytearray()
        self._process: asyncio.subprocess.Process | None = None
        self._reader: asyncio.Task[None] | None = None
        self._first_audio = asyncio.Event()

    @property
    def elapsed(self) -> float:
        """Seconds of audio captured so far."""
        return len(self._pcm) / _BYTES_PER_SECOND

    @property
    def level(self) -> float:
        """Loudness of the last tenth of a second."""
        # An even offset keeps the window aligned to whole samples.
        start = max(0, len(self._pcm) - _BYTES_PER_SECOND // 10)
        return level_of(bytes(self._pcm[start - start % 2 :]))

    async def start(self, *, on_end: Callable[[], None] | None = None) -> None:
        """Start capturing; return once audio flows or raise ``VoiceError``.

        ``on_end`` runs if capture ends by itself: the time limit was reached
        or the recorder exited.
        """
        try:
            self._process = await asyncio.create_subprocess_exec(
                *self._argv,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except OSError as exc:
            raise VoiceError(f"Cannot start {self._argv[0]}: {exc}") from exc
        self._reader = asyncio.create_task(self._read(on_end))
        try:
            async with asyncio.timeout(_START_TIMEOUT_S):
                await self._first_audio.wait()
        except TimeoutError:
            await self.cancel()
            raise VoiceError(f"{self._argv[0]} opened but sent no audio.") from None
        except BaseException:
            await self.cancel()
            raise
        if not self._pcm:
            detail = await self._stderr_line()
            await self.cancel()
            raise VoiceError(f"Cannot record: {detail or self._argv[0] + ' exited'}")

    async def _read(self, on_end: Callable[[], None] | None) -> None:
        assert self._process is not None and self._process.stdout is not None
        try:
            while len(self._pcm) < self._max_bytes:
                chunk = await self._process.stdout.read(4096)
                if not chunk:
                    break
                self._pcm.extend(chunk)
                self._first_audio.set()
        finally:
            self._first_audio.set()
        if self._pcm and on_end is not None:
            on_end()

    async def _stderr_line(self) -> str:
        assert self._process is not None and self._process.stderr is not None
        with contextlib.suppress(TimeoutError):
            async with asyncio.timeout(0.5):
                raw = await self._process.stderr.read(4096)
                lines = raw.decode("utf-8", "replace").strip().splitlines()
                return lines[-1][:200] if lines else ""
        return ""

    async def _shut_down(self) -> None:
        process, self._process = self._process, None
        reader, self._reader = self._reader, None
        if process is None:
            return
        with contextlib.suppress(ProcessLookupError):
            process.terminate()
        try:
            async with asyncio.timeout(_STOP_TIMEOUT_S):
                # Let the reader reach end-of-file first: the last words are
                # often still in the pipe when the person stops.
                if reader is not None:
                    await asyncio.wait([reader])
                await process.communicate()
        except TimeoutError:
            with contextlib.suppress(ProcessLookupError):
                process.kill()
            await process.wait()
        finally:
            if reader is not None:
                reader.cancel()

    async def stop(self) -> bytes:
        """Stop capturing and return the raw samples."""
        await self._shut_down()
        end = min(len(self._pcm), self._max_bytes)
        return bytes(self._pcm[: end - end % 2])

    async def cancel(self) -> None:
        """Stop capturing and drop the audio."""
        await self._shut_down()
        self._pcm.clear()

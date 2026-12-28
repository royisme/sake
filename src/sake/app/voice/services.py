"""Speech services shipped with sake, and the lookup shared by all of them."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import os
import shlex
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from sake import config
from sake.app.voice.recorder import to_wav
from sake.app.voice.types import (
    SAMPLE_RATE,
    SpeechRequest,
    SpeechService,
    SpeechServiceFactory,
    VoiceError,
)
from sake.redact import redact_text
from sake.voice_config import VoiceService

OPENAI_BASE_URL = "https://api.openai.com/v1"
COHERE_BASE_URL = "https://api.cohere.com/v2"
_TIMEOUT = httpx.Timeout(90.0, connect=10.0)
_COMMAND_TIMEOUT_S = 180.0
# Whisper reads at most 224 prompt tokens; stay well inside that.
_PROMPT_MAX_CHARS = 400
_MAX_KEYWORDS = 100


@dataclass(frozen=True)
class Preset:
    """Setup-form defaults for one service."""

    name: str
    label: str
    kind: str
    model: str = ""
    base_url: str = ""
    key_env: str = ""
    hint: str = ""


PRESETS: tuple[Preset, ...] = (
    Preset(
        "openai",
        "OpenAI",
        "openai",
        "gpt-transcribe",
        OPENAI_BASE_URL,
        "OPENAI_API_KEY",
        "Leave the key blank to reuse a saved OpenAI profile or $OPENAI_API_KEY.",
    ),
    Preset(
        "groq",
        "Groq (Whisper)",
        "openai",
        "whisper-large-v3-turbo",
        "https://api.groq.com/openai/v1",
        "GROQ_API_KEY",
        "Leave the key blank to use $GROQ_API_KEY.",
    ),
    Preset(
        "qwen",
        "Qwen ASR (Alibaba)",
        "qwen",
        "qwen3-asr-flash",
        "",
        "DASHSCOPE_API_KEY",
        "Base URL: copy your workspace's compatible-mode/v1 address.",
    ),
    Preset(
        "cohere",
        "Cohere Transcribe",
        "cohere",
        "cohere-transcribe-2.0",
        COHERE_BASE_URL,
        "CO_API_KEY",
        "Leave the key blank to use $CO_API_KEY. It takes no list of terms.",
    ),
    Preset(
        "local",
        "Local server",
        "openai",
        "whisper-1",
        "http://localhost:8000/v1",
        "",
        "Any server with an OpenAI-style /audio/transcriptions route.",
    ),
    Preset(
        "command",
        "Local command",
        "command",
        hint="{file} becomes the WAV path; the command prints the text.",
    ),
)


def resolve_key(service: VoiceService) -> str | None:
    """Find the service's key without ever copying it between files."""
    if service.api_key:
        return service.api_key
    if service.api_key_env:
        if value := os.environ.get(service.api_key_env):
            return value
        raise VoiceError(f"${service.api_key_env} is not set in this shell.")
    if service.profile:
        saved = config.load_auth().profiles.get(service.profile)
        if saved is None or not saved.api_key:
            raise VoiceError(f"Provider profile {service.profile!r} has no saved key.")
        return saved.api_key
    return None


def _reason(response: httpx.Response) -> str:
    """One safe line from an error body: no secrets, no control characters."""
    detail: Any = None
    with contextlib.suppress(ValueError):
        detail = response.json()
    if isinstance(detail, dict):
        detail = detail.get("error", detail.get("message", detail))
    if isinstance(detail, dict):
        detail = detail.get("message", detail)
    text = " ".join(str(detail or response.text).split())
    text = "".join(ch for ch in redact_text(text) if ch.isprintable())
    return text[:200] or response.reason_phrase


async def _post(
    service: VoiceService, path: str, *, base_url: str, **kwargs: Any
) -> Any:
    key = resolve_key(service)
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    url = f"{base_url.rstrip('/')}/{path}"
    try:
        async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
            response = await client.post(url, headers=headers, **kwargs)
    except httpx.TimeoutException as exc:
        raise VoiceError("The speech service did not answer in time.") from exc
    except (httpx.HTTPError, httpx.InvalidURL, ValueError) as exc:
        raise VoiceError(f"Cannot reach the speech service: {exc}") from exc
    if response.status_code in (401, 403, 498):
        raise VoiceError(f"The speech service rejected the key: {_reason(response)}")
    if response.is_error:
        raise VoiceError(
            f"Speech service error {response.status_code}: {_reason(response)}"
        )
    try:
        return response.json()
    except ValueError as exc:
        raise VoiceError("The speech service sent an unreadable answer.") from exc


class OpenAISpeech:
    """``POST /audio/transcriptions``: OpenAI, Groq, and compatible servers."""

    default_base_url = OPENAI_BASE_URL

    def __init__(self, service: VoiceService) -> None:
        self._service = service

    def _fields(self, request: SpeechRequest) -> dict[str, Any]:
        model = self._service.model or "gpt-transcribe"
        fields: dict[str, Any] = {"model": model, "response_format": "json"}
        if model.startswith("gpt-transcribe"):
            # This family takes lists, and rejects a keyword holding < or >.
            if request.languages:
                fields["languages[]"] = list(request.languages)
            words = [w for w in request.vocabulary if not {"<", ">"} & set(w)]
            if words:
                fields["keywords[]"] = words[:_MAX_KEYWORDS]
            return fields
        if len(request.languages) == 1:
            fields["language"] = request.languages[0].split("-")[0]
        if request.vocabulary:
            fields["prompt"] = ", ".join(request.vocabulary)[:_PROMPT_MAX_CHARS]
        return fields

    async def transcribe(self, request: SpeechRequest) -> str:
        body = await _post(
            self._service,
            "audio/transcriptions",
            base_url=self._service.base_url or self.default_base_url,
            data=self._fields(request),
            files={"file": ("speech.wav", request.wav, "audio/wav")},
        )
        text = body.get("text") if isinstance(body, dict) else None
        if not isinstance(text, str):
            raise VoiceError("The speech service answered without any text.")
        return text.strip()


class CohereSpeech(OpenAISpeech):
    """Cohere Transcribe: the same route, but ``language`` is required.

    It takes no vocabulary, so terms are only corrected by the revision pass.
    """

    default_base_url = COHERE_BASE_URL

    def _fields(self, request: SpeechRequest) -> dict[str, Any]:
        one = len(request.languages) == 1
        return {
            "model": self._service.model or "cohere-transcribe-2.0",
            "language": request.languages[0].split("-")[0] if one else "auto",
        }


class QwenSpeech:
    """Qwen ASR through Model Studio's OpenAI-compatible chat route."""

    def __init__(self, service: VoiceService) -> None:
        if not service.base_url:
            raise VoiceError("Qwen ASR needs your workspace's base URL.")
        self._service = service
        self._base_url = service.base_url

    async def transcribe(self, request: SpeechRequest) -> str:
        data = base64.b64encode(request.wav).decode("ascii")
        audio = {"data": f"data:audio/wav;base64,{data}"}
        messages: list[dict[str, Any]] = []
        if request.vocabulary:
            context = ", ".join(request.vocabulary)
            messages.append({"role": "system", "content": context})
        messages.append(
            {
                "role": "user",
                "content": [{"type": "input_audio", "input_audio": audio}],
            }
        )
        options: dict[str, Any] = {"enable_itn": True}
        if len(request.languages) == 1:
            options["language"] = request.languages[0].split("-")[0]
        body = await _post(
            self._service,
            "chat/completions",
            base_url=self._base_url,
            json={
                "model": self._service.model or "qwen3-asr-flash",
                "messages": messages,
                "stream": False,
                "asr_options": options,
            },
        )
        try:
            text = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            text = None
        # Silence comes back as an empty or null content, not as an error.
        return text.strip() if isinstance(text, str) else ""


class CommandSpeech:
    """Any local program that prints the transcript of a WAV file."""

    def __init__(self, service: VoiceService) -> None:
        try:
            self._argv = shlex.split(service.command or "")
        except ValueError as exc:
            raise VoiceError(f"The command is not valid: {exc}") from exc
        if not self._argv:
            raise VoiceError("This voice service has no command.")
        if not any("{file}" in part for part in self._argv):
            self._argv.append("{file}")

    async def transcribe(self, request: SpeechRequest) -> str:
        with tempfile.TemporaryDirectory(prefix="sake-voice-") as folder:
            wav = Path(folder) / "speech.wav"
            wav.write_bytes(request.wav)
            argv = [part.replace("{file}", str(wav)) for part in self._argv]
            try:
                process = await asyncio.create_subprocess_exec(
                    *argv,
                    stdin=asyncio.subprocess.DEVNULL,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
            except OSError as exc:
                raise VoiceError(f"Cannot run {argv[0]}: {exc}") from exc
            try:
                async with asyncio.timeout(_COMMAND_TIMEOUT_S):
                    out, err = await process.communicate()
            except TimeoutError as exc:
                raise VoiceError(f"{argv[0]} took too long.") from exc
            finally:
                if process.returncode is None:
                    with contextlib.suppress(ProcessLookupError):
                        process.kill()
                    await process.wait()
        if process.returncode != 0:
            lines = err.decode("utf-8", "replace").strip().splitlines()
            detail = lines[-1][:200] if lines else f"exit {process.returncode}"
            raise VoiceError(f"{argv[0]} failed: {detail}")
        return out.decode("utf-8", "replace").strip()


BUILTIN_SERVICES: dict[str, SpeechServiceFactory] = {
    "openai": OpenAISpeech,
    "qwen": QwenSpeech,
    "cohere": CohereSpeech,
    "command": CommandSpeech,
}


def build_service(
    service: VoiceService, factories: Mapping[str, SpeechServiceFactory]
) -> SpeechService:
    """Instantiate the implementation registered for ``service.kind``."""
    factory = factories.get(service.kind)
    if factory is None:
        known = ", ".join(sorted(factories)) or "none"
        raise VoiceError(
            f"No extension provides speech service {service.kind!r} (loaded: {known})."
        )
    return factory(service)


async def check_service(
    service: VoiceService, factories: Mapping[str, SpeechServiceFactory]
) -> None:
    """Send one second of silence so a bad key or address fails before saving."""
    silence = to_wav(bytes(SAMPLE_RATE * 2))
    await build_service(service, factories).transcribe(SpeechRequest(silence))

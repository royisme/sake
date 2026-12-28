"""Persisted voice-input settings (leaf module: pydantic only).

:class:`VoiceService` lives in ``auth.json`` because it can hold a key;
:class:`VoicePrefs` lives in ``settings.json`` and never holds one.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

DEFAULT_VOICE_KEY = "ctrl+g"
DEFAULT_MAX_SECONDS = 300

# What the second pass does: tidy the words, or write an article from them.
RevisionMode = Literal["clean", "article"]


class VoiceService(BaseModel):
    """One user-named speech service.

    ``kind`` selects the implementation an extension registered. The key comes
    from the first of ``api_key``, the ``api_key_env`` variable, or the saved
    provider profile called ``profile``.
    """

    kind: str
    model: str | None = None
    base_url: str | None = None
    api_key: str | None = None
    api_key_env: str | None = None
    profile: str | None = None
    command: str | None = None


class VoicePrefs(BaseModel):
    """Voice behaviour. ``None`` / empty means "unset here, fall back"."""

    enabled: bool | None = None
    service: str | None = None
    # Comma-separated codes, e.g. ``zh,en`` for mixed speech. Unset = detect.
    language: str | None = None
    revise: bool | None = None
    mode: RevisionMode | None = None
    # Role slot per mode; an unassigned slot uses the main model.
    revise_role: str | None = None
    article_role: str | None = None
    vocabulary: list[str] = Field(default_factory=list)
    key: str | None = None
    recorder: str | None = None
    max_seconds: int | None = Field(default=None, ge=1, le=600)

    @field_validator("vocabulary")
    @classmethod
    def _clean_vocabulary(cls, words: list[str]) -> list[str]:
        cleaned = (" ".join(word.split()) for word in words)
        return list(dict.fromkeys(word for word in cleaned if word))

    @property
    def languages(self) -> tuple[str, ...]:
        """Configured language codes, empty when the service should detect."""
        raw = (self.language or "").split(",")
        codes = [code.strip().lower() for code in raw if code.strip()]
        return () if "auto" in codes else tuple(codes)

    @property
    def active(self) -> bool:
        """Whether a service is chosen and voice is not switched off."""
        return bool(self.service) and self.enabled is not False


def merge_voice(base: VoicePrefs | None, over: VoicePrefs | None) -> VoicePrefs | None:
    """Overlay ``over`` on ``base`` per field; vocabularies are concatenated."""
    if base is None or over is None:
        return over or base
    merged = base.model_dump() | over.model_dump(exclude_none=True)
    merged["vocabulary"] = [*base.vocabulary, *over.vocabulary]
    return VoicePrefs.model_validate(merged)

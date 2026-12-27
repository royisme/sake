"""Built-in extension: the speech services voice input can use out of the box."""

from __future__ import annotations

from sake.app.extensions.models import ExtensionAPI
from sake.app.voice.services import BUILTIN_SERVICES


def setup(api: ExtensionAPI) -> None:
    """Register them through the same call a workspace extension would use."""
    for kind, factory in BUILTIN_SERVICES.items():
        api.register_speech_service(kind, factory)

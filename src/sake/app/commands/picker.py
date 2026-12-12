"""Nullable interactive picker contract for slash commands."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field


@dataclass(frozen=True)
class PickerOption:
    """One selectable option in a slash-command picker."""

    label: str
    value: str
    description: str = ""


@dataclass(frozen=True)
class PickerRequest:
    """Frontend-rendered selection request that returns ``None`` on Esc cancel."""

    prompt: str
    options: list[PickerOption] = field(default_factory=list)
    searchable: bool = False
    allow_custom: bool = False
    custom_label: str = "+ Custom value…"
    custom_placeholder: str = "Type value and press Enter"
    footer_hint: str | None = None
    session_controls: bool = False


ChoicePicker = Callable[[PickerRequest], Awaitable[str | None]]

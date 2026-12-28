"""Declarative front-end effects returned by ``SlashCommandRouter``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sake.voice_config import RevisionMode


@dataclass(frozen=True)
class NewSessionEffect:
    """Create and activate a fresh host-managed session."""


@dataclass(frozen=True)
class ClearSessionEffect:
    """Clear the visible transcript and activate a fresh host-managed session."""


@dataclass(frozen=True)
class ResumeSessionEffect:
    """Switch to ``session_id``, or open the session picker when ``None``."""

    session_id: str | None = None


@dataclass(frozen=True)
class ForkSessionEffect:
    """Clone the active tape into a new host-managed session and switch to it."""


@dataclass(frozen=True)
class SwitchProfileEffect:
    """Switch agent persona to ``name``, or open the persona picker when ``None``."""

    name: str | None = None


@dataclass(frozen=True)
class OpenLoginWizardEffect:
    """Open the interactive provider login modal/wizard."""


@dataclass(frozen=True)
class ResumeRunEffect:
    """Resume the active session's paused host run."""


@dataclass(frozen=True)
class OpenEditorEffect:
    """Suspend the interactive frontend and edit composer text in ``$EDITOR``."""


@dataclass(frozen=True)
class SwitchThemeEffect:
    """Switch the TUI color theme to ``name``, or open a theme picker when ``None``."""

    name: str | None = None


@dataclass(frozen=True)
class ToggleSidebarEffect:
    """Show or hide the TUI workspace sidebar; ``None`` toggles."""

    mode: str | None = None


@dataclass(frozen=True)
class SyncTranscriptEffect:
    """Re-render the visible transcript from the active tape after ``/rewind``."""


@dataclass(frozen=True)
class ExpandToolEffect:
    """Expand the latest (or indexed) tool call output in ``--inline`` mode."""

    index: int | None = None


@dataclass(frozen=True)
class OpenVoiceSetupEffect:
    """Open the form that adds a voice-input speech service."""


@dataclass(frozen=True)
class EditVoicePromptEffect:
    """Open the voice revision prompt for ``mode`` in ``$EDITOR``."""

    mode: RevisionMode


@dataclass(frozen=True)
class RetryVoiceEffect:
    """Send the last failed voice recording to the speech service again."""


FrontendEffect = (
    NewSessionEffect
    | ClearSessionEffect
    | ResumeSessionEffect
    | ForkSessionEffect
    | SwitchProfileEffect
    | OpenLoginWizardEffect
    | ResumeRunEffect
    | OpenEditorEffect
    | SwitchThemeEffect
    | ToggleSidebarEffect
    | SyncTranscriptEffect
    | ExpandToolEffect
    | OpenVoiceSetupEffect
    | EditVoicePromptEffect
    | RetryVoiceEffect
)


def apply_headless_effect(runtime: object, host: object, result: object) -> object:
    """Apply host-safe session effects for non-interactive server/headless callers."""
    from sake.app.commands.types import CommandResult

    assert isinstance(result, CommandResult)
    effect = result.effect
    if effect is None:
        return result
    rt: Any = runtime
    h: Any = host
    if isinstance(effect, (NewSessionEffect, ClearSessionEffect)):
        new_rt = h.open_session(None)
        rt.replace_record(new_rt.record)
        return CommandResult(
            f"New session: {new_rt.record.meta.id}"
            if isinstance(effect, NewSessionEffect)
            else "Conversation cleared — fresh session."
        )
    if isinstance(effect, ResumeSessionEffect) and effect.session_id:
        try:
            target_rt = h.open_session(effect.session_id)
        except (FileNotFoundError, ValueError):
            return CommandResult(f"Session not found: {effect.session_id}")
        rt.replace_record(target_rt.record)
        return CommandResult(f"Resumed session: {effect.session_id}")
    if isinstance(effect, ForkSessionEffect):
        forked = rt.session.tape.fork().entries
        if not forked:
            return CommandResult("Nothing to fork — the session is empty.")
        old_title = rt.record.meta.title or "session"
        record = rt.store.create(
            cwd=rt.workspace,
            profile=rt.profile,
            model=rt.model,
            title=f"Fork of {old_title}",
            entries=forked,
        )
        # The cached runtime and this one must share a tape: each copy numbers its
        # own entries, and a duplicate id hides earlier turns on reload.
        rt.replace_record(h.open_session(record.meta.id).record)
        return CommandResult(f"Forked into new session: {record.meta.id}")
    return result

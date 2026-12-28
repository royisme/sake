"""Revision prompts: the shipped defaults and the person's own versions.

A saved version is a Markdown file under ``voice-prompts/`` in the sake home. It
is read for every recording, so an edit made in any editor applies at once.
"""

from __future__ import annotations

from pathlib import Path

from sake import config
from sake.voice_config import RevisionMode


def default_prompt(mode: RevisionMode) -> str:
    """The instructions sake ships for ``mode``."""
    path = Path(__file__).parent / "prompts" / f"{mode}.md"
    return path.read_text(encoding="utf-8").strip()


def prompt_path(mode: RevisionMode) -> Path:
    """Where the person's own instructions for ``mode`` are kept."""
    return config.config_dir() / "voice-prompts" / f"{mode}.md"


def load_prompt(mode: RevisionMode) -> str:
    """The instructions in effect; a missing or blank file means the default."""
    try:
        saved = prompt_path(mode).read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        saved = ""
    return saved or default_prompt(mode)


def is_custom(mode: RevisionMode) -> bool:
    """Whether the person changed the instructions for ``mode``."""
    return load_prompt(mode) != default_prompt(mode)


def save_prompt(mode: RevisionMode, text: str) -> bool:
    """Save ``text``; blank or default text removes the file and returns ``False``."""
    path, text = prompt_path(mode), text.strip()
    if not text or text == default_prompt(mode):
        path.unlink(missing_ok=True)
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")
    return True

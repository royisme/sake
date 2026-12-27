"""Composer edits beyond plain typing: newlines, pastes, and dictated text."""

from __future__ import annotations

from typing import TYPE_CHECKING

from textual.css.query import NoMatches

from sake.app.tui.file_complete import FileMentionAutocomplete
from sake.app.tui.transcript_widgets import InlineRadioSelect

if TYPE_CHECKING:
    from sake.app.tui.widgets import Composer

Location = tuple[int, int]

SHELL_PREFIXES = ("!", "！")  # noqa: RUF001 - full-width form typed by CJK IMEs


def _is_latin_word_char(char: str) -> bool:
    return char.isascii() and char.isalnum()


def _advance(start: Location, text: str) -> Location:
    lines = text.split("\n")
    if len(lines) == 1:
        return start[0], start[1] + len(text)
    return start[0] + len(lines) - 1, len(lines[-1])


def newline_from_backslash(composer: Composer) -> bool:
    r"""Turn a ``\`` right before the cursor into a line break."""
    row, column = composer.cursor_location
    if not composer.selection.is_empty or column == 0:
        return False
    if composer.document.get_line(row)[column - 1] != "\\":
        return False
    composer.replace(
        "\n", (row, column - 1), (row, column), maintain_selection_offset=False
    )
    return True


def paste_text(composer: Composer, text: str) -> bool:
    """Insert a long paste as a token; the same paste again expands it."""
    body = text.replace("\r\n", "\n").replace("\r", "\n")
    store = composer.pastes
    if not store.should_collapse(body):
        return False
    row, _ = composer.cursor_location
    span = store.token_for(composer.document.get_line(row), body)
    if span is not None:
        composer.replace(
            body, (row, span[0]), (row, span[1]), maintain_selection_offset=False
        )
        return True
    composer.replace(
        store.add(body), *composer.selection, maintain_selection_offset=False
    )
    return True


def delete_paste_token(composer: Composer) -> bool:
    """Delete the whole paste token when the cursor sits right after it."""
    if not composer.selection.is_empty:
        return False
    row, column = composer.cursor_location
    span = composer.pastes.token_ending_at(composer.document.get_line(row), column)
    if span is None:
        return False
    composer.replace(
        "", (row, span[0]), (row, span[1]), maintain_selection_offset=False
    )
    return True


def insert_dictation(composer: Composer, text: str) -> tuple[Location, Location]:
    """Insert dictated text as one undo step and return the range it occupies."""
    start, end = sorted(composer.selection)
    before = composer.document.get_line(start[0])[: start[1]][-1:]
    after = composer.document.get_line(end[0])[end[1] :][:1]
    lead = (
        " "
        if text and before and all(map(_is_latin_word_char, (before, text[0])))
        else ""
    )
    trail = (
        " "
        if text and after and all(map(_is_latin_word_char, (text[-1], after)))
        else ""
    )
    composer.history.checkpoint()
    composer.replace(
        f"{lead}{text}{trail}", start, end, maintain_selection_offset=False
    )
    composer.history.checkpoint()
    text_start = (start[0], start[1] + len(lead))
    return text_start, _advance(text_start, text)


def replace_dictation(
    composer: Composer, start: Location, end: Location, expected: str, text: str
) -> bool:
    """Swap an untouched dictated range for ``text`` as its own undo step."""
    if composer.get_text_range(start, end) != expected:
        return False
    composer.history.checkpoint()
    composer.replace(text, start, end, maintain_selection_offset=True)
    composer.history.checkpoint()
    return True


def append_dictation(composer: Composer, text: str) -> None:
    """Add ``text`` as a paragraph after the draft, as its own undo step."""
    end = composer.document.end
    composer.history.checkpoint()
    lead = "\n\n" if composer.text.strip() else ""
    composer.replace(f"{lead}{text}", end, end, maintain_selection_offset=True)
    composer.history.checkpoint()


def has_open_overlay(composer: Composer) -> bool:
    """Whether a modal, picker, or prompt is open over the composer."""
    try:
        app = composer.app
    except RuntimeError:
        return False
    stack = getattr(app, "screen_stack", None)
    if isinstance(stack, list) and len(stack) > 1 and app.screen is not stack[0]:
        return True
    for selector in ("#dock-picker", "#approval-panel", "#file-complete"):
        try:
            overlay = app.query_one(selector)
        except NoMatches:
            continue
        if getattr(overlay, "is_open", False) or (
            isinstance(overlay, FileMentionAutocomplete) and overlay.display
        ):
            return True
    query = getattr(app, "query", None)
    return bool(query(InlineRadioSelect)) if callable(query) else False


__all__ = [
    "SHELL_PREFIXES",
    "Location",
    "append_dictation",
    "delete_paste_token",
    "has_open_overlay",
    "insert_dictation",
    "newline_from_backslash",
    "paste_text",
    "replace_dictation",
]

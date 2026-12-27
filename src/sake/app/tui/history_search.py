"""Ctrl+R: search earlier prompts from this workspace and recall one."""

from __future__ import annotations

import asyncio
from collections.abc import Iterable
from typing import Any

from textual.css.query import NoMatches

from sake.app.commands.picker import PickerOption, PickerRequest
from sake.app.tui.input_history import auto_nudge_ids, history_entries
from sake.app.tui.turn_state import first_line_summary
from sake.app.tui.widgets import Composer

_MAX_SESSIONS = 30
_MAX_PROMPTS = 300
_LABEL_COLS = 90


def _tape_prompts(tape: Any) -> list[str]:
    lineage = tape.lineage()
    entries = getattr(tape, "entries", lineage)
    return history_entries(lineage, auto_nudge_ids(entries, {e.id for e in lineage}))


def _dedupe(prompts: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(prompts))[:_MAX_PROMPTS]


def _saved_prompts(store: Any, current_id: str) -> list[str]:
    prompts: list[str] = []
    for meta in store.list()[:_MAX_SESSIONS]:
        if meta.id == current_id:
            continue
        try:
            tape = store.load(meta.id).tape
        except (OSError, ValueError):
            continue
        prompts.extend(reversed(_tape_prompts(tape)))
    return prompts


async def search_history(app: Any) -> None:
    """Pick an earlier prompt, newest first, and load it into the composer."""
    runtime = getattr(app, "runtime", None)
    try:
        composer = app.query_one("#prompt-input", Composer)
    except NoMatches:
        return
    if runtime is None:
        return
    prompts = list(reversed(composer.recallable_prompts(runtime)))
    store = getattr(runtime, "store", None)
    if store is not None:
        prompts += await asyncio.to_thread(
            _saved_prompts, store, runtime.record.meta.id
        )
    prompts = _dedupe(prompts)
    if not prompts:
        app.notify("No earlier prompts in this workspace.")
        return
    chosen = await app.app.pick(
        PickerRequest(
            prompt="Search earlier prompts",
            options=[
                PickerOption(
                    label=first_line_summary(prompt, _LABEL_COLS), value=str(index)
                )
                for index, prompt in enumerate(prompts)
            ],
            searchable=True,
            footer_hint="Enter use · Esc close",
        )
    )
    if chosen is not None:
        composer.load_prompt(prompts[int(chosen)])


__all__ = ["search_history"]

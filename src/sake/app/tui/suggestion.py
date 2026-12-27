"""TUI slot for advisory prompt suggestions."""

from __future__ import annotations

from contextlib import suppress
from typing import Any

from rich.cells import cell_len, chop_cells
from textual.css.query import NoMatches

from sake.agent.runtime.events import PromptSuggestion
from sake.host import HostRunStatus

_PROMPT_SUGGESTION_NOTICE = (
    "Prompt suggestions use your fast model — "
    "set prompt_suggestions=false in ~/.sake/settings.json to disable."
)


def sanitize_suggestion(raw: str, max_cells: int = 120) -> str:
    """Return a single-line, cell-bounded prompt suggestion or ``""``."""
    if not raw or max_cells <= 0:
        return ""
    line = ""
    for candidate in raw.splitlines():
        stripped = candidate.strip()
        if stripped:
            line = stripped
            break
    if not line:
        return ""
    while len(line) >= 2 and line[0] == line[-1] and line[0] in ('"', "'"):
        line = line[1:-1].strip()
    if not line or line.startswith("/"):
        return ""
    if cell_len(line) > max_cells:
        lines = chop_cells(line, max_cells)
        line = lines[0].rstrip() if lines else ""
    if not line or line.startswith("/"):
        return ""
    return line


async def on_prompt_suggestion(app: Any, event: PromptSuggestion) -> None:
    """Apply an advisory suggestion to the composer when all five guards hold."""
    rt = getattr(app, "runtime", None)
    meta = getattr(getattr(rt, "record", None), "meta", None)
    active_id = getattr(app, "active_session_id", None)
    if (
        rt is None
        or not event.session_id
        or event.session_id != active_id
        or event.session_id != getattr(meta, "id", None)
    ):
        return

    anchor = PromptSuggestion.anchor_of(getattr(rt.record, "tape", None))
    if anchor is None or event.anchor != anchor:
        return

    transcript = getattr(app, "_transcript", None)
    sm = getattr(transcript, "state_machine", None)
    host = getattr(app, "host", None)
    turn_active = getattr(getattr(sm, "state", None), "value", None) not in (
        "idle",
        "done",
    ) or (
        host is not None
        and host.snapshot(event.session_id).status is HostRunStatus.RUNNING
    )
    if turn_active:
        # loop.finish can emit PromptSuggestion before post-loop tape/memory
        # flushes and host completion finish; hold once for teardown re-check.
        if getattr(app, "_prompt_suggestion_defer_depth", 0) > 0:
            app._deferred_prompt_suggestion = event
        return

    dock: Any = None
    with suppress(NoMatches, AttributeError):
        dock = app._dock()
    if dock is None:
        return
    composer = getattr(dock, "composer", None)
    attach_bar = getattr(dock, "attachment_bar", None)
    if (
        composer is None
        or composer.text
        or composer.input_history_browsing
        or (attach_bar is not None and attach_bar.has_attachments())
    ):
        return
    if (
        getattr(getattr(dock, "slash_complete", None), "display", False)
        or getattr(getattr(dock, "file_complete", None), "display", False)
        or getattr(getattr(dock, "dock_picker", None), "is_open", False)
        or getattr(getattr(dock, "approval_panel", None), "is_open", False)
    ):
        return

    cleaned = sanitize_suggestion(event.text)
    if not cleaned:
        return
    composer.suggestion = cleaned
    host_app = getattr(app, "app", None) or app
    if not getattr(host_app, "_notified_prompt_suggestion", False):
        host_app._notified_prompt_suggestion = True
        notify = getattr(host_app, "notify", None)
        if callable(notify):
            notify(_PROMPT_SUGGESTION_NOTICE)

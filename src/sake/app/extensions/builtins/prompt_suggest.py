"""Built-in extension: predictive next-prompt ghost text via ``side_query``."""

from __future__ import annotations

from typing import Any

from sake import config
from sake.agent.runtime.events import PromptSuggestion, RuntimeEvent
from sake.agent.runtime.surface import AUTO_INJECTED_SOURCES, injected_user_sources
from sake.agent.runtime.tape import TapeEntryKind
from sake.app.extensions.models import ExtensionAPI

_TASK_KEY = "suggest"
_USER_MAX_CHARS = 1500
_ASSISTANT_TAIL_CHARS = 2000
_PROMPT_TEMPLATE = (
    "Predict the user's single most likely next message in 12 words or fewer.\n"
    "Use the same language as the user, write an imperative or direct request, "
    "with no quotes or explanation.\n"
    "If there is no clear next step, reply with exactly: NONE\n\n"
    "User:\n{user_text}\n\n"
    "Assistant:\n{assistant_text}"
)


_QUOTE_CHARS = "\"'`“”\u2018\u2019"


def clean_suggestion(raw: str | None) -> str | None:
    """Normalize a raw suggestion into one clean line, or ``None`` if unusable."""
    if raw is None:
        return None
    for raw_line in raw.splitlines():
        line = raw_line.strip().strip(_QUOTE_CHARS).strip()
        if not line:
            continue
        if line.upper() == "NONE" or line.startswith("/"):
            return None
        return line
    return None


def _build_prompt(tape: Any) -> str | None:
    lineage = tape.lineage() if tape is not None else []
    if not lineage:
        return None
    raw_entries = getattr(tape, "entries", lineage)
    injected = injected_user_sources(raw_entries, {entry.id for entry in lineage})

    user_idx: int | None = None
    user_text = ""
    for idx in range(len(lineage) - 1, -1, -1):
        entry = lineage[idx]
        if (
            entry.kind_value != TapeEntryKind.USER
            or injected.get(entry.id) in AUTO_INJECTED_SOURCES
        ):
            continue
        content = entry.payload.get("content")
        if isinstance(content, str) and content.strip():
            user_idx = idx
            user_text = content.strip()[:_USER_MAX_CHARS]
            break

    if user_idx is None:
        return None

    assistant_text = ""
    for idx in range(len(lineage) - 1, user_idx, -1):
        entry = lineage[idx]
        if entry.kind_value != TapeEntryKind.ASSISTANT:
            continue
        message = entry.payload.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, str) and content.strip():
            assistant_text = content.strip()[-_ASSISTANT_TAIL_CHARS:]
            break

    if not assistant_text:
        return None
    return _PROMPT_TEMPLATE.format(user_text=user_text, assistant_text=assistant_text)


def setup(api: ExtensionAPI) -> None:
    """Register next-prompt prediction on completed runs when enabled."""
    mode = config.effective_prefs(api.context.workspace).prompt_suggestions
    if mode is False:
        return
    fallback = mode is True
    ctx = api.context

    def on_event(ev: RuntimeEvent) -> None:
        if ev.type == "loop.start":
            ctx.cancel(_TASK_KEY)
            return
        if ev.type != "loop.finish" or ev.data.get("status") != "completed":
            return
        if not ctx.has_listener(PromptSuggestion):
            return
        if (rt := ctx.runtime) is None:
            return
        tape = rt.record.tape
        if (anchor := PromptSuggestion.anchor_of(tape)) is None:
            return
        if (prompt := _build_prompt(tape)) is None:
            return
        if (sid := ctx.session_id) is None:
            return
        ctx.spawn(_TASK_KEY, _run(prompt, anchor, sid))

    async def _run(prompt: str, anchor: int, sid: str) -> None:
        raw = await ctx.side_query(
            prompt, allow_default_fallback=fallback, caller="prompt_suggest"
        )
        if (text := clean_suggestion(raw)) is not None:
            await ctx.emit(PromptSuggestion(sid, anchor, text))

    api.on(RuntimeEvent, on_event)

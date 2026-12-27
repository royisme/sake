"""Mode-specific system prompts for LLM compaction."""

from __future__ import annotations

from sake.agent.runtime.types import CompactMode

_PROMPTS: dict[CompactMode, str] = {
    "sake": (
        "You compress prior conversation history. Produce a concise summary that "
        "preserves decisions made, facts established, file paths, open tasks, "
        "and any sN context-mode source IDs verbatim. Omit pleasantries. "
        "Output only the summary."
    ),
    "codex": (
        "You are performing a context checkpoint. Write a handoff summary for another "
        "model that will resume this task with only your summary and the user's own "
        "messages. Include: progress so far and key decisions made; important context, "
        "constraints, and user preferences; what remains, as clear next steps; and any "
        "critical data, file paths, commands, or references needed to continue. Be "
        "concise and structured. Output only the summary."
    ),
    "claude": (
        "Summarize this conversation so that work can continue without the original "
        'messages. Use these sections, and write "None" for one that does not apply: '
        "1. Request and intent: everything the user asked for, including later "
        "corrections. 2. Key technical concepts. 3. Files and code: each file read "
        "or changed, why it matters, and essential snippets. 4. Errors and fixes, with "
        "any user feedback. 5. Problem solving: solved and ongoing. 6. User messages: "
        "every user message that is not a tool result, in order. 7. Pending tasks. "
        "8. Current work: exactly what was in progress, with file names. 9. Next step, "
        "only if it follows directly from the latest request, quoting that request. "
        "Output only the summary."
    ),
}


def compaction_prompt(mode: CompactMode, focus: str = "") -> str:
    """Return the compaction system prompt for ``mode`` with optional ``focus``."""
    base = _PROMPTS[mode]
    stripped = focus.strip()
    if stripped:
        return f"{base}\n\nFocus requested by the user: {stripped}"
    return base


__all__ = ["compaction_prompt"]

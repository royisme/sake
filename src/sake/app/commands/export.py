"""``/export`` — render the provider-visible transcript as markdown.

Pure presentation: iterates ``provider_entries()`` (the model's view — respects
compaction boundaries) and formats each by kind. Lives here rather than in the
router so the dispatcher stays dispatch-only, matching the
``context``/``goal``/``task``/``subagent`` command modules.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sake.agent.runtime import TapeEntryKind

if TYPE_CHECKING:
    from sake.agent.harness import AgentSession


def export_markdown(runtime: AgentSession) -> str:
    """Render the provider-visible transcript as markdown.

    Returned as a string so the user can copy it; commands stay
    side-effect-free (no file write).
    """
    lines: list[str] = []
    for entry in runtime.session.tape.provider_entries():
        kind = entry.kind
        if kind == TapeEntryKind.USER:
            lines.append(f"**User:** {entry.payload.get('content', '')}")
        elif kind == TapeEntryKind.ASSISTANT:
            msg = entry.payload.get("message", {})
            content = ""
            if isinstance(msg, dict):
                content = str(msg.get("content") or "")
            lines.append(
                f"**Assistant:**\n\n{content}"
                if content
                else "**Assistant:** (no text)"
            )
        elif kind == TapeEntryKind.TOOL_RESULT:
            name = entry.payload.get("tool_name", "tool")
            body = str(entry.payload.get("content", ""))
            lines.append(f"**Tool[{name}]:**\n```\n{body}\n```")
        elif kind == TapeEntryKind.COMPACTION:
            lines.append(
                "<details>\n"
                "<summary>Compaction summary</summary>\n\n"
                f"{entry.payload.get('content', '')}\n"
                "</details>"
            )
        lines.append("")  # blank line between entries
    return "\n".join(lines).strip() or "(empty transcript)"

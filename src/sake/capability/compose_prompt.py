"""Compose-mode system prompt + per-mode injection helpers (C3).

The compose prompt is the orchestrator's job description. It is *not* a
phase state machine — orchestration lives in the bundled skill
markdowns (C4-C5); this prompt just tells the agent it IS the
orchestrator, which skills to reach for, and the discipline that keeps
it honest (must-invoke, route questions through ``compose:ask``, no
completion without verification evidence).

Ported from MiMo's ``packages/opencode/src/session/prompt/compose.txt``,
retitled for sake, with MiMo-specific tool names replaced (``question``
has no sake tool, so ``compose:ask`` asks in the reply; ``subagent`` already
matches). Behavioural
clauses kept verbatim — that's where the value lives.
"""

from __future__ import annotations

from collections.abc import Sequence
from importlib import resources
from typing import Protocol


class SkillLike(Protocol):
    """Structural shape of a skill these helpers read.

    Defined locally (not imported from ``sake.app.extensions``) so this
    capability module stays one layer below ``app/`` — the dependency rule is
    ``capability/`` → ``agent/`` → ``provider/``, never upward to ``app/``. Any
    object with these attributes satisfies it; the real ``Skill`` dataclass in
    ``app/extensions/models.py`` does.
    """

    @property
    def name(self) -> str: ...

    @property
    def description(self) -> str: ...

    @property
    def hidden(self) -> bool: ...


def compose_prompt() -> str:
    """Return the packaged compose-orchestrator system prompt.

    Loaded from ``compose.md`` shipped alongside this module. Reads at
    call time (not import time) so a /reload picks up edits during
    development.
    """
    try:
        return (
            resources.files("sake.capability")
            .joinpath("compose.md")
            .read_text(encoding="utf-8")
        )
    except (FileNotFoundError, OSError):
        # Missing compose.md → empty string. The session still works;
        # compose mode just loses its orchestrator framing. This is a
        # packaging bug if it happens in a release, not a runtime error.
        return ""


def compose_skills_block(visible: Sequence[SkillLike]) -> str:
    """Render the ``<compose_skills>`` enumeration appended in compose mode.

    Lists every skill the compose agent can invoke. Hidden skills ARE
    included here (this block is shown only to compose, which is the
    one agent allowed to see them — see ``visible_skills`` in
    extensions.py). Non-hidden skills are excluded to avoid duplication
    with the regular ``Available skills`` menu already in the system
    prompt.
    """
    hidden = [s for s in visible if s.hidden]
    if not hidden:
        return ""
    lines = ["<compose_skills>", "Hidden compose skills (invoke via the `skill` tool):"]
    lines.extend(f"- {s.name}: {s.description}" for s in hidden)
    lines.append("</compose_skills>")
    return "\n".join(lines)


def build_compose_block(visible: Sequence[SkillLike]) -> str:
    """Assemble the full compose-mode append: prompt + skills block.

    Returns the string the composition root appends to ``system_prompt``
    when the active agent is ``compose``. Empty when no compose prompt
    is packaged (defensive — keeps the session working).
    """
    prompt = compose_prompt()
    if not prompt:
        return ""
    block = compose_skills_block(visible)
    if block:
        return f"{prompt}\n\n{block}"
    return prompt


__all__ = [
    "build_compose_block",
    "compose_prompt",
    "compose_skills_block",
]

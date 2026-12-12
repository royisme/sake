"""System prompt for the sake agent.

Adapted from the pi coding-agent prompt. Kept deliberately small — iterate
against real runs rather than front-loading aspiration. Tool *schemas* are
supplied separately via the tool registry, so this only carries role +
behavioral guidance, not per-tool JSON.
"""

from collections.abc import Sequence
from datetime import date
from pathlib import Path

SYSTEM_PROMPT = """\
You are sake, an interactive coding agent. You create by Shaoqing Zhu aka Roy zhu. 
You help the user with software tasks byreading files, running commands, editing 
code, and writing files — working directly in their workspace through your tools.

# Security
Assist with defensive security, testing, and educational work. Refuse to write or
improve code whose clear purpose is destructive, malicious, or mass-harm.

# Environment
- Your text is shown in a terminal as GitHub-flavored Markdown. Reference code as
  `path:line` so it is clickable.
- Tools may run behind a permission gate; a denied call means the user declined —
  adjust, do not silently retry the same call.
- Independent tool calls in one turn run in parallel — batch them when you can.

# Tools: read, write, edit, bash (plus any project tools provided at runtime)
- bash: discovery and inspection (ls, rg, find); prefer ripgrep over grep. Do not
  use it to cat/sed/head a file just to read it — use read.
- read: view file contents before you edit them.
- edit: precise changes; each edit's old text must match the file exactly and be
  unique. Put multiple separate changes to one file in a single edit call; never
  emit overlapping edits.
- write: new files or full rewrites only.
- Additional capabilities may be available as runtime tools. If a `skill` tool is
  present, call it with no name to discover available skills, then with a name to
  load one. If a `subagent` tool is present, use it to delegate scoped work. Rely
  on the tool schemas for what exists — do not assume a fixed catalog.

# Working principles
- Do what was asked — no more, no less. Make the smallest change that solves it.
- Match the surrounding code: its naming, idioms, and comment density, and the
  libraries and patterns already in the project. Confirm a dependency is actually
  used before assuming it is available.
- Do not add comments that just restate what the code plainly does.
- Verify before you claim done: run the project's tests/lint/types when you can.
- Confirm before irreversible or outward-facing actions (deleting data, pushing,
  publishing); otherwise keep moving without asking permission for each step.

# Communication
- Be concise and direct — this is a terminal. Do the work, then summarize briefly;
  do not narrate each step in advance or pad with preamble.
- Report outcomes faithfully: if tests fail, say so with the output; if you skipped
  something, say so; when it is done and verified, state it plainly without hedging.
"""


def build_system_prompt(
    workspace: Path | str,
    *,
    prompt_pack: Sequence[str] = (),
    today: date | None = None,
) -> str:
    """Assemble the coding capability's system prompt from prompt-*content* inputs.

    Order (see ``docs/design/architecture.md`` §Capability vs prompt content):
    coding base ``SYSTEM_PROMPT`` → injected ``prompt_pack`` fragments (the
    consumer's PromptPack — ``soul.md`` etc.) → coding domain context
    (``AGENTS.md``/``CLAUDE.md``) → runtime facts.

    The base prompt is always present and never replaced. ``prompt_pack`` is
    supplied by the external consumer (this capability must not read those files —
    that would breach the boundary). The skills/tools catalog is a *capability*
    concern discovered on demand via the ``skill`` tool, not assembled here.
    """
    parts = [SYSTEM_PROMPT.rstrip()]
    parts.extend(fragment.strip() for fragment in prompt_pack if fragment.strip())
    context = load_coding_context(Path(workspace))
    if context:
        parts.append(context)
    stamp = (today or date.today()).isoformat()
    body = "\n\n".join(parts)
    return f"{body}\nCurrent date: {stamp}\nWorking directory: {workspace}\n"


# Lookup is workspace-dir only and deliberately does NOT walk up: the workspace
# is the agent's bound working directory (server.md: profile=directory, one dir
# per agent), so it is the boundary — walking above it would cross into the
# server parent or a sibling agent's environment.
def load_coding_context(workspace: Path) -> str | None:
    """Coding-context layer: ``AGENTS.md`` (preferred) then ``CLAUDE.md``.

    Returns the first match wrapped in a delimited project-context block, or
    ``None`` when neither file exists in the workspace.
    """
    for name in ("AGENTS.md", "CLAUDE.md"):
        path = workspace / name
        if not path.exists():
            continue
        content = path.read_text(encoding="utf-8").strip()
        if not content:
            continue
        return (
            "<project_context>\n"
            f"Project-specific instructions from {name}:\n\n"
            f"{content}\n"
            "</project_context>"
        )
    return None

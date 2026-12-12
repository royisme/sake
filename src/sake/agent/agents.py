"""Named agent definitions (Claude-Code-style ``.md`` + frontmatter).

An *agent definition* is a named profile for an agent: which model it runs on,
which tools it may use, and an extra system-prompt fragment. Two modes:

- ``mode="subagent"`` (default): the agent is dispatched via the
  ``subagent`` tool from a primary agent. The orchestrator picks one via
  the tool's ``agent`` field; the definition supplies the model and a
  tool allowlist.
- ``mode="primary"`` (C1): the agent owns the main ``AgentSession``,
  with the full tool surface. Compose mode (C3+) is the first primary
  agent. Primary agents are NOT dispatchable via the ``subagent`` tool —
  the dispatcher refuses, since recursion-into-primary corrupts the
  orchestration shape.

Definitions are files — built-ins shipped here, overridable by
``<workspace>/.sake/agents/*.md`` (project) and ``~/.sake/agents/*.md`` (user).
Frontmatter is intentionally tiny (no YAML dep): ``key: value`` scalars plus an
inline ``tools: [a, b]`` list. See ``docs/design/subagent-system.md``.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

log = logging.getLogger(__name__)

AgentMode = Literal["primary", "subagent"]
ContextProjection = Literal["fresh", "forked", "partial"]


@dataclass(frozen=True)
class AgentDef:
    """One named agent profile."""

    name: str
    description: str
    # Which loop owns this agent. ``"subagent"`` (default) → dispatched
    # via the ``subagent`` tool. ``"primary"`` → drives the main
    # session (compose mode etc.); cannot be dispatched as a sub-agent.
    mode: AgentMode = "subagent"
    # Model spec passed to ``AgentSession._resolve_subagent_runtime``:
    # ``None``/"inherit" | "<id>" | "<shortcut>" | "<profile>@<model>".
    model: str | None = None
    # Tool allowlist (names). ``None`` ⇒ inherit the full sub-agent registry.
    tools: tuple[str, ...] | None = None
    # Appended to the sub-agent's system prompt.
    prompt: str = ""
    # Disabled agents are excluded from the subagent tool's enum and roster
    # but remain accessible via ``AgentRegistry.get`` and ``all_definitions``.
    enabled: bool = True
    # How much parent context the sub-agent's tape is seeded with.
    # "partial" = today's 4-turn tail preamble (default, zero behaviour change);
    # "fresh" = no preamble (task only — best for independent search agents);
    # "forked" = full visible transcript slice (best for reviewer/advisor roles).
    context: ContextProjection = "partial"


# Built-in agents. Always present; a file of the same name overrides one.
_BUILTINS: tuple[AgentDef, ...] = (
    AgentDef(
        name="explore",
        description=(
            "Prompt-constrained codebase search and comprehension. Dispatch "
            "'find where X is', 'list all Y', and 'summarise file Z' sweeps here."
        ),
        # References the FAST role slot: the user assigns the model (e.g. a
        # cheaper/faster one) via /roles; unassigned → falls back to DEFAULT,
        # which is identical to the prior `inherit` behaviour.
        model="fast",
        tools=("read", "bash"),
        prompt=(
            "You are an exploration agent. Use read and shell commands such as "
            "rg, find, ls, cat, and sed only to inspect and summarize. Never "
            "modify files, install packages, format code, delete data, or change "
            "git state. Return the answer, not a file dump."
        ),
        # Search agents are polluted by parent chatter; give them a clean slate.
        context="fresh",
    ),
    AgentDef(
        name="general",
        description=(
            "General-purpose sub-agent: full tool set, inherits the parent "
            "model. Use for self-contained multi-step sub-tasks."
        ),
        model=None,
        tools=None,
        prompt="",
    ),
)

_AGENT_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")


def _parse_scalar(value: str) -> str | list[str]:
    """Parse a frontmatter value: inline ``[a, b]`` list or a quoted scalar."""
    value = value.strip()
    if value.startswith("[") and value.endswith("]"):
        inner = value[1:-1].strip()
        if not inner:
            return []
        return [item.strip().strip("\"'") for item in inner.split(",") if item.strip()]
    # Unescape \" -> " to invert write_agent_def (which escapes " -> \" inside
    # the quoted description). Backslashes are NOT unescaped: the writer never
    # escapes them, so doing so here would introduce the reverse asymmetry.
    return value.strip("\"'").replace('\\"', '"')


def _split_frontmatter(text: str) -> tuple[dict[str, str | list[str]], str]:
    """Split a ``---``-delimited frontmatter block from the markdown body."""
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, text
    fm: dict[str, str | list[str]] = {}
    i = 1
    while i < len(lines) and lines[i].strip() != "---":
        if ":" in lines[i]:
            key, _, val = lines[i].partition(":")
            fm[key.strip()] = _parse_scalar(val)
        i += 1
    body = "\n".join(lines[i + 1 :]) if i < len(lines) else ""
    return fm, body


def _parse_agent_file(path: Path) -> AgentDef:
    """Load one ``<name>.md`` agent definition (name defaults to the filename)."""
    fm, body = _split_frontmatter(path.read_text(encoding="utf-8"))
    name = fm.get("name") or path.stem
    name = _validate_agent_name(str(name))
    tools = fm.get("tools")
    model = fm.get("model")
    # Parse mode: "primary"/"subagent" (case-insensitive). Unknown values
    # warn and fall back to "subagent" (the safe default — never auto-
    # promotes a typo to a primary agent).
    mode_raw = fm.get("mode")
    mode: AgentMode = "subagent"
    if isinstance(mode_raw, str):
        normalised = mode_raw.strip().lower()
        if normalised == "primary":
            mode = "primary"
        elif normalised in ("", "subagent"):
            mode = "subagent"
        else:
            log.warning(
                "agent file %s has unknown mode %r; falling back to 'subagent'",
                path,
                mode_raw,
            )
    # Parse enabled: "false"/"no"/"0" (case-insensitive) → False; everything
    # else (including absent) → True.
    enabled_raw = fm.get("enabled")
    if isinstance(enabled_raw, str) and enabled_raw.lower() in ("false", "no", "0"):
        enabled = False
    else:
        enabled = True
    # Parse context: "fresh"/"forked"/"partial" (case-insensitive). Unknown
    # values warn and fall back to "partial" (the safe default — identical to
    # today's hardcoded behaviour).
    context_raw = fm.get("context")
    context: ContextProjection = "partial"
    if isinstance(context_raw, str):
        normalised_ctx = context_raw.strip().lower()
        if normalised_ctx in ("fresh", "forked", "partial"):
            context = normalised_ctx  # type: ignore[assignment]
        elif normalised_ctx != "":
            log.warning(
                "agent file %s has unknown context %r; falling back to 'partial'",
                path,
                context_raw,
            )
    return AgentDef(
        name=name,
        description=str(fm.get("description", "")),
        mode=mode,
        model=str(model) if model else None,
        tools=tuple(tools) if isinstance(tools, list) else None,
        prompt=body.strip(),
        enabled=enabled,
        context=context,
    )


class AgentRegistry:
    """Named agent definitions: built-ins plus overrides loaded from dirs."""

    def __init__(self, agents: list[AgentDef]) -> None:
        self._agents: dict[str, AgentDef] = {a.name: a for a in agents}

    def get(self, name: str | None) -> AgentDef | None:
        """Return the definition regardless of enabled state, or None."""
        return self._agents.get(name) if name else None

    def get_enabled(self, name: str | None) -> AgentDef | None:
        """Return the definition only when it exists and is enabled."""
        defn = self.get(name)
        if defn is None or not defn.enabled:
            return None
        return defn

    def names(self) -> list[str]:
        """Return names of ENABLED agents only (feeds the subagent tool enum)."""
        return [name for name, defn in self._agents.items() if defn.enabled]

    def definitions(self) -> list[AgentDef]:
        """Return ENABLED agent definitions only (feeds the subagent tool roster)."""
        return [defn for defn in self._agents.values() if defn.enabled]

    def all_definitions(self) -> list[AgentDef]:
        """Return ALL agent definitions, enabled or not (for the management command)."""
        return list(self._agents.values())

    @classmethod
    def load(cls, *dirs: Path) -> AgentRegistry:
        """Built-ins first, then ``*.md`` from each dir in order (later wins).

        Pass ``(user_dir, project_dir)`` so project definitions override user
        ones, and either overrides a same-named built-in.
        """
        agents: dict[str, AgentDef] = {a.name: a for a in _BUILTINS}
        for directory in dirs:
            if not directory.is_dir():
                continue
            for path in sorted(directory.glob("*.md")):
                try:
                    defn = _parse_agent_file(path)
                except ValueError as exc:
                    log.warning("skipping invalid agent file %s: %s", path, exc)
                    continue
                agents[defn.name] = defn
        return cls(list(agents.values()))


def _validate_agent_name(name: str) -> str:
    """Validate the public agent name used in schema enums and filenames."""
    if not _AGENT_NAME_RE.fullmatch(name):
        msg = (
            f"invalid agent name {name!r}; use letters, digits, underscores, "
            "or hyphens, starting with a letter or digit"
        )
        raise ValueError(msg)
    return name


def write_agent_def(directory: Path, defn: AgentDef) -> Path:
    """Write ``<directory>/<defn.name>.md`` with frontmatter + body.

    Frontmatter lines written:
    - ``name:`` and ``description:`` (always; description wrapped in double quotes)
    - ``mode: primary`` only when ``defn.mode != "subagent"`` (default omitted)
    - ``model: <spec>`` only when ``defn.model`` is not None
    - ``tools: [a, b]`` when ``defn.tools`` is not None (empty means no tools)
    - ``enabled: false`` only when ``defn.enabled is False``
    - ``context: <value>`` only when ``defn.context != "partial"`` (default omitted)

    Body is ``defn.prompt`` (appended after the closing ``---``).

    The file round-trips through ``_parse_agent_file`` — functional fields
    (name/description/mode/model/tools/enabled/prompt) are preserved. Non-
    functional extras (comments, unimplemented keys) in a hand-written file
    are NOT preserved on rewrite; only the above fields survive.

    # ponytail: non-functional extras (comments, unimplemented keys) in a
    # hand-written file are not preserved on rewrite.
    """
    name = _validate_agent_name(defn.name)
    directory.mkdir(parents=True, exist_ok=True)
    lines: list[str] = ["---"]
    lines.append(f"name: {name}")
    # Wrap description in double quotes to preserve spaces and special chars.
    # Collapse newlines first: the frontmatter is line-oriented, so a literal
    # newline would corrupt the block (descriptions are single-line by contract).
    escaped_desc = defn.description.replace("\n", " ").replace('"', '\\"')
    lines.append(f'description: "{escaped_desc}"')
    if defn.mode != "subagent":
        lines.append(f"mode: {defn.mode}")
    if defn.model is not None:
        lines.append(f"model: {defn.model}")
    if defn.tools is not None:
        tools_list = ", ".join(defn.tools)
        lines.append(f"tools: [{tools_list}]")
    if defn.enabled is False:
        lines.append("enabled: false")
    if defn.context != "partial":
        lines.append(f"context: {defn.context}")
    lines.append("---")
    if defn.prompt:
        lines.append(defn.prompt)
    content = "\n".join(lines) + "\n"
    root = directory.resolve()
    out = (directory / f"{name}.md").resolve()
    out.relative_to(root)
    out.write_text(content, encoding="utf-8")
    return out


if __name__ == "__main__":  # pragma: no cover - runnable self-check
    import tempfile

    fm, body = _split_frontmatter(
        '---\nname: x\nmodel: cheap@gpt-4o-mini\ntools: [read, "bash"]\n'
        "---\nBody line.\n"
    )
    assert fm == {"name": "x", "model": "cheap@gpt-4o-mini", "tools": ["read", "bash"]}
    assert body.strip() == "Body line."
    reg = AgentRegistry.load()
    explore = reg.get("explore")
    general = reg.get("general")
    assert explore is not None and explore.tools == ("read", "bash")
    assert general is not None and general.tools is None
    assert reg.get("nope") is None
    # Round-trip test: write_agent_def → _parse_agent_file preserves all fields.
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        sample = AgentDef(
            name="roundtrip",
            description="A round-trip test agent",
            model="cheap@gpt-4o-mini",
            tools=("read", "bash"),
            prompt="Do stuff carefully.",
            enabled=False,
        )
        written = write_agent_def(tmp_dir, sample)
        reloaded = _parse_agent_file(written)
        assert reloaded.model == sample.model, f"{reloaded.model!r} != {sample.model!r}"
        assert reloaded.tools == sample.tools, f"{reloaded.tools!r} != {sample.tools!r}"
        assert reloaded.enabled == sample.enabled, (
            f"{reloaded.enabled!r} != {sample.enabled!r}"
        )
        assert reloaded.prompt == sample.prompt, (
            f"{reloaded.prompt!r} != {sample.prompt!r}"
        )
    print("ok")

"""Slash-template and skill discovery helpers."""

from pathlib import Path

from pydantic import BaseModel, Field

from sake.agent.tools import (
    ToolDefinition,
    ToolExecutionError,
    ToolOutput,
    ToolPermission,
    ToolSideEffect,
)
from sake.app.extensions.models import CommandTemplate, Skill


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        return value[1:-1]
    return value


def _parse_meta(block: str) -> dict[str, str]:
    meta: dict[str, str] = {}
    key: str | None = None
    for line in block.splitlines():
        if not line.strip():
            continue
        if key is not None and line[0] in " \t":
            meta[key] = f"{meta[key]} {line.strip()}".strip()
            continue
        name, sep, value = line.partition(":")
        key = name.strip() if sep else None
        if key is not None:
            meta[key] = (
                "" if value.strip().startswith(("|", ">")) else _unquote(value.strip())
            )
    return meta


def parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    """Return (meta, body) for YAML-ish ``key: value`` frontmatter.

    Accepts quoted scalars, ``|`` / ``>`` block scalars and indented
    continuation lines (all folded to one line). A missing closing ``---``
    leaves the text untouched.
    """
    lines = text.split("\n")
    if not lines or lines[0].strip() != "---":
        return {}, text
    end = next(
        (i for i, line in enumerate(lines[1:], 1) if line.strip() == "---"), None
    )
    if end is None:
        return {}, text
    return _parse_meta("\n".join(lines[1:end])), "\n".join(lines[end + 1 :]).lstrip(
        "\n"
    )


def load_commands(root: Path) -> dict[str, CommandTemplate]:
    """Load ``<root>/<name>.md`` command templates; skip unreadable files."""
    commands: dict[str, CommandTemplate] = {}
    if not root.is_dir():
        return commands
    for path in sorted(root.glob("*.md")):
        try:
            meta, body = parse_frontmatter(path.read_text(encoding="utf-8"))
        except OSError:
            continue
        commands[path.stem] = CommandTemplate(
            name=path.stem,
            description=meta.get("description", ""),
            body=body.strip(),
        )
    return commands


def _is_true(raw: str | None) -> bool:
    return raw is not None and raw.lower() in ("true", "yes", "1")


def load_skills(root: Path) -> list[Skill]:
    """Load ``<root>/<name>/SKILL.md`` skills; skip dot-dirs and broken symlinks."""
    skills: list[Skill] = []
    if not root.is_dir():
        return skills
    for skill_dir in sorted(
        p for p in root.iterdir() if not p.name.startswith(".") and p.is_dir()
    ):
        manifest = skill_dir / "SKILL.md"
        if not manifest.is_file():
            continue
        try:
            meta, _ = parse_frontmatter(manifest.read_text(encoding="utf-8"))
        except OSError:
            continue
        skills.append(
            Skill(
                name=meta.get("name") or skill_dir.name,
                description=meta.get("description", ""),
                path=manifest,
                hidden=_is_true(meta.get("hidden")),
                disable_model_invocation=_is_true(
                    meta.get(
                        "disable-model-invocation", meta.get("disable_model_invocation")
                    )
                ),
            ),
        )
    return skills


def discover_skills(
    roots: list[Path],
    disabled: set[str],
    *,
    include_compose: bool = False,
) -> list[Skill]:
    """Merge skills across ``roots`` with later roots winning by name."""
    scan_roots: list[Path] = list(roots)
    if include_compose:
        from sake.capability.compose_extract import (
            compose_bundle_disabled,
            extract_compose_bundle,
        )

        if not compose_bundle_disabled():
            compose_root = extract_compose_bundle()
            scan_roots = [compose_root, *scan_roots]
    merged: dict[str, Skill] = {}
    for root in scan_roots:
        for skill in load_skills(root):
            merged[skill.name] = skill
    return [skill for skill in merged.values() if skill.name not in disabled]


_MENU_DESCRIPTION_CHARS = 120


def _compact_description(text: str) -> str:
    flat = " ".join(text.split())
    if len(flat) <= _MENU_DESCRIPTION_CHARS:
        return flat
    return flat[: _MENU_DESCRIPTION_CHARS - 1].rstrip() + "…"


def skills_menu(skills: list[Skill]) -> str:
    """Render the compact model-facing catalog, empty string if none.

    Skills with ``disable_model_invocation`` stay off the menu; they load only
    through an explicit ``/skill:<name>`` or ``skill`` tool call.
    """
    offered = [skill for skill in skills if not skill.disable_model_invocation]
    if not offered:
        return ""
    lines = ["Available skills (call `skill` with a name to load full instructions):"]
    lines.extend(
        f"- {skill.name}: {_compact_description(skill.description)}"
        for skill in offered
    )
    return "\n".join(lines)


def find_skill(skills: list[Skill], name: str) -> Skill | None:
    """Look up a skill by exact name, then case-insensitively."""
    for skill in skills:
        if skill.name == name:
            return skill
    folded = name.casefold()
    return next((skill for skill in skills if skill.name.casefold() == folded), None)


def _skill_open_tag(skill: Skill) -> str:
    return f'<skill name="{skill.name}" base_dir="{skill.path.parent.resolve()}">\n'


def format_skill_payload(skill: Skill, body: str) -> str:
    """Wrap a skill body with its name and resolved ``base_dir`` for the model."""
    return f"{_skill_open_tag(skill)}{body}\n</skill>"


def load_skill_prompt(skill: Skill, args: str = "") -> str:
    """Turn prompt for an explicit invocation: body (frontmatter stripped) + args."""
    _, body = parse_frontmatter(skill.path.read_text(encoding="utf-8"))
    prompt = format_skill_payload(skill, body.strip())
    return f"{prompt}\n\n{args.strip()}" if args.strip() else prompt


def visible_skills(all_skills: list[Skill], *, active_agent: str) -> list[Skill]:
    """Skills shown in the public menu for the active agent."""
    return [
        skill
        for skill in all_skills
        if not skill.hidden
        or (bool(active_agent) and skill.name.startswith(f"{active_agent}:"))
    ]


def loadable_skills(all_skills: list[Skill]) -> list[Skill]:
    """Skills the ``skill`` tool may load — all of them."""
    return list(all_skills)


_SKILL_PREVIEW_BYTES = 20_000


class _SkillInput(BaseModel):
    name: str = Field(
        default="",
        description="Skill to load. Omit to list available skills.",
    )
    offset: int = Field(
        default=0,
        ge=0,
        description="Byte offset to resume from when a large skill was paged.",
    )


def make_skill_tool(skills: list[Skill]) -> ToolDefinition:
    """Build the read-only ``skill`` tool over the resolved skill set."""
    by_name = {skill.name: skill for skill in skills}
    catalog = skills_menu(skills) or "(no skills available)"

    async def handler(args: BaseModel) -> ToolOutput:
        if not isinstance(args, _SkillInput):  # pragma: no cover - executor validates
            msg = "invalid skill arguments"
            raise ToolExecutionError(msg)
        if not args.name.strip():
            return ToolOutput(content=catalog)
        skill = by_name.get(args.name)
        if skill is None or not skill.path.is_file():
            msg = f"Unknown skill: {args.name}"
            raise ToolExecutionError(msg)
        encoded = skill.path.read_text(encoding="utf-8").encode("utf-8")
        full = len(encoded)
        if args.offset >= full and full > 0:
            return ToolOutput(content=f"[end of skill {args.name} ({full} bytes)]")
        end = min(args.offset + _SKILL_PREVIEW_BYTES, full)
        if end < full:
            while end > args.offset and (encoded[end] & 0xC0) == 0x80:
                end -= 1
        content = encoded[args.offset : end].decode("utf-8", errors="ignore")
        # Offsets are file-relative: first page opens the wrapper, last page closes it.
        if args.offset == 0:
            content = f"{_skill_open_tag(skill)}{content}"
        if end < full:
            content += (
                f"\n\n[skill {args.name} truncated to {end} of {full} bytes — "
                f"call skill again with offset={end} for the rest.]"
            )
        else:
            content += "\n</skill>"
        return ToolOutput(content=content)

    return ToolDefinition(
        name="skill",
        description=(
            "Discover and load skills. Call with no `name` to list available "
            "skills (name + description); call with a `name` to load that skill's "
            "instructions wrapped with its name and base_dir (resolve sibling "
            "references/ or scripts/ against it). Large skills load a window; call "
            "again with `offset` to page through the rest."
        ),
        input_model=_SkillInput,
        handler=handler,
        side_effect=ToolSideEffect.READ,
        permission=ToolPermission.READ_WORKSPACE,
    )

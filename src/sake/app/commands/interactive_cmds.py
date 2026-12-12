"""Interactive ``ChoicePicker`` helpers for ``/reasoning``, ``/rewind``, ``/skill``."""

from __future__ import annotations

from typing import TYPE_CHECKING

from sake import config
from sake.agent.runtime.tape import TapeEntryKind
from sake.app.commands.effects import SyncTranscriptEffect
from sake.app.commands.picker import PickerOption, PickerRequest
from sake.app.commands.types import CommandResult
from sake.app.extensions.skills import discover_skills
from sake.provider.types import ReasoningLevel

if TYPE_CHECKING:
    from sake.app.commands.router import SlashCommandRouter

_REWIND_USER_LIMIT = 20
_REWIND_PREVIEW_MAX = 60


async def handle_reasoning(
    router: SlashCommandRouter,
    args: list[str],
) -> CommandResult:
    """Show, interactively pick, or set the session reasoning level."""
    current = router.runtime.effective_reasoning()
    if not args:
        if router.picker is None:
            return CommandResult(f"Reasoning: {current.value}")
        chosen = await router.picker(
            PickerRequest(
                prompt="Select reasoning level",
                options=[
                    PickerOption(
                        label=f"{'●' if level == current else ' '} {level.value}",
                        value=level.value,
                    )
                    for level in ReasoningLevel
                ],
            )
        )
        if chosen is None:
            return CommandResult("")
        level = ReasoningLevel(chosen)
        if level == current:
            return CommandResult(f"Reasoning already set to {level.value}.")
        router.runtime.set_reasoning(level)
        return CommandResult(f"Reasoning set to {level.value} (applies next turn).")

    choice = args[0].lower()
    try:
        level = ReasoningLevel(choice)
    except ValueError:
        valid = ", ".join(lv.value for lv in ReasoningLevel)
        return CommandResult(f"Unknown reasoning level '{choice}'. Use: {valid}.")
    router.runtime.set_reasoning(level)
    return CommandResult(f"Reasoning set to {level.value} (applies next turn).")


def _preview_text(raw: object) -> str:
    text = " ".join(str(raw or "").split())
    if len(text) > _REWIND_PREVIEW_MAX:
        return text[: _REWIND_PREVIEW_MAX - 1] + "…"
    return text or "(image/empty)"


async def handle_rewind(router: SlashCommandRouter, args: list[str]) -> CommandResult:
    """Rewind active tape to an explicit target or via an interactive picker."""
    if not args:
        if router.picker is None:
            return CommandResult("Usage: /rewind <entry-id|label>")
        options = _rewind_options(router)
        if not options:
            return CommandResult("Nothing to rewind.")
        chosen = await router.picker(
            PickerRequest(
                prompt="Rewind to checkpoint or user turn",
                options=options,
                searchable=len(options) > 6,
            )
        )
        if chosen is None:
            return CommandResult("")
        target = int(chosen)
        router.runtime.record.tape.rewind(target, label=chosen)
        return CommandResult(
            f"Rewound to entry {target}",
            effect=SyncTranscriptEffect(),
        )

    target = router._resolve_rewind_target(args[0])
    if target is None:
        return CommandResult(f"Unknown checkpoint: {args[0]}")
    router.runtime.record.tape.rewind(target, label=args[0])
    return CommandResult(
        f"Rewound to entry {target}",
        effect=SyncTranscriptEffect(),
    )


def _rewind_options(router: SlashCommandRouter) -> list[PickerOption]:
    tape = router.runtime.session.tape
    lineage = tape.lineage()
    lineage_ids = {entry.id for entry in lineage}

    labels_by_target: dict[int, list[str]] = {}
    for entry in tape.entries:
        if entry.kind == TapeEntryKind.LABEL:
            name = entry.payload.get("name")
            tid = entry.payload.get("entry_id")
            if isinstance(name, str) and isinstance(tid, int) and tid in lineage_ids:
                labels_by_target.setdefault(tid, []).append(name)
        elif (
            entry.kind == TapeEntryKind.EVENT
            and entry.payload.get("type") == "checkpoint"
        ):
            data = entry.payload.get("data") or {}
            name = data.get("label")
            tid = data.get("entry_id")
            if isinstance(name, str) and isinstance(tid, int) and tid in lineage_ids:
                bucket = labels_by_target.setdefault(tid, [])
                if name not in bucket:
                    bucket.append(name)

    options: list[PickerOption] = []
    seen_targets: set[int] = set()

    for tid in sorted(labels_by_target, reverse=True):
        label_str = ", ".join(labels_by_target[tid])
        options.append(
            PickerOption(
                label=f"#{tid}  [checkpoint: {label_str}]",
                value=str(tid),
            )
        )
        seen_targets.add(tid)

    user_entries = [e for e in lineage if e.kind == TapeEntryKind.USER]
    for entry in reversed(user_entries[-_REWIND_USER_LIMIT:]):
        if entry.id in seen_targets:
            continue
        preview = _preview_text(entry.payload.get("content", ""))
        options.append(
            PickerOption(
                label=f"#{entry.id}  {preview}",
                value=str(entry.id),
            )
        )
        seen_targets.add(entry.id)

    return options


async def handle_skill(router: SlashCommandRouter, args: list[str]) -> CommandResult:
    """Enable/disable a skill directly or via interactive toggle picker."""
    if not args:
        if router.picker is None:
            return CommandResult("Usage: /skill <enable|disable> <name>")
        return await _interactive_skill_toggle(router)

    if len(args) != 2 or args[0] not in ("enable", "disable"):
        return CommandResult("Usage: /skill <enable|disable> <name>")
    return CommandResult(
        router.runtime.set_skill_enabled(args[1], enabled=args[0] == "enable"),
    )


async def _interactive_skill_toggle(router: SlashCommandRouter) -> CommandResult:
    assert router.picker is not None
    workspace = router.runtime.workspace
    global_prefs = config.load_prefs()
    project_prefs = config.load_project_prefs(workspace)
    merged_prefs = config.effective_prefs(workspace)
    global_disabled = set(global_prefs.disabled_skills)
    project_disabled = set(project_prefs.disabled_skills)

    all_skills = discover_skills(
        config.skill_roots(workspace, merged_prefs),
        disabled=set(),
        include_compose=True,
    )
    if not all_skills:
        return CommandResult("No skills discovered.")

    options: list[PickerOption] = []
    state_by_name: dict[str, str] = {}
    for skill in all_skills:
        if skill.name in global_disabled:
            badge = "[disabled globally]"
            state = "global_disabled"
        elif skill.name in project_disabled:
            badge = "[disabled]"
            state = "disabled"
        else:
            badge = "[enabled]"
            state = "enabled"
        state_by_name[skill.name] = state
        desc = f" — {skill.description}" if skill.description else ""
        options.append(
            PickerOption(
                label=f"{skill.name}  {badge}{desc}",
                value=skill.name,
            )
        )

    chosen = await router.picker(
        PickerRequest(
            prompt="Toggle a skill (enabled / disabled)",
            options=options,
            searchable=len(options) > 6,
        )
    )
    if chosen is None:
        return CommandResult("")

    state = state_by_name.get(chosen, "enabled")
    if state == "global_disabled":
        return CommandResult(
            f"Skill '{chosen}' is disabled globally in ~/.sake/settings.json; "
            "edit global settings to re-enable."
        )
    enable = state == "disabled"
    return CommandResult(router.runtime.set_skill_enabled(chosen, enabled=enable))

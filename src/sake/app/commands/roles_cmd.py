"""Handlers for the ``/roles`` slash command and the ``/models`` role action (A-P3).

Extracted from router.py to keep that module under its 450-line ceiling.
Wires the three-step slot → profile → model picker chain and persists the
assignment via :func:`sake.auth.select_role`.

Public API:
- :func:`handle_roles` — ``/roles`` slash-command handler (slot→profile→model).
- :func:`pick_model_action` — follow-up action picker used by ``/models`` after
  a model is chosen (Switch to it | Set as <SLOT>).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sake import auth, config
from sake.agent.harness import Choice, Question
from sake.app.commands.types import CommandResult
from sake.roles import ROLE_SLOTS

if TYPE_CHECKING:
    from sake.app.commands.router import SlashCommandRouter


async def pick_model_action(
    router: SlashCommandRouter,
    profile: str,
    chosen: str,
) -> CommandResult:
    """Follow-up action picker for ``/models``.

    Presents "Switch to it" (default/Esc) and "Set as <SLOT>" for each role
    slot.  Returns a :class:`CommandResult` for whichever action the user picks.
    """
    action_options = [Choice(label="Switch to it", value="__switch__")] + [
        Choice(label=f"Set as {slot.upper()}", value=f"role:{slot}")
        for slot in ROLE_SLOTS
    ]
    action = await router.ask_user(
        Question(
            prompt=f"Action for {profile}@{chosen}",
            options=action_options,
            allow_custom=False,
            searchable=False,
        )
    )
    if action.startswith("role:"):
        slot = action[5:]
        auth.select_role(slot, f"{profile}@{chosen}")
        return CommandResult(f"Set {slot} → {profile}@{chosen}")
    # Default: "__switch__" (also covers Esc / auto_deny which return options[0])
    if chosen == router.runtime.model:
        return CommandResult(f"{profile}@{chosen}")
    auth.select_model(profile, chosen)
    router.runtime.switch_provider(
        auth.current_client(),
        profile=profile,
        model=chosen,
    )
    return CommandResult(f"Switched to {profile}@{chosen}")


async def handle_roles(router: SlashCommandRouter, _args: list[str]) -> CommandResult:
    """Three-step picker: slot → profile → model.

    A leading cancel choice in every picker means Esc and headless auto_deny
    (which always return ``options[0].value``) no-op gracefully at each step.
    """
    current = config.effective_prefs(router.runtime.workspace).role_models
    slot_options = [Choice(label="(cancel)", value="__cancel__")] + [
        Choice(
            label=f"{slot.upper()} → {current.get(slot) or '(unset → default)'}",
            value=slot,
        )
        for slot in ROLE_SLOTS
    ]
    slot = await router.ask_user(
        Question(
            prompt="Choose role slot to assign",
            options=slot_options,
            allow_custom=False,
            searchable=False,
        )
    )
    if slot == "__cancel__":
        table = "\n".join(
            f"  {s.upper()}: {current.get(s) or '(unset)'}" for s in ROLE_SLOTS
        )
        return CommandResult(f"Role assignments:\n{table}")

    # Profile picker
    profiles = list(config.load_auth().profiles)
    profile_options = [
        Choice(label="(cancel)", value="__cancel__"),
        Choice(label="(unset → default)", value="__unset__"),
    ] + [Choice(label=p, value=p) for p in profiles]
    profile = await router.ask_user(
        Question(
            prompt=f"Choose profile for {slot.upper()} slot",
            options=profile_options,
            allow_custom=False,
            searchable=False,
        )
    )
    if profile == "__cancel__":
        return CommandResult(f"No change to {slot.upper()} slot.")
    if profile == "__unset__":
        auth.select_role(slot, None)
        return CommandResult(f"Cleared {slot.upper()} slot (will use default).")

    refreshed_count: int | None = None
    while True:
        models = await router._available_models(profile)
        model_options = [Choice(label="(cancel)", value="__cancel__")] + [
            Choice(label=m, value=m) for m in models
        ]
        if not models:
            model_options.append(
                Choice(
                    label=f"↻ Refresh models from provider ({profile})",
                    value="__refresh__",
                )
            )
        chosen = await router.ask_user(
            Question(
                prompt=f"Choose model for {slot.upper()} ({profile})",
                options=model_options,
                allow_custom=True,
                searchable=True,
            )
        )
        if chosen == "__cancel__":
            return CommandResult(f"No change to {slot.upper()} slot.")
        if chosen == "__refresh__":
            if refreshed_count is not None:
                return CommandResult(f"No change to {slot.upper()} slot.")
            try:
                fetched = await auth.refresh_models(profile)
            except Exception as exc:
                return CommandResult(
                    f"Refresh failed for {profile}: {exc}. "
                    f"Configure models with /provider models {profile} <m1,m2>."
                )
            if not fetched:
                return CommandResult(
                    f"Refreshed {profile}: 0 models. "
                    f"Set an allowlist with /provider models {profile} <m1,m2>."
                )
            refreshed_count = len(fetched)
            continue
        break

    auth.select_role(slot, f"{profile}@{chosen}")
    return CommandResult(f"Set {slot} → {profile}@{chosen}")

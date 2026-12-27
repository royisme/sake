"""Handler for ``/config``: one place to see, change and reset settings."""

from __future__ import annotations

import difflib
from typing import TYPE_CHECKING

from sake.app.commands.dispatch import COMMANDS
from sake.app.commands.picker import PickerOption, PickerRequest
from sake.app.commands.settings_catalog import (
    APPLIES_NOTE,
    BY_KEY,
    SETTINGS,
    Scope,
    Setting,
    lookup,
    store,
)
from sake.app.commands.types import CommandResult

if TYPE_CHECKING:
    from sake.app.commands.router import SlashCommandRouter

_USAGE = f"Usage: {COMMANDS['config'].signature}"
_RESET = "__reset__"


def _unknown(key: str) -> CommandResult:
    close = difflib.get_close_matches(key, BY_KEY, n=3)
    tail = f" Did you mean {', '.join(close)}?" if close else " Run /config list."
    return CommandResult(f"Unknown setting: {key}.{tail}")


def _list_text(router: SlashCommandRouter) -> str:
    width = max(len(setting.key) for setting in SETTINGS)
    lines = []
    for setting in SETTINGS:
        value, source = lookup(router.runtime.workspace, setting)
        tag = "" if source == "default" else f"  [{source}]"
        lines.append(f"  {setting.key:<{width}}  {value}{tag}")
    return "Settings:\n" + "\n".join(lines) + f"\n\n{_USAGE}"


def _save(
    router: SlashCommandRouter, setting: Setting, text: str | None, scope: Scope
) -> CommandResult:
    workspace = router.runtime.workspace
    try:
        store(workspace, setting, text, scope)
    except ValueError as exc:
        return CommandResult(f"{setting.key} not changed. {exc}")
    value, source = lookup(workspace, setting)
    message = f"{setting.key} = {value} ({source}). {APPLIES_NOTE[setting.applies]}"
    if scope == "global" and source.endswith("project"):
        message += " This project has its own value, which wins here."
    return CommandResult(message)


async def _browse(router: SlashCommandRouter) -> CommandResult:
    assert router.picker is not None
    workspace = router.runtime.workspace
    options = []
    for setting in SETTINGS:
        value, _source = lookup(workspace, setting)
        label = f"{setting.summary}: {value}  ({setting.key})"
        options.append(PickerOption(label=label, value=setting.key))
    key = await router.picker(
        PickerRequest(prompt="Settings", options=options, searchable=True)
    )
    if key is None:
        return CommandResult("")
    setting = BY_KEY[key]
    value, source = lookup(workspace, setting)
    choices = [
        PickerOption(label=f"{'●' if choice == value else ' '} {choice}", value=choice)
        for choice in setting.choices
    ]
    if source != "default":
        reset = f"Reset to default ({setting.default})"
        choices.append(PickerOption(label=reset, value=_RESET))
    chosen = await router.picker(
        PickerRequest(
            prompt=f"{setting.summary}. Now: {value} ({source})",
            options=choices,
            allow_custom=not setting.choices,
            custom_label="Type a value…",
            custom_placeholder="Type a value and press Enter",
        )
    )
    if chosen is None:
        return CommandResult("")
    # Edit the value the person was shown, wherever that one is stored.
    scope: Scope = "project" if source == "project" else "global"
    return _save(router, setting, None if chosen == _RESET else chosen, scope)


async def handle_config(router: SlashCommandRouter, args: list[str]) -> CommandResult:
    """Run ``/config [list | get | set | unset]``; bare opens a picker."""
    if not args and router.picker is not None:
        return await _browse(router)
    if not args or args == ["list"]:
        return CommandResult(_list_text(router))
    action, *rest = args
    scope: Scope = "global"
    if rest[:1] == ["--project"]:
        scope, rest = "project", rest[1:]
    if not rest or action not in ("get", "set", "unset"):
        return CommandResult(_USAGE)
    key, *words = rest
    setting = BY_KEY.get(key)
    if setting is None:
        return _unknown(key)
    if action == "get" and not words:
        value, source = lookup(router.runtime.workspace, setting)
        return CommandResult(f"{key} = {value} ({source})\n{setting.summary}")
    if action == "unset" and not words:
        return _save(router, setting, None, scope)
    if action == "set" and words:
        return _save(router, setting, " ".join(words), scope)
    return CommandResult(_USAGE)

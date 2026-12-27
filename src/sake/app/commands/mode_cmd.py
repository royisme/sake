"""``/mode`` slash command to inspect or switch the active permission mode."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from sake.app.commands.dispatch import COMMANDS
from sake.app.commands.types import CommandResult
from sake.app.permission_mode import PermissionMode, parse_permission_mode

if TYPE_CHECKING:
    from sake.app.commands.router import SlashCommandRouter

_AVAILABLE = "auto, plan, accept_edits, ask (alias: bypass -> auto)"


def _effective_mode(runtime: object, fallback: str) -> str:
    fn = getattr(runtime, "get_effective_permission_mode", None)
    if callable(fn):
        return str(fn())
    return str(getattr(runtime, "effective_permission_mode", fallback))


async def handle_mode(router: SlashCommandRouter, args: list[str]) -> CommandResult:
    """Show or switch the session permission mode."""
    current = getattr(router.runtime, "permission_mode", PermissionMode.AUTO)
    effective = _effective_mode(router.runtime, current.value)
    if not args:
        return CommandResult(
            f"Permission mode: {current.value} (effective: {effective})\n"
            f"Available: {_AVAILABLE}"
        )
    if len(args) != 1:
        return CommandResult(f"Usage: {COMMANDS['mode'].signature}")
    parsed = parse_permission_mode(args[0])
    if parsed is None:
        return CommandResult(f"Unknown permission mode '{args[0]}'. Use: {_AVAILABLE}.")
    set_fn: Callable[[PermissionMode], tuple[PermissionMode, str | None]] | None = (
        getattr(router.runtime, "set_permission_mode", None)
    )
    if set_fn is None:
        return CommandResult("Permission mode switching is not available.")
    result_mode, error = set_fn(parsed)
    if error is not None:
        return CommandResult(f"Cannot switch permission mode: {error}")
    updated_effective = _effective_mode(router.runtime, result_mode.value)
    if updated_effective != result_mode.value:
        return CommandResult(
            f"Permission mode set to {result_mode.value} "
            f"(effective: {updated_effective})."
        )
    return CommandResult(f"Permission mode set to {result_mode.value}.")

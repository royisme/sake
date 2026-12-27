"""Slash commands for Code Mode and Context Mode."""

from __future__ import annotations

from typing import Any

from sake.app.commands.types import CommandResult


def _controllers(router: Any) -> tuple[Any, Any] | None:
    runtime = router.runtime
    codemode = getattr(runtime, "codemode", None)
    context_mode = getattr(runtime, "context_mode", None)
    if codemode is None or context_mode is None:
        from sake.capability.modes import attach_modes

        codemode, context_mode = attach_modes(runtime)
    return codemode, context_mode


def _refresh(router: Any) -> None:
    from sake.capability.modes import refresh_mode_prompt

    refresh_mode_prompt(router.runtime)


async def handle_codemode(router: Any, args: list[str]) -> CommandResult:
    """Run ``/codemode [off|on|only|status]``."""
    controllers = _controllers(router)
    if controllers is None:
        return CommandResult("Code Mode is not available in this session.")
    codemode, _context = controllers
    arg = args[0].lower() if args else "status"
    if arg == "status":
        return CommandResult(codemode.status_summary())
    if arg in ("off", "on", "only"):
        try:
            message = await codemode.set_mode(arg)  # type: ignore[arg-type]
        except Exception as exc:  # fail-closed diagnostic, never a stack trace
            return CommandResult(f"Code Mode {arg} failed: {exc}")
        _refresh(router)
        return CommandResult(message)
    return CommandResult("Usage: /codemode [off|on|only|status]")


async def handle_context_mode(router: Any, args: list[str]) -> CommandResult:
    """Run ``/context-mode [off|on|stats|purge]``."""
    controllers = _controllers(router)
    if controllers is None:
        return CommandResult("Context Mode is not available in this session.")
    _codemode, context_mode = controllers
    arg = args[0].lower() if args else "status"
    if arg == "status":
        return CommandResult(context_mode.status_summary())
    if arg == "stats":
        return CommandResult(await context_mode.stats_summary())
    if arg == "purge":
        return CommandResult(await context_mode.purge_session())
    if arg in ("off", "on"):
        try:
            message = await context_mode.set_mode(arg)  # type: ignore[arg-type]
        except Exception as exc:
            return CommandResult(f"Context Mode {arg} failed: {exc}")
        _refresh(router)
        return CommandResult(message)
    return CommandResult("Usage: /context-mode [off|on|stats|purge]")

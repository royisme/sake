"""Dynamic in-memory read-only roots for an interactive session."""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

from sake.agent.runtime.roots import AccessRoots
from sake.app.commands.types import CommandResult

if TYPE_CHECKING:
    from sake.app.commands.router import SlashCommandRouter


async def handle_add_dir(router: SlashCommandRouter, args: list[str]) -> CommandResult:
    """List, add, or clear external read-only roots for this session."""
    if not router._has_interactive_frontend():
        return CommandResult("/add-dir is only available in interactive sessions.")
    if router.runtime.trusted is not True:
        return CommandResult("/add-dir is disabled in untrusted workspaces.")
    config = router.runtime.session.config
    roots = config.roots or AccessRoots(primary=config.workspace)
    if not args:
        if not roots.read_grants:
            return CommandResult("No extra read-only roots.")
        lines = ["Extra read-only roots:"]
        lines.extend(f"  {grant.path}" for grant in roots.read_grants)
        return CommandResult("\n".join(lines))
    if args[0] == "--clear":
        router.runtime.session.set_roots(roots.model_copy(update={"read_grants": ()}))
        return CommandResult("Cleared extra read-only roots.")
    target = Path(" ".join(args)).expanduser()
    if not target.is_absolute():
        target = config.workspace / target
    resolved = Path(os.path.realpath(target))
    if not resolved.exists():
        return CommandResult(f"Path does not exist: {resolved}")
    existing = next((g for g in roots.read_grants if g.path == resolved), None)
    if existing is not None:
        return CommandResult(
            f"Read-only root already granted ({existing.kind.value}: {existing.path})."
        )
    updated = roots.with_grant(resolved)
    router.runtime.session.set_roots(updated)
    added = next(g for g in updated.read_grants if g.path == resolved)
    detail = f"{added.kind.value}: {added.path}"
    return CommandResult(
        f"Added read-only root ({detail}). Read content will enter the model "
        "context; this grant is in-memory only and not persisted to the tape."
    )

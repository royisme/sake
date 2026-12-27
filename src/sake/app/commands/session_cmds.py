"""Session checkpoint, rename, and fork slash-command handlers."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sake.app.commands.effects import ForkSessionEffect
from sake.app.commands.types import CommandResult


def handle_checkpoint(router: Any, args: list[str]) -> CommandResult:
    label = args[0] if args else "checkpoint"
    entry_id = router.runtime.session.tape.active_leaf_id or 0
    router.runtime.session.tape.append_event(
        "checkpoint",
        {
            "label": label,
            "entry_id": entry_id,
            "ts": datetime.now(UTC).isoformat(),
        },
    )
    router.runtime.session.tape.append_label(label, entry_id)
    return CommandResult(f"Checkpoint {label}: {entry_id}")


def handle_rename(router: Any, args: list[str]) -> CommandResult:
    title = " ".join(args).strip()
    if len(title) >= 2 and title[0] == title[-1] and title[0] in {"'", '"'}:
        title = title[1:-1].strip()
    if not title:
        return CommandResult("Usage: /rename <title>")
    router.runtime.record.meta.title = title
    router.runtime.record.meta.updated = datetime.now(UTC)
    router.runtime.record.tape.rewrite()
    return CommandResult(f"Renamed session to: {title}")


def handle_fork(router: Any) -> CommandResult:
    forked = router.runtime.session.tape.fork().entries
    if not forked:
        return CommandResult("Nothing to fork — the session is empty.")
    if router._has_interactive_frontend():
        return CommandResult("", effect=ForkSessionEffect())
    if router.host is not None:
        return router._apply_headless(CommandResult("", effect=ForkSessionEffect()))
    old_title = router.runtime.record.meta.title or "session"
    record = router.runtime.store.create(
        cwd=router.runtime.workspace,
        profile=router.runtime.profile,
        model=router.runtime.model,
        title=f"Fork of {old_title}",
        entries=forked,
    )
    router.runtime.replace_record(record)
    router.active_session_id = record.meta.id
    return CommandResult(f"Forked into new session: {record.meta.id}")


__all__ = ["handle_checkpoint", "handle_fork", "handle_rename"]

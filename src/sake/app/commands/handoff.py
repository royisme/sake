"""Explicit phase handoff anchors built on COMPACTION + LABEL tape entries."""

from __future__ import annotations

from typing import Any

from sake.agent.harness import compaction_flow as _compaction_flow
from sake.agent.runtime.tape import TapeEntry, TapeEntryKind
from sake.app.commands.types import CommandResult
from sake.host.control_ops import session_busy

_USAGE = "Usage: /handoff <name> [summary] | /handoff list"


def _handoff_entries(tape: Any) -> list[TapeEntry]:
    return [
        entry
        for entry in tape.lineage()
        if entry.kind_value == TapeEntryKind.COMPACTION
        and entry.payload.get("origin") == "handoff"
    ]


def _prior_map(tape: Any) -> dict[int, int | None]:
    result: dict[int, int | None] = {}
    for entry in tape.entries:
        if entry.kind_value != TapeEntryKind.EVENT:
            continue
        if entry.payload.get("type") != "handoff":
            continue
        data = entry.payload.get("data")
        if isinstance(data, dict) and isinstance(data.get("entry_id"), int):
            raw_prev = data.get("pre_handoff_id")
            result[data["entry_id"]] = raw_prev if isinstance(raw_prev, int) else None
    return result


def _first_line(text: str, limit: int = 72) -> str:
    line = next((s.strip() for s in text.splitlines() if s.strip()), "")
    return line if len(line) <= limit else line[: limit - 1].rstrip() + "…"


def _format_list(tape: Any) -> str:
    anchors = _handoff_entries(tape)
    if not anchors:
        return "No handoff anchors on the current branch."
    priors = _prior_map(tape)
    lines = ["Handoff anchors (use /rewind <name> or /rewind <before-id>):"]
    for entry in anchors:
        label = str(entry.payload.get("label") or f"handoff-{entry.id}")
        raw_summary = str(
            entry.payload.get("summary") or entry.payload.get("content") or ""
        )
        prev = priors.get(entry.id)
        prev_tag = f" (before: #{prev})" if prev is not None else ""
        preview = _first_line(raw_summary)
        lines.append(f"  #{entry.id}  {label}{prev_tag}  {preview}")
    return "\n".join(lines)


async def handle_handoff(router: Any, args: list[str]) -> CommandResult:
    """Create a named phase handoff boundary or list existing handoffs."""
    if not args:
        return CommandResult(_USAGE)
    runtime = router.runtime
    tape = runtime.session.tape
    if args[0] == "list" and len(args) == 1:
        return CommandResult(_format_list(tape))
    sid = getattr(router, "active_session_id", None)
    host = getattr(router, "host", None)
    if host is not None and sid is not None and session_busy(host, sid):
        return CommandResult("Finish or cancel the current turn before /handoff.")
    name = args[0].strip()
    if not name or name == "list":
        return CommandResult(_USAGE)
    if name.isdigit():
        return CommandResult(
            "Handoff name cannot be purely numeric (conflicts with /rewind <entry-id>)."
        )
    summary = " ".join(args[1:]).strip()
    prev_leaf = tape.active_leaf_id

    if summary:
        next_id = max((entry.id for entry in tape.entries), default=0) + 1
        content = f"[Handoff: {name}]\n{summary}"
        entry = tape.append_compaction(
            keep_from_id=next_id,
            summary=content,
            bare_summary=summary,
            origin="handoff",
            label=name,
        )
        tape.append_label(name, entry.id)
        tape.append_event(
            "handoff",
            {"entry_id": entry.id, "label": name, "pre_handoff_id": prev_leaf},
        )
        await _compaction_flow.finish_compaction(
            runtime,
            entry,
            {
                "entry_id": entry.id,
                "compacted": entry.payload.get("compacted", 0),
                "kept_from": next_id,
                "compactor": "manual",
                "mode": "handoff",
                "merged_previous": False,
                "origin": "handoff",
                "label": name,
            },
        )
        prior_note = f" (prior leaf: #{prev_leaf})" if prev_leaf is not None else ""
        return CommandResult(f"Handoff '{name}' recorded at #{entry.id}{prior_note}.")

    before_ids = {entry.id for entry in tape.entries}
    outcome = await _compaction_flow.compact(
        runtime,
        force=True,
        cut_all=True,
        focus=f"Handoff to phase '{name}'",
        origin="handoff",
        label=name,
    )
    created = next(
        (
            entry
            for entry in reversed(tape.entries)
            if entry.id not in before_ids
            and entry.kind_value == TapeEntryKind.COMPACTION
            and entry.payload.get("origin") == "handoff"
        ),
        None,
    )
    if created is None:
        if outcome == "Nothing to compact yet.":
            return CommandResult(
                f"Nothing to handoff yet — provide a summary: /handoff {name} <summary>"
            )
        return CommandResult(outcome)
    tape.append_label(name, created.id)
    tape.append_event(
        "handoff",
        {"entry_id": created.id, "label": name, "pre_handoff_id": prev_leaf},
    )
    await tape.flush()
    prior_note = f" (prior leaf: #{prev_leaf})" if prev_leaf is not None else ""
    return CommandResult(
        f"Handoff '{name}' recorded at #{created.id}{prior_note} ({outcome})"
    )


__all__ = ["handle_handoff"]

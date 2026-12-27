"""Read-only diagnostics and memory presentation helpers for ``AgentSession``."""

from __future__ import annotations

import os
from collections import Counter
from pathlib import Path
from typing import Any, Protocol

from sake.agent.harness.compact_triggers import CLAUDE_WINDOW_CAP, TRIGGER_FRACTION
from sake.agent.memory.store import FileMemoryStore
from sake.agent.runtime import RuntimeSession, TapeEntryKind
from sake.agent.runtime.compaction import Compactor
from sake.agent.runtime.spill import artifacts_root
from sake.session import SessionRecord


class DiagnosticsHost(Protocol):
    """Session slice for read-only diagnostics.

    ``estimate_context_tokens`` / ``_raw_compact_threshold`` are facade methods
    (resolved from the context-budget and compaction helpers). Structural.
    """

    workspace: Path
    record: SessionRecord
    provider: Any | None
    profile: str | None
    model: str | None
    skills: list[Any]
    commands: dict[str, Any]
    goal: Any | None
    compactor: Compactor | None
    memory_store: Any | None
    global_memory_store: Any | None
    memory_provider: Any | None

    @property
    def session(self) -> RuntimeSession: ...

    def estimate_context_tokens(self) -> int: ...
    def _raw_compact_threshold(self) -> int: ...


async def memory_view(owner: DiagnosticsHost) -> str:
    """Show project + global lesson indexes, this session's note count, index status."""
    if owner.memory_store is None:
        return "Memory is not enabled."
    blocks = [_store_view("project", owner.memory_store)]
    if owner.global_memory_store is not None:
        blocks.append(_store_view("global", owner.global_memory_store))
    run_file = owner.memory_store.runs_dir / f"{owner.record.meta.id}.jsonl"
    notes = (
        len([line for line in run_file.read_text("utf-8").splitlines() if line])
        if run_file.exists()
        else 0
    )
    blocks.append(f"{notes} note(s) recorded this session.")
    if owner.memory_provider is None:
        blocks.append("Memory index is not enabled.")
    else:
        blocks.append(_index_status("Index", await owner.memory_provider.stats()))
    return "\n".join(blocks)


_MEMORY_INDEX_WARN_LINES = 160
_MEMORY_INDEX_WARN_BYTES = 20_480


def _store_view(label: str, store: FileMemoryStore) -> str:
    index = store.index_path
    if not index.exists():
        return f"[{label}] {store.root}\nNo long-term lessons yet."
    raw = index.read_bytes()
    text = raw.decode("utf-8", errors="replace")
    lessons = text.strip()
    view = f"[{label}] {store.root}\n{lessons or 'No long-term lessons yet.'}"
    lines = len(text.splitlines())
    if lines >= _MEMORY_INDEX_WARN_LINES or len(raw) >= _MEMORY_INDEX_WARN_BYTES:
        view += (
            f"\nHint: {label} MEMORY.md is at {lines} line(s) / {len(raw):,} bytes "
            "(>= 80% of 200 lines / 25 KiB cap); consider consolidating or pruning."
        )
    return view


def _index_status(head: str, stats: Any) -> str:
    status = f"{head}: {stats.backend}, {stats.indexed} document(s) indexed."
    if stats.error:
        status += f" {stats.error}"
    return status


async def memory_search(owner: DiagnosticsHost, query: str) -> str:
    """Search memory through the configured memory provider."""
    if owner.memory_provider is None:
        return "Memory is not enabled."
    hits = await owner.memory_provider.search(query, limit=10)
    if not hits:
        return "No memory matches."
    lines: list[str] = []
    for index, hit in enumerate(hits, 1):
        snippet = " ".join(hit.text.split())
        if len(snippet) > 180:
            snippet = f"{snippet[:177]}..."
        lines.append(
            f"{index}. {hit.path} [{hit.tier}, score={hit.score:.3g}]\n{snippet}"
        )
    return "\n".join(lines)


async def memory_reindex(owner: DiagnosticsHost) -> str:
    """Rebuild the project + global lesson indexes and the derived search index."""
    if owner.memory_store is None:
        return "Memory is not enabled."
    for store in (owner.memory_store, owner.global_memory_store):
        if store is not None:
            await store.rebuild_index()
    if owner.memory_provider is None:
        return "Lesson index rebuilt. Memory index is not enabled."
    stats = await owner.memory_provider.reconcile()
    return _index_status("Memory index rebuilt", stats)


async def memory_audit(owner: DiagnosticsHost, *, fix: bool = False) -> str:
    """Scan project and global lesson stores for gate issues and optionally fix them."""
    if owner.memory_store is None:
        return "Memory is not enabled."
    lines: list[str] = []
    total_findings = 0
    total_fixed = 0
    for label, store in (
        ("project", owner.memory_store),
        ("global", owner.global_memory_store),
    ):
        if store is None:
            continue
        findings = await store.audit(fix=fix)
        if not findings:
            lines.append(f"[{label}] ok (no issues)")
            continue
        lines.append(f"[{label}] {len(findings)} finding(s):")
        for finding in findings:
            total_findings += 1
            if finding.fixed:
                total_fixed += 1
            status = "fixed" if finding.fixed else "unfixed"
            lines.append(f"  - {finding.slug}: {', '.join(finding.issues)} [{status}]")
    if fix and total_fixed:
        await _reconcile(owner)
    lines.append(f"Summary: {total_findings} finding(s), {total_fixed} fixed.")
    return "\n".join(lines)


async def memory_add(
    owner: DiagnosticsHost,
    slug: str,
    fact: str,
    *,
    objective: str = "",
    scope: str = "project",
) -> str:
    """Save or update a durable lesson in ``scope`` and reconcile the index."""
    store = _scoped_store(owner, scope)
    if store is None:
        return _store_unavailable(scope)
    try:
        path, created = await store.upsert(slug, objective, fact)
    except ValueError as exc:
        return str(exc)
    await _reconcile(owner)
    verb = "Saved" if created else "Updated"
    return f"{verb} {scope} memory lesson '{path.stem}'."


async def memory_forget(owner: DiagnosticsHost, slug: str, *, scope: str) -> str:
    """Delete a durable lesson in ``scope`` and reconcile the index."""
    store = _scoped_store(owner, scope)
    if store is None:
        return _store_unavailable(scope)
    try:
        removed = await store.forget(slug)
    except ValueError as exc:
        return str(exc)
    if not removed:
        return f"No {scope} memory lesson named '{slug}'."
    await _reconcile(owner)
    return f"Forgot {scope} memory lesson '{slug}'."


async def _reconcile(owner: DiagnosticsHost) -> None:
    if owner.memory_provider is not None:
        await owner.memory_provider.reconcile()


def _scoped_store(owner: DiagnosticsHost, scope: str) -> Any | None:
    return owner.global_memory_store if scope == "global" else owner.memory_store


def _store_unavailable(scope: str) -> str:
    if scope == "global":
        return "Global memory is not enabled."
    return "Memory is not enabled."


def doctor(owner: DiagnosticsHost) -> str:
    """Local environment health check: provider, workspace, .sake dirs, prefs."""
    ok, warn = "ok", "WARN"
    lines = ["sake doctor"]
    if owner.provider is not None and owner.profile and owner.model:
        lines.append(f"  [{ok}] provider configured: {owner.profile}@{owner.model}")
    else:
        lines.append(f"  [{warn}] no provider — run /login or /switch")
    ws = owner.workspace
    writable = ws.is_dir() and os.access(ws, os.W_OK)
    lines.append(f"  [{ok if writable else warn}] workspace: {ws}")
    sake_dir = ws / ".sake"
    for name in ("commands", "skills", "artifacts", "memory"):
        sub = sake_dir / name
        present = sub.is_dir()
        count = len(list(sub.iterdir())) if present else 0
        mark = ok if present else "--"
        lines.append(f"  [{mark}] .sake/{name}: {count} item(s)")
    mem = ok if owner.memory_store is not None else "--"
    lines.append(f"  [{mem}] memory store")
    policy = owner.session.config.compact_policy
    kind = "extract" if owner.compactor is not None else policy.compactor
    threshold = owner._raw_compact_threshold()
    fraction = policy.compact_at_context_fraction
    if policy.mode == "sake" and fraction is None:
        trigger = "fixed"
    else:
        trigger = f"{int((fraction or TRIGGER_FRACTION) * 100)}% of window"
        if policy.mode == "claude":
            trigger += f" capped at {CLAUDE_WINDOW_CAP}"
    prune = "on" if policy.prune_tool_output else "off"
    lines.append(
        f"  [{ok}] compaction: {kind} compactor, mode {policy.mode}, "
        f"trigger {trigger} (~{threshold} tok), prune {prune}"
    )
    return "\n".join(lines)


def audit(owner: DiagnosticsHost) -> str:
    """Session diagnostics + config/safety review."""
    kinds = Counter(e.kind_value for e in owner.session.tape.entries)
    est = owner.estimate_context_tokens()
    threshold = owner._raw_compact_threshold()
    truncated = [
        e
        for e in owner.session.tape.entries
        if e.kind == TapeEntryKind.TOOL_RESULT
        and isinstance(e.payload.get("metadata"), dict)
        and e.payload["metadata"].get("truncated")
    ]
    artifacts_dir = artifacts_root(owner.workspace)
    artifacts = (
        [p for p in artifacts_dir.glob("*.txt")] if artifacts_dir.is_dir() else []
    )
    artifact_bytes = sum(p.stat().st_size for p in artifacts)
    last_compaction = max(
        (
            e.payload.get("data", {}).get("kept_from")
            for e in owner.session.tape.entries
            if e.kind == TapeEntryKind.EVENT and e.payload.get("type") == "compaction"
        ),
        default=None,
    )
    goal = f"{owner.goal.status}: {owner.goal.objective}" if owner.goal else "none"
    budget = (
        f"{est:,} / {threshold:,} tokens"
        if threshold > 0
        else f"{est:,} tokens (idle-compact off)"
    )
    skills_no_desc = [s.name for s in owner.skills if not s.description]
    policy = owner.session.config.compact_policy
    compactor_kind = "extract" if owner.compactor is not None else policy.compactor
    pruned_events = sum(
        e.payload.get("data", {}).get("pruned_results", 0)
        for e in owner.session.tape.entries
        if e.kind == TapeEntryKind.EVENT
        and e.payload.get("type") == "tool_output_pruned"
    )
    lines = [
        "sake audit",
        "  session:",
        f"    entries: {sum(kinds.values())} "
        + " ".join(f"{k}={v}" for k, v in sorted(kinds.items())),
        f"    context: {budget}",
        f"    truncated tool results: {len(truncated)}"
        f"  overflow artifacts: {len(artifacts)} ({artifact_bytes:,} bytes)",
        f"    last compaction: {last_compaction if last_compaction else 'none'}"
        f"  goal: {goal}",
        f"    compactor: {compactor_kind}  mode: {policy.mode}"
        f"  pruned tool results: {pruned_events}",
        "  config/safety:",
        f"    active profile: {owner.profile or '-'}@{owner.model or '-'}"
        f"  creds: {'resolved' if owner.provider else 'MISSING'}",
        f"    commands: {len(owner.commands)}  skills: {len(owner.skills)}"
        + (
            f"  (missing description: {', '.join(skills_no_desc)})"
            if skills_no_desc
            else ""
        ),
    ]
    return "\n".join(lines)

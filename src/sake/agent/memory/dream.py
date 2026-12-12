"""Content-signature-gated consolidation planner and applicator for project lessons."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from sake.agent.memory import gate
from sake.agent.memory.store import (
    FileMemoryStore,
    _atomic_write_text,
    scoped_file_lock,
)
from sake.agent.memory.types import LessonRecord

DreamAsk = Callable[[str], Awaitable[str | None]]

_DREAM_STATE = ".dream.json"
_DREAM_PENDING = ".dream-pending.json"
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)
_INSTRUCTIONS = (
    "Consolidate project lessons; remove redundancy and obsolete items.\n"
    'Actions: "merge" (source_slugs -> target_slug, objective, tags, fact, reason), '
    '"rewrite" (target_slug, objective, tags, fact, reason), '
    '"delete" (target_slug, reason).\n'
    'Only reference existing slugs. Reply JSON only: {"operations": [...]}.'
)


class DreamOperation(BaseModel):
    """Single validated consolidation operation proposed by the fast model."""

    action: Literal["merge", "rewrite", "delete"]
    target_slug: str
    source_slugs: list[str] = Field(default_factory=list)
    objective: str = ""
    tags: list[str] = Field(default_factory=list)
    fact: str = ""
    reason: str = ""


class DreamPlan(BaseModel):
    """Pending or skipped consolidation plan bound to a lessons content signature."""

    signature: str
    skipped: bool = False
    operations: list[DreamOperation] = Field(default_factory=list)
    note: str = ""


class DreamApplyResult(BaseModel):
    """Outcome summary after applying a pending dream plan."""

    applied: int
    deleted: int
    signature: str


def lessons_signature(store: FileMemoryStore) -> str:
    """Return deterministic SHA-256 hex digest over sorted lesson hashes, or ``""``."""
    records = _iter_lesson_records(store)
    if not records:
        return ""
    pairs = [(rec.slug, rec.content_hash) for rec in records]
    return hashlib.sha256(
        json.dumps(pairs, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


async def load_pending_dream(store: FileMemoryStore) -> DreamPlan | None:
    """Load the pending dream plan from ``.dream-pending.json`` if valid."""
    return await asyncio.to_thread(_load_pending_sync, store)


def format_dream_preview(plan: DreamPlan) -> str:
    """Format a human-readable preview of a ``DreamPlan``."""
    if plan.skipped:
        return plan.note or "Dream skipped."
    if not plan.operations:
        return plan.note or "No consolidation operations proposed."
    lines: list[str] = []
    for idx, op in enumerate(plan.operations, start=1):
        reason = gate.sanitize_read_line(op.reason)
        sfx = f" ({reason})" if reason else ""
        if op.action == "delete":
            lines.append(f"{idx}. delete {op.target_slug}{sfx}")
        elif op.action == "rewrite":
            obj = gate.sanitize_read_line(op.objective)
            lines.append(f"{idx}. rewrite {op.target_slug}: {obj}{sfx}")
        else:
            srcs = ", ".join(op.source_slugs)
            obj = gate.sanitize_read_line(op.objective)
            lines.append(f"{idx}. merge [{srcs}] -> {op.target_slug}: {obj}{sfx}")
    lines.append("Run /memory dream --apply to apply.")
    return "\n".join(lines)


async def plan_dream(
    store: FileMemoryStore,
    ask: DreamAsk,
    *,
    force: bool = False,
    max_input_chars: int = 12_000,
) -> DreamPlan:
    """Build and persist a signature-bound consolidation preview via ``ask``."""
    sig, records, saved_sig = await asyncio.to_thread(_load_snapshot, store)
    if not sig or not records:
        return DreamPlan(
            signature="", skipped=True, note="No project lessons to consolidate."
        )
    if not force and saved_sig == sig:
        return DreamPlan(
            signature=sig, skipped=True, note="No changes since last dream."
        )
    raw = await ask(_build_prompt(records, max_input_chars))
    if raw is None:
        note = "Dream model unavailable (assign the 'fast' role slot)."
        return DreamPlan(signature=sig, skipped=True, note=note)
    raw_ops = _parse_raw_operations(raw)
    existing = {rec.slug for rec in records}
    seen: set[str] = set()
    ops = [
        op for item in raw_ops if (op := _validate_op(item, existing, seen)) is not None
    ]
    if ops:
        plan = DreamPlan(signature=sig, operations=ops)
        await asyncio.to_thread(
            _write_state, store, _DREAM_PENDING, plan.model_dump_json(indent=2)
        )
        return plan
    await asyncio.to_thread(_write_state, store, _DREAM_PENDING, None)
    if not raw_ops:
        await asyncio.to_thread(_save_dream_sig, store, sig)
        note = "Lessons are already clean; no consolidation needed."
        return DreamPlan(signature=sig, operations=[], note=note)
    return DreamPlan(
        signature=sig, operations=[], note="No valid consolidation operations proposed."
    )


async def apply_dream(store: FileMemoryStore) -> DreamApplyResult:
    """Re-verify lessons signature and apply the pending dream plan atomically."""
    return await asyncio.to_thread(_apply_dream_sync, store)


def _iter_lesson_records(store: FileMemoryStore) -> list[LessonRecord]:
    with scoped_file_lock(store.root).rlock:
        if store.lessons_dir.is_symlink():
            gate.ensure_confined_file(store.root, store.lessons_dir)
        if not store.lessons_dir.is_dir():
            return []
        records: list[LessonRecord] = []
        for path in sorted(store.lessons_dir.glob("*.md")):
            if path.is_symlink():
                continue
            try:
                rec = store._read_lesson(gate.validate_slug(path.stem))
            except (ValueError, FileNotFoundError):
                continue
            if rec is not None:
                records.append(rec)
        records.sort(key=lambda rec: rec.slug)
        return records


def _load_snapshot(
    store: FileMemoryStore,
) -> tuple[str, list[LessonRecord], str | None]:
    with scoped_file_lock(store.root).rlock:
        records = _iter_lesson_records(store)
        data = _read_json_state(store, _DREAM_STATE)
        sig = data.get("signature") if isinstance(data, dict) else None
        saved_sig = sig if isinstance(sig, str) else None
        return (lessons_signature(store) if records else ""), records, saved_sig


def _build_prompt(records: list[LessonRecord], max_input_chars: int) -> str:
    chunks: list[str] = []
    used = 0
    for rec in records:
        row = {
            "slug": rec.slug,
            "objective": rec.objective,
            "tags": rec.tags,
            "fact": rec.fact,
        }
        entry = json.dumps(row, ensure_ascii=False)
        sep = 1 if chunks else 0
        if used + sep + len(entry) > max_input_chars:
            if not chunks and max_input_chars > 0:
                chunks.append(entry[:max_input_chars])
            break
        chunks.append(entry)
        used += sep + len(entry)
    return f"{_INSTRUCTIONS}\n\nLessons:\n" + "\n".join(chunks)


def _parse_raw_operations(raw: str) -> list[dict[str, Any]]:
    fenced = _FENCE_RE.search(raw)
    body = fenced.group(1) if fenced else raw.strip()
    try:
        parsed = json.loads(body)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid dream plan JSON: {exc}") from exc
    if not isinstance(parsed, dict) or not isinstance(parsed.get("operations"), list):
        raise ValueError("Invalid dream JSON: expected 'operations' list")
    ops = parsed["operations"]
    if not all(isinstance(item, dict) for item in ops):
        raise ValueError("Invalid dream operation: expected JSON object")
    return ops


def _validate_op(
    item: dict[str, Any], existing: set[str], seen: set[str]
) -> DreamOperation | None:
    try:
        op = DreamOperation.model_validate(item)
    except ValidationError as exc:
        raise ValueError(f"Invalid dream operation schema: {exc}") from exc
    target = gate.validate_slug(op.target_slug)
    reason = gate.sanitize_read_line(op.reason)

    if op.action == "delete":
        if target not in existing:
            return None
        if target in seen:
            raise ValueError(f"Contradictory dream operation for {target!r}")
        seen.add(target)
        return DreamOperation(action="delete", target_slug=target, reason=reason)

    sources: list[str] = []
    if op.action == "rewrite":
        if target not in existing:
            return None
    else:
        if "source_slugs" not in item:
            raise ValueError("Invalid merge: source_slugs is required")
        sources = list(
            dict.fromkeys(
                v for s in op.source_slugs if (v := gate.validate_slug(s)) in existing
            )
        )
        if not sources:
            return None
        if target in existing and target not in sources:
            raise ValueError(f"Contradictory merge target: {target!r}")

    clean = gate.sanitize_write_lesson(target, op.objective, op.fact, op.tags)
    if not clean.fact:
        raise ValueError("Dream operation fact must not be empty")
    touched = {*sources, clean.slug}
    if conflict := (touched & seen):
        raise ValueError(f"Contradictory dream operation for {sorted(conflict)[0]!r}")
    seen.update(touched)
    return DreamOperation(
        action=op.action,
        target_slug=clean.slug,
        source_slugs=sources,
        objective=clean.objective,
        tags=clean.tags,
        fact=clean.fact,
        reason=reason,
    )


def _apply_dream_sync(store: FileMemoryStore) -> DreamApplyResult:
    with scoped_file_lock(store.root):
        pending = _load_pending_sync(store)
        if pending is None:
            raise ValueError("No pending dream plan; run /memory dream first.")
        if lessons_signature(store) != pending.signature:
            raise ValueError(
                "Project lessons changed since preview; run /memory dream again."
            )
        applied, deleted = 0, 0
        for op in pending.operations:
            if op.action in ("rewrite", "merge"):
                store._upsert(
                    op.target_slug, op.objective, op.fact, op.tags, source="dream"
                )
                applied += 1
                deleted += sum(
                    1
                    for s in op.source_slugs
                    if s != op.target_slug and store._forget(s)
                )
            elif op.action == "delete" and store._forget(op.target_slug):
                deleted += 1
                applied += 1
        new_sig = lessons_signature(store)
        _save_dream_sig(store, new_sig)
        _write_state(store, _DREAM_PENDING, None)
        return DreamApplyResult(applied=applied, deleted=deleted, signature=new_sig)


def _read_json_state(store: FileMemoryStore, filename: str) -> Any:
    path = store.root / filename
    gate.ensure_confined_file(store.root, path)
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _load_pending_sync(store: FileMemoryStore) -> DreamPlan | None:
    with scoped_file_lock(store.root).rlock:
        data = _read_json_state(store, _DREAM_PENDING)
        if data is None:
            return None
        try:
            return DreamPlan.model_validate(data)
        except ValueError:
            return None


def _save_dream_sig(store: FileMemoryStore, signature: str) -> None:
    payload = json.dumps(
        {"signature": signature, "applied_at": datetime.now(UTC).isoformat()}, indent=2
    )
    _write_state(store, _DREAM_STATE, payload)


def _write_state(store: FileMemoryStore, filename: str, payload: str | None) -> None:
    path = store.root / filename
    with scoped_file_lock(store.root):
        gate.ensure_confined_file(store.root, path)
        if payload is None:
            path.unlink(missing_ok=True)
            return
        store.root.mkdir(parents=True, exist_ok=True)
        _atomic_write_text(path, payload)

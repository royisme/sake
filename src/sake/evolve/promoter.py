"""Versioned promotion of gate-passed proposals with atomic snapshots and rollback."""

from __future__ import annotations

import json
import os
import re
import shutil
from asyncio import Lock, to_thread
from collections.abc import Awaitable, Callable
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from sake.agent.memory.gate import ensure_confined_file, validate_slug
from sake.agent.memory.store import FileMemoryStore
from sake.capability.git_worktree import GitWorktreeManager
from sake.evolve.candidates import validate_candidate
from sake.evolve.models import (
    EvolutionProposal,
    EvolutionTier,
    FilePatch,
    GateVerdict,
    PromotionResult,
    ProposalStatus,
)

OnPromotedHook = Callable[[PromotionResult], Awaitable[None]]
PrCreator = Callable[[str, str, str], Awaitable[str | None]]

_RELOAD = frozenset((EvolutionTier.TIER1_SKILL, EvolutionTier.TIER1_PROMPT_PACK))
_TIER1 = frozenset({EvolutionTier.TIER1_LESSON, *_RELOAD})
_LIVE = (ProposalStatus.PROMOTED, ProposalStatus.TRIAL_ACTIVE)
_SAFE_ID = re.compile(r"[A-Za-z0-9_-]+")


class PromotionError(ValueError):
    """A proposal cannot be staged, approved, rejected, or rolled back."""


def _check_id(value: str) -> None:
    if not _SAFE_ID.fullmatch(value):
        raise PromotionError(f"unsafe identifier: {value!r}")


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _write_patches(root: Path, patches: list[FilePatch]) -> None:
    for patch in patches:
        path = root / patch.rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        if patch.operation == "delete":
            path.unlink(missing_ok=True)
        else:
            path.write_text(patch.content or "", encoding="utf-8")


def _restore(manifest: dict[str, Any], snapshot: Path) -> None:
    for target, existed, backup in manifest["files"]:
        target_path = Path(target)
        if target_path.is_symlink():
            raise PromotionError(f"refusing to restore symlink target: {target}")
        if existed:
            target_path.write_bytes((snapshot / backup).read_bytes())
        else:
            target_path.unlink(missing_ok=True)


class Promoter:
    """Stage, approve, reject, and roll back proposals under ``evolution_root``."""

    def __init__(
        self,
        workspace: Path,
        evolution_root: Path,
        memory_store: FileMemoryStore | None = None,
        *,
        on_promoted: OnPromotedHook | None = None,
        auto_promote_tier1: bool = False,
    ) -> None:
        self.workspace = Path(workspace)
        self.root = Path(evolution_root)
        self.ledger_path = self.root / "ledger.jsonl"
        self.memory_store = memory_store
        self._on_promoted = on_promoted
        self._auto_promote_tier1 = auto_promote_tier1
        self._lock = Lock()
        self._proposals = self.root / "proposals"
        self._snapshots = self.root / "snapshots"

    async def stage(
        self, proposal: EvolutionProposal, verdict: GateVerdict
    ) -> EvolutionProposal:
        """Record a gate verdict; auto-trial Tier 1 only when explicitly enabled."""
        async with self._lock:
            if not verdict.passed:
                return await self._set(proposal, verdict, ProposalStatus.GATE_FAILED)
            if not (self._auto_promote_tier1 and proposal.tier in _TIER1):
                return await self._set(
                    proposal, verdict, ProposalStatus.PENDING_APPROVAL
                )
            await self._promote(proposal, verdict, None, ProposalStatus.TRIAL_ACTIVE)
            return (await self._load(proposal.id))[0]

    async def list_proposals(
        self, *, status: ProposalStatus | None = None
    ) -> list[EvolutionProposal]:
        """Return persisted proposals, newest first, optionally by ``status``."""
        return await to_thread(self._list, status)

    async def load_ledger(self) -> list[dict[str, Any]]:
        """Return every audit ledger row in append order."""
        if not self.ledger_path.is_file():
            return []
        raw = await to_thread(self.ledger_path.read_text, encoding="utf-8")
        return [json.loads(line) for line in raw.splitlines() if line.strip()]

    async def approve(
        self, proposal_id: str, *, pr_creator: PrCreator | None = None
    ) -> PromotionResult:
        """Promote a gate-passed proposal that awaits (or is on) trial."""
        async with self._lock:
            p, verdict, rev = await self._load(proposal_id)
            if p.status is ProposalStatus.PENDING_APPROVAL and verdict.passed:
                return await self._promote(
                    p, verdict, pr_creator, ProposalStatus.PROMOTED
                )
            if p.status is not ProposalStatus.TRIAL_ACTIVE or not verdict.passed:
                raise PromotionError(f"proposal {proposal_id} is {p.status.value}")
            done = await self._set(p, verdict, ProposalStatus.PROMOTED, revision_id=rev)
            return await self._finish(done, await to_thread(self._manifest, rev or ""))

    async def reject(self, proposal_id: str, reason: str = "") -> EvolutionProposal:
        """Reject a pending proposal and start its cluster cooldown."""
        async with self._lock:
            p, verdict, _ = await self._load(proposal_id)
            if p.status is not ProposalStatus.PENDING_APPROVAL:
                raise PromotionError(f"proposal {proposal_id} is {p.status.value}")
            return await self._set(p, verdict, ProposalStatus.REJECTED, reason=reason)

    async def rollback(self, revision_id: str) -> PromotionResult:
        """Restore the exact pre-promotion workspace and memory state."""
        _check_id(revision_id)
        async with self._lock:
            manifest = await to_thread(self._manifest, revision_id)
            p, verdict, _ = await self._load(manifest["proposal_id"])
            if p.status not in _LIVE:
                raise PromotionError(f"revision {revision_id} is {p.status.value}")
            await to_thread(_restore, manifest, self._snapshots / revision_id)
            if p.tier is EvolutionTier.TIER1_LESSON and self.memory_store is not None:
                await self.memory_store.rebuild_index()
            rolled = await self._set(
                p, verdict, ProposalStatus.ROLLED_BACK, revision_id=revision_id
            )
            return await self._finish(rolled, manifest)

    async def _set(
        self, p: EvolutionProposal, v: GateVerdict, s: ProposalStatus, **kw: Any
    ) -> EvolutionProposal:
        updated = p.model_copy(update={"status": s})
        _check_id(p.id)
        data = updated.model_dump(mode="json")
        data["verdict"] = v.model_dump(mode="json")
        data["revision_id"] = kw.get("revision_id")
        await to_thread(_write_json, self._proposals / f"{p.id}.json", data)
        row = {
            "recorded_at": datetime.now(UTC).isoformat(),
            "proposal_id": p.id,
            "signature": updated.cluster.signature,
            "hit_count": updated.cluster.hit_count,
            "status": s.value,
            **kw,
        }
        await to_thread(self._append_ledger, row)
        return updated

    async def _promote(
        self,
        p: EvolutionProposal,
        v: GateVerdict,
        pr: PrCreator | None,
        status: ProposalStatus,
    ) -> PromotionResult:
        rev = f"rev-{uuid4().hex[:12]}"
        try:
            validate_candidate(p.tier, p.patches, lesson_fact=p.lesson_fact)
            snapshot = await to_thread(self._snapshot, rev, p)
            manifest = _read_json(snapshot / "manifest.json")
            if p.tier is EvolutionTier.TIER3_CODE_PR:
                manifest.update(await self._code(p, pr))
            else:
                manifest["applied_paths"] = await self._tier1(p)
            await to_thread(_write_json, snapshot / "manifest.json", manifest)
        except Exception as exc:
            await to_thread(self._undo, rev)
            raise PromotionError(f"promotion of {p.id} failed: {exc}") from exc
        done = await self._set(p, v, status, revision_id=rev)
        return await self._finish(done, manifest)

    async def _finish(self, p: EvolutionProposal, m: dict[str, Any]) -> PromotionResult:
        m.update(tier=p.tier, status=p.status, requires_reload=p.tier in _RELOAD)
        result = PromotionResult.model_validate(m)
        if result.requires_reload and self._on_promoted is not None:
            await self._on_promoted(result)
        return result

    async def _tier1(self, p: EvolutionProposal) -> list[str]:
        if p.tier is not EvolutionTier.TIER1_LESSON:
            await to_thread(_write_patches, self.workspace, p.patches)
            return [patch.rel_path for patch in p.patches]
        store, slug = self.memory_store, p.lesson_slug
        if store is None or not slug:
            raise PromotionError("lesson promotion needs a memory store and slug")
        path = await store.promote(
            slug, p.lesson_objective or p.title, p.lesson_fact or "", p.lesson_tags
        )
        return [str(path)]

    async def _code(self, p: EvolutionProposal, pr: PrCreator | None) -> dict[str, Any]:
        manager = GitWorktreeManager(self.workspace, self.root / "worktrees", "evolve")
        record = (await manager.create(p.id)).record
        path = Path(record.worktree_path)
        await to_thread(_write_patches, path, p.patches)
        code, _, err = await manager.git.run("add", "-A", cwd=path)
        if code == 0:
            code, _, err = await manager.git.run("commit", "-m", p.title, cwd=path)
        if code:
            with suppress(Exception):
                await manager.force_remove(record)
            raise PromotionError(f"isolated commit failed: {err.strip()}")
        url = await pr(record.branch_name, p.title, p.rationale) if pr else None
        return dict(pr_url=url, branch_name=record.branch_name)

    async def _load(
        self, proposal_id: str
    ) -> tuple[EvolutionProposal, GateVerdict, str | None]:
        _check_id(proposal_id)
        path = self._proposals / f"{proposal_id}.json"
        if not path.is_file():
            raise PromotionError(f"unknown proposal: {proposal_id}")
        data = await to_thread(_read_json, path)
        p = EvolutionProposal.model_validate(data)
        return p, GateVerdict.model_validate(data["verdict"]), data.get("revision_id")

    def _list(self, status: ProposalStatus | None) -> list[EvolutionProposal]:
        proposals = [
            EvolutionProposal.model_validate(_read_json(f))
            for f in self._proposals.glob("*.json")
        ]
        proposals.sort(key=lambda item: item.created_at, reverse=True)
        return [p for p in proposals if status is None or p.status is status]

    def _append_ledger(self, row: dict[str, Any]) -> None:
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with self.ledger_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    def _snapshot(self, rev: str, p: EvolutionProposal) -> Path:
        targets = [self.workspace / x.rel_path for x in p.patches]
        store = self.memory_store
        lesson = p.lesson_slug if p.tier is EvolutionTier.TIER1_LESSON else None
        if lesson and store is not None:
            clean_slug = validate_slug(lesson)
            lesson_path = store.lessons_dir / f"{clean_slug}.md"
            ensure_confined_file(store.root, lesson_path)
            targets.append(lesson_path)
        final = self._snapshots / rev
        final.mkdir(parents=True)
        files = []
        for index, path in enumerate(targets):
            existed = path.is_file()
            if existed:
                (final / f"{index}.bak").write_bytes(path.read_bytes())
            files.append((str(path), existed, f"{index}.bak"))
        manifest: dict[str, Any] = dict(
            revision_id=rev, proposal_id=p.id, lesson_slug=p.lesson_slug
        )
        manifest.update(files=files, snapshot_dir=str(final))
        _write_json(final / "manifest.json", manifest)
        return final

    def _manifest(self, rev: str) -> dict[str, Any]:
        path = self._snapshots / rev / "manifest.json"
        if not path.is_file():
            raise PromotionError(f"unknown revision: {rev}")
        return _read_json(path)

    def _undo(self, rev: str) -> None:
        final = self._snapshots / rev
        manifest_path = final / "manifest.json"
        if manifest_path.is_file():
            manifest = _read_json(manifest_path)
            _restore(manifest, final)
            if manifest.get("lesson_slug") and self.memory_store is not None:
                self.memory_store._write_index()
        shutil.rmtree(final, ignore_errors=True)

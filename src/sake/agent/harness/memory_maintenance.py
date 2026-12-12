"""User-initiated maintenance commands for project memory candidates and dream."""

from __future__ import annotations

from typing import Any

from sake.agent.memory.candidates import CandidateStore
from sake.agent.memory.dream import apply_dream, format_dream_preview, plan_dream

_FACT_SUMMARY_MAX_CHARS = 180


def _summarize_fact(fact: str) -> str:
    collapsed = " ".join(fact.split())
    if len(collapsed) <= _FACT_SUMMARY_MAX_CHARS:
        return collapsed
    return f"{collapsed[: _FACT_SUMMARY_MAX_CHARS - 3]}..."


async def _reconcile_provider(owner: Any) -> None:
    provider = getattr(owner, "memory_provider", None)
    if provider is not None:
        await provider.reconcile()


async def memory_review_list(owner: Any) -> str:
    """List staged project memory candidates awaiting explicit review."""
    store = getattr(owner, "memory_store", None)
    if store is None:
        return "Memory is not enabled."
    try:
        candidates = await CandidateStore(store.root).list_candidates()
    except (OSError, ValueError) as exc:
        return str(exc)
    if not candidates:
        return "No pending memory candidates."
    lines: list[str] = []
    for index, cand in enumerate(candidates, start=1):
        tags = ", ".join(cand.tags) if cand.tags else "-"
        summary = _summarize_fact(cand.fact)
        lines.append(
            f"{index}. {cand.candidate_id} (slug={cand.slug}, tags=[{tags}], "
            f"source={cand.source_session}:{cand.source_entry_id})\n"
            f"   objective: {cand.objective}\n"
            f"   fact: {summary}"
        )
    lines.append(
        "Run /memory review adopt <id> [--overwrite] or /memory review discard <id>."
    )
    return "\n".join(lines)


def parse_review_adopt_args(args: list[str]) -> tuple[str, bool] | None:
    """Parse ``<id> [--overwrite]`` or ``--overwrite <id>``; ``None`` if invalid."""
    if len(args) not in (1, 2):
        return None
    overwrite = "--overwrite" in args
    ids = [arg for arg in args if arg != "--overwrite"]
    if len(ids) != 1 or (overwrite and len(args) != 2) or ids[0].startswith("-"):
        return None
    return ids[0], overwrite


async def memory_review_adopt(
    owner: Any, candidate_id: str, *, overwrite: bool = False
) -> str:
    """Adopt a staged candidate into the project lesson store and reconcile."""
    store = getattr(owner, "memory_store", None)
    if store is None:
        return "Memory is not enabled."
    try:
        lesson_path, created = await CandidateStore(store.root).adopt(
            candidate_id, store, overwrite=overwrite
        )
    except FileExistsError:
        return (
            f"Project lesson already exists for candidate '{candidate_id}'. "
            "Check the existing lesson or re-run with --overwrite."
        )
    except FileNotFoundError:
        return f"Memory candidate not found: '{candidate_id}'."
    except (OSError, ValueError) as exc:
        return str(exc)
    await _reconcile_provider(owner)
    verb = "Adopted" if created else "Adopted (overwrote)"
    return f"{verb} memory candidate '{candidate_id}' into '{lesson_path.stem}'."


async def memory_review_discard(owner: Any, candidate_id: str) -> str:
    """Discard a staged project memory candidate."""
    store = getattr(owner, "memory_store", None)
    if store is None:
        return "Memory is not enabled."
    try:
        removed = await CandidateStore(store.root).discard(candidate_id)
    except (OSError, ValueError) as exc:
        return str(exc)
    if not removed:
        return f"Memory candidate not found: '{candidate_id}'."
    return f"Discarded memory candidate '{candidate_id}'."


async def memory_dream(owner: Any, *, apply: bool = False, force: bool = False) -> str:
    """Preview or apply content-signature-gated consolidation on project lessons."""
    store = getattr(owner, "memory_store", None)
    if store is None:
        return "Memory is not enabled."
    if apply and force:
        return "Cannot combine --apply and --force."
    if apply:
        try:
            result = await apply_dream(store)
        except (OSError, ValueError) as exc:
            return str(exc)
        await _reconcile_provider(owner)
        return (
            f"Applied dream consolidation: {result.applied} operation(s) applied, "
            f"{result.deleted} lesson(s) deleted."
        )

    async def _ask(prompt: str) -> str | None:
        return await owner.side_query(
            prompt,
            slot="fast",
            max_tokens=1000,
            timeout_s=15.0,
            allow_default_fallback=False,
            caller="memory_dream",
        )

    try:
        plan = await plan_dream(store, _ask, force=force)
    except (OSError, ValueError) as exc:
        return str(exc)
    return format_dream_preview(plan)

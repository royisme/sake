"""``/evolve`` slash-command handlers for the offline self-iteration loop."""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

from sake import config
from sake.agent.memory.store import FileMemoryStore
from sake.app.commands.dispatch import CommandEntry
from sake.app.commands.types import CommandResult
from sake.evolve.candidates import CandidateError
from sake.evolve.distiller import Distiller
from sake.evolve.models import EvolutionProposal, PromotionResult, ProposalStatus
from sake.evolve.monitor import check_drift
from sake.evolve.promoter import Promoter, PromotionError
from sake.session.query import SessionQuery

if TYPE_CHECKING:
    from sake.agent.harness import AgentSession
    from sake.app.commands.router import SlashCommandRouter

EVOLVE_USAGE = (
    "Usage: /evolve <diagnose | list [status] | monitor | run | approve <proposal_id> "
    "| reject <proposal_id> [reason] | rollback <revision_id>>"
)

EVOLVE_COMMANDS: dict[str, CommandEntry] = {}


def register_evolve_commands(table: dict[str, CommandEntry]) -> None:
    """No-op kept for backward compatibility (static entry lives in ``COMMANDS``)."""
    _ = table


def evolution_dir_for(runtime: AgentSession) -> Path:
    """Resolve the machine-local evolution directory for ``runtime``."""
    sessions_dir = runtime.store.sessions_dir
    if sessions_dir.name == "sessions":
        return sessions_dir.parent / "evolution"
    return config.project_dir(runtime.workspace) / "evolution"


def _auto_promote_tier1() -> bool:
    return os.environ.get("SAKE_EVOLVE_AUTO_PROMOTE_TIER1", "").lower() in ("1", "true")


def _promoter(router: SlashCommandRouter) -> Promoter:
    runtime = router.runtime

    async def reload_extensions(_: PromotionResult) -> None:
        runtime.reload_extensions()

    memory = FileMemoryStore(config.project_dir(runtime.workspace) / "memory")
    return Promoter(
        runtime.workspace,
        evolution_dir_for(runtime),
        memory,
        on_promoted=reload_extensions,
        auto_promote_tier1=_auto_promote_tier1(),
    )


def _status(arg: str) -> ProposalStatus | None:
    try:
        return ProposalStatus(arg.lower())
    except ValueError:
        return None


def _format_proposals(proposals: list[EvolutionProposal]) -> str:
    if not proposals:
        return "No proposals."
    return "\n".join(
        f"{p.id}  {p.tier.value}  {p.status.value}  {p.title}" for p in proposals
    )


def _format_result(result: PromotionResult) -> str:
    lines = [f"{result.status.value}: {result.proposal_id} as {result.revision_id}"]
    if result.branch_name:
        lines.append(f"isolated branch {result.branch_name} (never merged or pushed)")
    if result.pr_url:
        lines.append(f"draft PR {result.pr_url}")
    if result.applied_paths:
        lines.append("applied: " + ", ".join(result.applied_paths))
    if result.requires_reload:
        lines.append("extensions reloaded")
    return "\n".join(lines)


def _format_clusters(clusters: list) -> str:
    if not clusters:
        return "No failure clusters."
    return "\n".join(
        f"{c.failure_kind.value}  tool={c.tool_name or '*'}  hits={c.hit_count}  "
        f"sessions={len(set(c.session_ids))}"
        for c in clusters
    )


async def _diagnose(router: SlashCommandRouter) -> CommandResult:
    query = SessionQuery(router.runtime.store.sessions_dir)
    return CommandResult(_format_clusters(await Distiller().cluster_failures(query)))


async def _monitor(router: SlashCommandRouter, promoter: Promoter) -> CommandResult:
    runtime = router.runtime
    if not runtime.profile or not runtime.model:
        return CommandResult("No profile or model selected; drift is not attributed.")
    query = SessionQuery(runtime.store.sessions_dir)
    alerts = await check_drift(
        query, promoter.ledger_path, profile=runtime.profile, model=runtime.model
    )
    if not alerts:
        return CommandResult(
            f"No drift detected for {runtime.profile}@{runtime.model}."
        )
    return CommandResult(
        "\n".join(
            f"{a.recommended_action}: {a.revision_id} ({a.proposal_id}) {a.detail} "
            f"over {a.sample_sessions} sessions"
            for a in alerts
        )
    )


async def _run(router: SlashCommandRouter, promoter: Promoter) -> CommandResult:
    query = SessionQuery(router.runtime.store.sessions_dir)
    distiller = Distiller()
    clusters = await distiller.cluster_failures(query)
    proposals = await distiller.distill(
        clusters, existing_ledger=await promoter.load_ledger()
    )
    if not proposals:
        return CommandResult("No proposals: no cluster met the recurrence thresholds.")
    return CommandResult(
        _format_proposals(proposals)
        + "\nDrafts need a passing Gate verdict (stage) before /evolve approve."
    )


async def handle_evolve(router: SlashCommandRouter, args: list[str]) -> CommandResult:
    """Dispatch one ``/evolve`` subcommand."""
    sub = args[0].lower() if args else ""
    rest = args[1:]
    if sub == "list":
        status = _status(rest[0]) if rest else None
        if rest and status is None:
            return CommandResult(EVOLVE_USAGE)
        proposals = await _promoter(router).list_proposals(status=status)
        return CommandResult(_format_proposals(proposals))
    if sub == "diagnose":
        return await _diagnose(router)
    if sub == "monitor":
        return await _monitor(router, _promoter(router))
    if sub == "run":
        return await _run(router, _promoter(router))
    if sub in {"approve", "reject", "rollback"} and not rest:
        return CommandResult(EVOLVE_USAGE)
    promoter = _promoter(router)
    try:
        if sub == "approve":
            return CommandResult(_format_result(await promoter.approve(rest[0])))
        if sub == "reject":
            rejected = await promoter.reject(rest[0], " ".join(rest[1:]).strip())
            return CommandResult(f"rejected: {rejected.id}")
        if sub == "rollback":
            return CommandResult(_format_result(await promoter.rollback(rest[0])))
    except (PromotionError, CandidateError) as exc:
        return CommandResult(f"/evolve {sub} failed: {exc}")
    return CommandResult(EVOLVE_USAGE)

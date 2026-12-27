"""``sake eval`` / ``sake evolve`` sub-apps; a composition root like cli_telegram."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Annotated, Any, TypeAlias, TypeVar

import typer

from sake import config
from sake.agent.memory.store import FileMemoryStore
from sake.cli_exec import register_exec_cli
from sake.eval import FileFeedbackStore, ReplayReport, run_replay_file
from sake.evolve import (
    CandidateError,
    Distiller,
    DriftAlert,
    EvolutionProposal,
    FailureCluster,
    Promoter,
    PromotionError,
    PromotionResult,
    ProposalStatus,
    check_drift,
)
from sake.session.query import SessionQuery, SessionStats

DEFAULT_REPLAY_SUITE = Path("docs/evals/replay-cases.json")
T = TypeVar("T")


def _opt(*param_decls: str, help: str) -> Any:
    return typer.Option(*param_decls, help=help)


Ws: TypeAlias = Annotated[Path, typer.Option("--workspace", help="Workspace.")]
Json: TypeAlias = Annotated[bool, typer.Option("--json", help="Print pure JSON.")]
Suite: TypeAlias = Annotated[Path, typer.Option("--suite", help="Replay JSON file.")]
Sess: TypeAlias = Annotated[str | None, _opt("--session-id", help="One session.")]
Status: TypeAlias = Annotated[str | None, _opt("--status", help="Proposal status.")]
Profile: TypeAlias = Annotated[str | None, _opt("--profile", help="Prefs fallback.")]
Model: TypeAlias = Annotated[str | None, _opt("--model", help="Prefs fallback.")]
Reason: TypeAlias = Annotated[str, _opt("--reason", help="Ledger reason.")]
Proposal: TypeAlias = Annotated[str, typer.Argument(help="Proposal to promote.")]
Revision: TypeAlias = Annotated[str, typer.Argument(help="Revision to roll back.")]

eval_app = typer.Typer(name="eval", help="Offline replay regression and session stats.")
evolve_app = typer.Typer(name="evolve", help="Diagnose failures, manage proposals.")


def register_harness_cli(app: typer.Typer) -> None:
    """Register the ``eval`` and ``evolve`` sub-apps on the main Typer app."""
    app.add_typer(eval_app, name="eval")
    app.add_typer(evolve_app, name="evolve")
    register_exec_cli(app)


def _emit(payload: Any, as_json: bool, text: str) -> None:
    typer.echo(json.dumps(payload, ensure_ascii=False, indent=2) if as_json else text)


def _run(action: Callable[[], Awaitable[T]]) -> T:
    try:
        return asyncio.run(action())
    except (PromotionError, CandidateError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc


def _promoter(ws: Path) -> Promoter:
    project = config.project_dir(ws)
    return Promoter(ws, project / "evolution", FileMemoryStore(project / "memory"))


def _lines(*parts: str) -> str:
    return "\n".join(s for s in parts if s)


def _list(items: Sequence[T], empty: str, render: Callable[[T], str]) -> str:
    return "\n".join(map(render, items)) or empty


def _emit_models(items: Sequence[Any], as_json: bool, text: str) -> None:
    _emit([i.model_dump(mode="json") for i in items], as_json, text)


def _format_replay(report: ReplayReport) -> str:
    return _lines(
        f"{report.suite_name}: {report.passed}/{report.total} passed, "
        f"{report.failed} failed in {report.duration_ms:.0f} ms",
        *(
            f"FAIL {r.scenario_id}: {'; '.join(r.failures)}"
            for r in report.results
            if not r.passed
        ),
    )


def _format_stats(s: SessionStats) -> str:
    totals = {
        k: v for k, v in s.model_dump().items() if k not in ("session_id", "by_tool")
    }
    keys = list(totals)
    return _lines(
        " ".join(f"{k}={totals[k]}" for k in keys[:5]),
        " ".join(f"{k}={totals[k]}" for k in keys[5:]),
        *(
            f"{name}: " + " ".join(f"{k}={v}" for k, v in m.items())
            for name, m in s.by_tool.items()
        ),
    )


def _format_proposals(proposals: list[EvolutionProposal]) -> str:
    return _list(
        proposals,
        "No proposals.",
        lambda p: f"{p.id}  {p.tier.value}  {p.status.value}  {p.title}",
    )


def _format_clusters(clusters: list[FailureCluster]) -> str:
    return _list(
        clusters,
        "No failure clusters.",
        lambda c: (
            f"{c.failure_kind.value}  tool={c.tool_name or '*'}  "
            f"hits={c.hit_count}  sessions={len(set(c.session_ids))}"
        ),
    )


def _format_result(result: PromotionResult) -> str:
    return _lines(
        f"{result.status.value}: {result.proposal_id} as {result.revision_id}",
        f"isolated branch {result.branch_name} (never merged or pushed)"
        if result.branch_name
        else "",
        f"draft PR {result.pr_url}" if result.pr_url else "",
        "applied: " + ", ".join(result.applied_paths) if result.applied_paths else "",
    )


def _format_alerts(
    alerts: list[DriftAlert], profile: str | None, model: str | None
) -> str:
    if not profile or not model:
        return "No profile or model selected; drift is not attributed."
    return _list(
        alerts,
        f"No drift detected for {profile}@{model}.",
        lambda a: (
            f"{a.recommended_action}: {a.revision_id} ({a.proposal_id}) "
            f"{a.detail} over {a.sample_sessions} sessions"
        ),
    )


def _status(value: str | None) -> ProposalStatus | None:
    if value is None:
        return None
    try:
        return ProposalStatus(value.lower())
    except ValueError:
        expected = ", ".join(sorted(s.value for s in ProposalStatus))
        raise typer.BadParameter(
            f"unknown status {value!r}; expected: {expected}"
        ) from None


@eval_app.command()
def replay(suite: Suite = DEFAULT_REPLAY_SUITE, as_json: Json = False) -> None:
    """Run the offline deterministic tape replay regression suite."""
    if not suite.is_file():
        raise typer.BadParameter(f"replay suite not found: {suite}")
    report = asyncio.run(run_replay_file(suite))
    _emit(report.model_dump(mode="json"), as_json, _format_replay(report))
    if report.failed:
        raise typer.Exit(1)


@eval_app.command()
def stats(ws: Ws = Path("."), session_id: Sess = None, as_json: Json = False) -> None:
    """Aggregate token, cost, tool-error, and compaction metrics."""
    sessions = config.project_dir(ws) / "sessions"
    result = asyncio.run(SessionQuery(sessions).stats(session_id=session_id))
    _emit(result.model_dump(mode="json"), as_json, _format_stats(result))


@evolve_app.command("list")
def list_proposals(
    ws: Ws = Path("."), status: Status = None, as_json: Json = False
) -> None:
    """List evolution proposals managed by the Promoter."""
    proposals = _run(lambda: _promoter(ws).list_proposals(status=_status(status)))
    _emit_models(proposals, as_json, _format_proposals(proposals))


@evolve_app.command()
def diagnose(ws: Ws = Path("."), as_json: Json = False) -> None:
    """Cluster cross-session failures from indexed sessions and feedback."""
    project = config.project_dir(ws)
    clusters = asyncio.run(
        Distiller().cluster_failures(
            SessionQuery(project / "sessions"),
            FileFeedbackStore(project / "feedback"),
        )
    )
    _emit_models(clusters, as_json, _format_clusters(clusters))


@evolve_app.command()
def monitor(
    ws: Ws = Path("."),
    profile: Profile = None,
    model: Model = None,
    as_json: Json = False,
) -> None:
    """Report failure-rate drift for live revisions of one profile@model."""
    promoter = _promoter(ws)
    prefs = config.effective_prefs(ws)
    profile = profile or prefs.profile
    model = model or prefs.model
    alerts = _run(
        lambda: check_drift(
            SessionQuery(config.project_dir(ws) / "sessions"),
            promoter.ledger_path,
            profile=profile,
            model=model,
        )
    )
    _emit_models(alerts, as_json, _format_alerts(alerts, profile, model))


@evolve_app.command()
def approve(proposal_id: Proposal, ws: Ws = Path("."), as_json: Json = False) -> None:
    """Promote a gate-passed proposal."""
    result = _run(lambda: _promoter(ws).approve(proposal_id))
    _emit(result.model_dump(mode="json"), as_json, _format_result(result))


@evolve_app.command()
def reject(
    proposal_id: Proposal,
    ws: Ws = Path("."),
    reason: Reason = "",
    as_json: Json = False,
) -> None:
    """Reject a pending proposal and start its cluster cooldown."""
    rejected = _run(lambda: _promoter(ws).reject(proposal_id, reason))
    _emit(rejected.model_dump(mode="json"), as_json, f"rejected: {rejected.id}")


@evolve_app.command()
def rollback(revision_id: Revision, ws: Ws = Path("."), as_json: Json = False) -> None:
    """Restore the pre-promotion workspace and memory state of a revision."""
    result = _run(lambda: _promoter(ws).rollback(revision_id))
    _emit(result.model_dump(mode="json"), as_json, _format_result(result))


class LiveEvolveHandler:
    """Adapter bridging the local Web Control Plane to Promoter and check_drift."""

    def __init__(self, workspace: Path) -> None:
        self._workspace = workspace.resolve()

    async def approve(self, proposal_id: str) -> object:
        return await _promoter(self._workspace).approve(proposal_id)

    async def reject(self, proposal_id: str, reason: str) -> object:
        return await _promoter(self._workspace).reject(proposal_id, reason)

    async def rollback(self, revision_id: str) -> object:
        return await _promoter(self._workspace).rollback(revision_id)

    async def check_drift(self) -> list[dict[str, Any]]:
        promoter = _promoter(self._workspace)
        prefs = config.effective_prefs(self._workspace)
        alerts = await check_drift(
            SessionQuery(config.project_dir(self._workspace) / "sessions"),
            promoter.ledger_path,
            profile=prefs.profile,
            model=prefs.model,
        )
        return [alert.model_dump(mode="json") for alert in alerts]

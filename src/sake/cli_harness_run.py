"""Typer CLI for the local harness."""

import asyncio
from pathlib import Path
from typing import Annotated

import typer

from sake.auth import current_client
from sake.capability.harness_adapter import (
    AgentSessionHarnessAdapter,
    HarnessAgentError,
)
from sake.capability.workflow import (
    HarnessRunConfig,
    UnsupportedExecutionError,
    run_harness,
)

app = typer.Typer(help="Run the local agent harness.", no_args_is_help=True)


@app.command("run")
def run_command(
    goal_text: Annotated[
        str | None,
        typer.Argument(help="Inline goal text."),
    ] = None,
    goal: Annotated[
        Path | None,
        typer.Option("--goal", help="Path to a goal file."),
    ] = None,
    verify: Annotated[
        list[str] | None,
        typer.Option("--verify", help="Verification command. Repeatable."),
    ] = None,
    branch: Annotated[
        str | None,
        typer.Option("--branch", help="Task branch to create or use."),
    ] = None,
    base_branch: Annotated[
        str,
        typer.Option("--base-branch", help="PR base branch."),
    ] = "main",
    repo_root: Annotated[
        Path | None,
        typer.Option("--repo-root", help="Repository root."),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Plan only; do not execute edits."),
    ] = False,
    allow_unverified: Annotated[
        bool,
        typer.Option("--allow-unverified", help="Allow no verification commands."),
    ] = False,
    no_push: Annotated[
        bool,
        typer.Option("--no-push", help="Stop after local commit."),
    ] = False,
    draft_pr: Annotated[
        bool,
        typer.Option("--draft-pr/--no-draft-pr", help="Create a draft PR after push."),
    ] = True,
) -> None:
    """Run a harness task from inline goal text or a goal file."""
    if goal is None and goal_text is None:
        raise typer.BadParameter("provide inline goal text or --goal")
    config = HarnessRunConfig(
        goal=str(goal if goal is not None else goal_text),
        repo_root=repo_root or Path.cwd(),
        base_branch=base_branch,
        branch=branch,
        verify_commands=verify or [],
        dry_run=dry_run,
        no_push=no_push,
        draft_pr=draft_pr,
        allow_unverified=allow_unverified,
    )
    if dry_run:
        typer.echo(asyncio.run(run_harness(config)).model_dump_json())
        return
    try:
        provider = current_client()
    except RuntimeError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    try:
        result = asyncio.run(
            run_harness(config, agent=AgentSessionHarnessAdapter(provider=provider))
        )
    except (UnsupportedExecutionError, HarnessAgentError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(result.model_dump_json())

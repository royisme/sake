"""``/feedback`` and ``/stats`` slash-command handlers."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

from sake import config
from sake.app.commands.dispatch import CommandEntry
from sake.app.commands.types import CommandResult
from sake.eval.feedback import FeedbackRecord, FileFeedbackStore
from sake.session.query import SessionQuery, SessionStats

if TYPE_CHECKING:
    from sake.agent.harness import AgentSession
    from sake.app.commands.router import SlashCommandRouter

_FEEDBACK_USAGE = "Usage: /feedback <good|bad> [note] [--hint <h>] [--entry <id>]"

FEEDBACK_COMMANDS: dict[str, CommandEntry] = {}


def register_feedback_commands(table: dict[str, CommandEntry]) -> None:
    """No-op kept for backward compatibility (static entries live in ``COMMANDS``)."""
    _ = table


def feedback_dir_for(runtime: AgentSession) -> Path:
    """Resolve the out-of-band feedback directory for ``runtime``."""
    sessions_dir = runtime.store.sessions_dir
    if sessions_dir.name == "sessions":
        return sessions_dir.parent / "feedback"
    return config.project_dir(runtime.workspace) / "feedback"


def _parse_feedback_args(
    args: list[str],
) -> tuple[Literal["good", "bad"], int | None, str | None, str] | None:
    if not args:
        return None
    rating = args[0].lower()
    if rating not in ("good", "bad"):
        return None
    entry_id: int | None = None
    hint: str | None = None
    note_parts: list[str] = []
    idx = 1
    while idx < len(args):
        token = args[idx]
        if token == "--hint" and idx + 1 < len(args):
            hint = args[idx + 1]
            idx += 2
        elif token == "--entry" and idx + 1 < len(args) and args[idx + 1].isdigit():
            entry_id = int(args[idx + 1])
            idx += 2
        else:
            note_parts.append(token)
            idx += 1
    return (
        cast(Literal["good", "bad"], rating),
        entry_id,
        hint,
        " ".join(note_parts).strip(),
    )


async def handle_feedback(router: SlashCommandRouter, args: list[str]) -> CommandResult:
    """Persist human feedback out-of-band from live inference context."""
    parsed = _parse_feedback_args(args)
    if parsed is None:
        return CommandResult(_FEEDBACK_USAGE)
    rating, entry_id, hint, note = parsed
    session_id = router.active_session_id or router.runtime.record.meta.id
    store = FileFeedbackStore(feedback_dir_for(router.runtime))
    saved = await store.append(
        FeedbackRecord(
            session_id=session_id,
            entry_id=entry_id,
            rating=rating,
            note=note,
            taxonomy_hint=hint,
        )
    )
    suffix = f" ({saved.note})" if saved.note else ""
    return CommandResult(f"Feedback recorded [{saved.rating}] for {session_id}{suffix}")


async def handle_stats(router: SlashCommandRouter, args: list[str]) -> CommandResult:
    """Render aggregated session telemetry and tool-reliability statistics."""
    target_id: str | None
    if args and args[0] in ("--all", "all"):
        target_id = None
    elif args:
        target_id = args[0]
    else:
        target_id = router.active_session_id or router.runtime.record.meta.id
    query = SessionQuery(router.runtime.store.sessions_dir)
    stats = await query.stats(session_id=target_id)
    return CommandResult(_format_stats(stats))


def _format_stats(stats: SessionStats) -> str:
    scope = stats.session_id or f"all ({stats.session_count} sessions)"
    lines = [
        f"Session stats ({scope})",
        f"  LLM calls: {stats.llm_calls} | avg steps: {stats.avg_steps}",
        (
            f"  Tokens: prompt={stats.prompt_tokens:,} cached={stats.cached_tokens:,} "
            f"completion={stats.completion_tokens:,} | cost=${stats.total_cost_usd:.6f}"
        ),
        (
            f"  Tools: {stats.tool_calls} calls, {stats.tool_errors} errors "
            f"({stats.tool_error_rate * 100:.1f}%), "
            f"loop_gate_hits={stats.loop_gate_hits}"
        ),
        f"  Context ops: compactions={stats.compactions}, prunes={stats.prunes}",
    ]
    for tool_name, info in list(stats.by_tool.items())[:8]:
        calls = int(info["calls"])
        errors = int(info["errors"])
        rate = float(info["error_rate"]) * 100
        lines.append(f"  - {tool_name}: {calls} calls, {errors} errors ({rate:.1f}%)")
    return "\n".join(lines)

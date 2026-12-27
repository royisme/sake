"""Repeated failing tool-call detection and redirect formatting for the agent loop."""

from sake.agent.tools import ToolResult

_SUMMARY_LIMIT = 240


def _is_progress(result: ToolResult) -> bool:
    return result.status == "ok" or (
        result.tool_name == "bash" and result.metadata.get("exit_code") is not None
    )


def _streak_key(tool_name: str, status: str) -> str:
    return f"{tool_name}:{status}"


def _clear_tool_keys(mapping: dict[str, int], tool_name: str) -> None:
    prefix = f"{tool_name}:"
    for key in [k for k in mapping if k.startswith(prefix)]:
        mapping.pop(key, None)


def _summarize_content(text: str, limit: int = _SUMMARY_LIMIT) -> str:
    compact = " ".join((text or "").split())
    if len(compact) <= limit:
        return compact
    return f"{compact[:limit]}…"


def clear_progressed_redirects(
    results: list[ToolResult],
    failure_streaks: dict[str, int],
    redirect_counts: dict[str, int],
) -> None:
    """Drop redirect counters for tools that made progress or cleared their streak."""
    for result in results:
        if _is_progress(result):
            _clear_tool_keys(redirect_counts, result.tool_name)
    for key in [k for k in redirect_counts if k not in failure_streaks]:
        redirect_counts.pop(key, None)


def collect_tripped_streaks(
    results: list[ToolResult],
    failure_streaks: dict[str, int],
    threshold: int,
) -> list[tuple[ToolResult, int]]:
    """Update per-(tool, status) streaks and return all buckets at or above threshold.

    A batch with any successful call clears stale streaks for tools that did not
    fail in this batch. Distinct statuses for the same tool are tracked in
    independent buckets without deleting sibling buckets, so alternating error
    classes still accumulate until a tool succeeds or the user intervenes.

    ``threshold == 0`` disables the gate.
    """
    if threshold == 0:
        return []

    has_progress = any(_is_progress(result) for result in results)
    if has_progress:
        failed_tools = {
            result.tool_name for result in results if not _is_progress(result)
        }
        for key in list(failure_streaks):
            owner = key.rsplit(":", 1)[0]
            if owner not in failed_tools:
                failure_streaks.pop(key, None)

    last_failure: dict[str, ToolResult] = {}
    for result in results:
        tool = result.tool_name
        if _is_progress(result):
            _clear_tool_keys(failure_streaks, tool)
            last_failure = {
                k: v for k, v in last_failure.items() if not k.startswith(f"{tool}:")
            }
            continue
        key = _streak_key(tool, result.status)
        failure_streaks[key] = failure_streaks.get(key, 0) + 1
        last_failure[key] = result

    return [
        (result, count)
        for key, result in last_failure.items()
        if (count := failure_streaks.get(key, 0)) >= threshold
    ]


def update_failure_streaks(
    results: list[ToolResult],
    failure_streaks: dict[str, int],
    threshold: int,
) -> tuple[ToolResult, int] | None:
    """Update streaks and return the first tripped ``(result, count)``, else None."""
    tripped = collect_tripped_streaks(results, failure_streaks, threshold)
    return tripped[0] if tripped else None


def format_loop_gate_redirect(result: ToolResult, count: int) -> str:
    """Build a corrective user-turn redirect before hard-stopping the loop."""
    summary = _summarize_content(result.content)
    return (
        f"[loop-guard] Tool '{result.tool_name}' failed {count} times in a row "
        f"(status={result.status}). Last error: {summary}. "
        "Do not repeat the same failing call; change your approach, fix the "
        "arguments, or explain the blocker to the user."
    )


def format_loop_gate_error(result: ToolResult, count: int) -> str:
    """Format the terminal error shown when the loop gate stops execution."""
    summary = _summarize_content(result.content)
    return (
        f"loop_gate: tool '{result.tool_name}' failed {count} times in a row "
        f"({result.status}) — {summary}"
    )

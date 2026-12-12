"""Repeated failing tool-call detection for the agent loop."""

from sake.agent.tools import ToolResult


def update_failure_streaks(
    results: list[ToolResult],
    failure_streaks: dict[str, int],
    threshold: int,
) -> tuple[ToolResult, int] | None:
    """Update per-tool failure streaks; return the failure that trips the gate.

    A tool that fails ``threshold`` times in a row — with **any** arguments —
    trips the gate; one successful call of that tool clears its streak.

    Keying on the tool name rather than the exact arguments is deliberate: real
    session tapes showed a model fighting a tool schema by varying one argument
    key on every retry (``cmd`` vs ``command``), which a per-argument signature
    can never accumulate. Per-tool streaks also still catch a model that
    alternates between two failing tools, because an interleaved failure of
    another tool does not reset this tool's streak.

    ``threshold == 0`` disables the gate.
    """
    if threshold == 0:
        return None
    for result in results:
        tool = result.tool_name
        if result.status == "ok":
            failure_streaks.pop(tool, None)
            continue
        count = failure_streaks.get(tool, 0) + 1
        failure_streaks[tool] = count
        if count >= threshold:
            return result, count
    return None

"""Turn/step state records, state machine, and plain-text summaries."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Any

from rich.cells import cell_len

from sake.agent.runtime.compaction.extract import completed_file_effects


class TurnState(StrEnum):
    """Lifecycle state of one user turn."""

    IDLE = "idle"
    THINKING = "thinking"
    RUNNING = "running"
    AWAITING = "awaiting"
    DONE = "done"
    FAILED = "failed"
    INTERRUPTED = "interrupted"


class StepState(StrEnum):
    """Lifecycle state of one tool step within a turn."""

    QUEUED = "queued"
    RUNNING = "running"
    AWAITING = "awaiting"
    DONE = "done"
    FAILED = "failed"
    INTERRUPTED = "interrupted"
    DENIED = "denied"


@dataclass
class StepRecord:
    """One tool call within a turn."""

    call_id: str
    tool_name: str
    args_summary: str
    state: StepState = StepState.RUNNING
    started_at: float = 0.0
    duration_s: float | None = None
    exit_code: int | None = None
    line_count: int | None = None
    output_lines: list[str] = field(default_factory=list)
    full_output: str = ""
    error_reason: str | None = None
    wrote_file: str | None = None
    dispatch_count: int | None = None
    progress_lines: list[str] = field(default_factory=list)
    diff: dict[str, Any] | None = None


@dataclass
class TurnRecord:
    """One user prompt and everything the agent did in response."""

    turn_number: int
    user_prompt: str
    started_wall: str
    started_at: float
    duration_s: float | None = None
    state: TurnState = TurnState.THINKING
    token_in: int = 0
    token_out: int = 0
    thinking_text: str = ""
    thinking_started_at: float | None = None
    thinking_duration_s: float | None = None
    steps: list[StepRecord] = field(default_factory=list)
    answer_text: str = ""
    files_written: list[str] = field(default_factory=list)
    failed_error: str | None = None
    failed_stderr: str | None = None


def truncate_cols(text: str, max_cols: int) -> str:
    """Truncate to at most ``max_cols`` terminal cells, ending with ``…``."""
    if max_cols <= 0:
        return ""
    if cell_len(text) <= max_cols:
        return text
    if max_cols == 1:
        return "…"
    out: list[str] = []
    used = 0
    for char in text:
        width = cell_len(char)
        if used + width > max_cols - 1:
            break
        out.append(char)
        used += width
    return "".join(out) + "…"


def first_line_summary(text: str, max_cols: int = 44) -> str:
    """Return the first non-empty line, truncated to ``max_cols`` cells."""
    for line in text.splitlines():
        if stripped := line.strip():
            return truncate_cols(stripped, max_cols)
    return ""


_READ_ONLY_TOOLS = frozenset(
    {"read", "glob", "grep", "find", "skill", "list", "search"}
)


def interrupted_summary(turn: TurnRecord) -> str:
    """Summarize what an interrupted turn kept and wrote."""
    done_count = sum(1 for step in turn.steps if step.state is StepState.DONE)
    total = len(turn.steps)
    if turn.files_written:
        written = len(turn.files_written)
        unit = "file" if written == 1 else "files"
        return f"Kept {done_count}/{total} steps · wrote {written} {unit}"
    for step in turn.steps:
        if step.tool_name.lower() not in _READ_ONLY_TOOLS:
            return (
                f"Kept {done_count}/{total} steps · may have changes ({step.tool_name})"
            )
    return f"Kept {done_count}/{total} steps · no files written"


def step_counts_summary(steps: Sequence[StepRecord]) -> str:
    """Count steps per tool in first-seen order."""
    counts: dict[str, int] = {}
    for step in steps:
        counts[step.tool_name] = counts.get(step.tool_name, 0) + 1
    return " · ".join(f"{name} ×{count}" for name, count in counts.items())  # noqa: RUF001


def extract_wrote_file(tool_name: str, arguments: dict[str, Any]) -> str | None:
    """Return the written path for ``write``/``edit`` tools, else ``None``."""
    if tool_name.lower() not in {"write", "edit"}:
        return None
    for key in ("path", "file_path"):
        value = arguments.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return None


def _single_line(value: object, limit: int = 60) -> str:
    text = " ".join(str(value).split())
    return truncate_cols(text, limit) if cell_len(text) > limit else text


def summarize_tool_args(tool_name: str, arguments: dict[str, Any]) -> str:
    """Return a concise one-line argument summary for a step row."""
    name = tool_name.lower()
    if name == "bash":
        return _single_line(arguments.get("cmd") or arguments.get("command") or "", 120)
    if name in {"read", "write", "edit"}:
        target = arguments.get("path") or arguments.get("file_path") or ""
        if not isinstance(target, str) or not target:
            return ""
        start, end, offset = (
            arguments.get("start_line"),
            arguments.get("end_line"),
            arguments.get("offset"),
        )
        suffix = (
            f":{start}-{end}"
            if start is not None and end is not None
            else f":{start}"
            if start is not None
            else f":{offset}"
            if offset is not None
            else ""
        )
        return f"{target}{suffix}"
    if name == "skill":
        parts = [
            str(arguments[k])
            for k in ("action", "name", "skill")
            if isinstance(arguments.get(k), str) and arguments[k].strip()
        ]
        if parts:
            return " ".join(parts)
        if isinstance(arguments.get("command"), str):
            return _single_line(arguments["command"], 120)
    items = [
        (k, v)
        for k, v in arguments.items()
        if v is not None and not isinstance(v, (dict, list))
    ][:5]
    return " ".join(f"{k}={_single_line(v)}" for k, v in items)


def _now(value: float | None) -> float:
    return time.monotonic() if value is None else value


class TurnStateMachine:
    """Track the current turn, its steps, and archived history."""

    def __init__(self, context_warn_threshold: float = 0.8) -> None:
        self.state: TurnState = TurnState.IDLE
        self._state_before_awaiting: TurnState | None = None
        self.current_turn: TurnRecord | None = None
        self.history: list[TurnRecord] = []
        self.turn_count: int = 0
        self.ctx_pct: float | None = None
        self.context_warn_threshold: float = context_warn_threshold

    @property
    def context_warn(self) -> bool:
        return (
            self.ctx_pct is not None
            and self.ctx_pct >= self.context_warn_threshold * 100
        )

    def start_turn(
        self, prompt: str, *, now: float | None = None, wall_time: str | None = None
    ) -> TurnRecord:
        """Archive any current turn and begin a new ``THINKING`` turn."""
        if self.current_turn is not None:
            self.history.append(self.current_turn)
        self.turn_count += 1
        turn = TurnRecord(
            self.turn_count,
            prompt,
            wall_time or datetime.now().strftime("%H:%M"),
            _now(now),
        )
        self.current_turn, self.state = turn, TurnState.THINKING
        return turn

    def on_thinking(self, delta: str, *, now: float | None = None) -> None:
        if self.current_turn is None:
            self.state = TurnState.THINKING
            return
        if self.current_turn.thinking_started_at is None:
            self.current_turn.thinking_started_at = _now(now)
        self.current_turn.thinking_text += delta
        self.state = TurnState.THINKING
        self.current_turn.state = TurnState.THINKING

    def finish_thinking(self, *, now: float | None = None) -> None:
        turn = self.current_turn
        if (
            turn is not None
            and turn.thinking_started_at is not None
            and turn.thinking_duration_s is None
        ):
            turn.thinking_duration_s = max(0.0, _now(now) - turn.thinking_started_at)

    def start_step(
        self,
        call_id: str,
        tool_name: str,
        args_summary: str,
        *,
        now: float | None = None,
    ) -> StepRecord:
        """Finish thinking and append a ``RUNNING`` step."""
        self.finish_thinking(now=now)
        turn = self.current_turn or self.start_turn("")
        step = StepRecord(call_id, tool_name, args_summary, started_at=_now(now))
        turn.steps.append(step)
        self.state = TurnState.RUNNING
        turn.state = TurnState.RUNNING
        return step

    def _find_step(self, call_id: str) -> StepRecord | None:
        if self.current_turn is None:
            return None
        return next((s for s in self.current_turn.steps if s.call_id == call_id), None)

    def _latest_step(self, states: tuple[StepState, ...]) -> StepRecord | None:
        if self.current_turn is None:
            return None
        return next(
            (s for s in reversed(self.current_turn.steps) if s.state in states), None
        )

    def update_step_output(self, call_id: str, chunk: str) -> StepRecord | None:
        """Append streamed output, refreshing the last-3-lines tail buffer."""
        step = self._find_step(call_id)
        if step is None:
            return None
        prev_output = step.full_output
        if step.line_count is None:
            step.line_count = len(prev_output.splitlines()) if prev_output else 0
        step.full_output += chunk
        if chunk:
            chunk_lines = chunk.splitlines()
            continues = bool(prev_output) and prev_output[-1] not in "\n\r"
            if continues:
                step.line_count += max(0, len(chunk_lines) - 1)
            else:
                step.line_count += len(chunk_lines)
            candidates = list(step.output_lines)
            rest = chunk_lines
            if continues and chunk_lines:
                last_prev = prev_output.rsplit("\n", 1)[-1].rsplit("\r", 1)[-1]
                merged = (last_prev + chunk_lines[0]).rstrip()
                rest = chunk_lines[1:]
                if merged.strip():
                    if last_prev.strip() and candidates:
                        candidates[-1] = merged
                    else:
                        candidates.append(merged)
            candidates.extend(ln.rstrip() for ln in rest if ln.strip())
            step.output_lines = [ln for ln in candidates if ln.strip()][-3:]
        return step

    def enter_awaiting(self, call_id: str | None = None) -> None:
        """Move the turn (and matching/latest running step) to awaiting."""
        step = self._find_step(call_id) if call_id is not None else None
        step = step or self._latest_step((StepState.RUNNING,))
        if step is not None:
            step.state = StepState.AWAITING
        if self.state is not TurnState.AWAITING:
            self._state_before_awaiting = self.state
        self.state = TurnState.AWAITING
        if self.current_turn is not None:
            self.current_turn.state = TurnState.AWAITING

    def leave_awaiting(
        self, *, denied: bool = False, call_id: str | None = None
    ) -> None:
        step = self._find_step(call_id) if call_id is not None else None
        step = step or self._latest_step((StepState.AWAITING,))
        if step is None and call_id is None:
            step = self._latest_step((StepState.RUNNING,))
        if step is not None:
            step.state = StepState.DENIED if denied else StepState.RUNNING
        prior = self._state_before_awaiting
        self._state_before_awaiting = None
        turn = self.current_turn
        has_running = turn is not None and any(
            s.state is StepState.RUNNING for s in turn.steps
        )
        if denied and prior is TurnState.RUNNING and not has_running:
            self.state = TurnState.THINKING
        elif prior is not None:
            self.state = TurnState.RUNNING if has_running else prior
        else:
            self.state = (
                TurnState.RUNNING
                if self._latest_step((StepState.RUNNING, StepState.AWAITING))
                else TurnState.THINKING
            )
        if turn is not None:
            turn.state = self.state

    def finish_step(
        self,
        call_id: str,
        *,
        ok: bool,
        exit_code: int | None = None,
        line_count: int | None = None,
        full_output: str = "",
        duration_s: float | None = None,
        error_reason: str | None = None,
        wrote_file: str | None = None,
        diff: dict[str, Any] | None = None,
        now: float | None = None,
    ) -> StepRecord | None:
        """Mark a step done/failed and record any file it wrote."""
        step = self._find_step(call_id)
        if step is None:
            return None
        step.state = StepState.DONE if ok else StepState.FAILED
        if exit_code is not None:
            step.exit_code = exit_code
        if error_reason is not None:
            step.error_reason = error_reason
        if full_output:
            step.full_output = full_output
            step.output_lines = [
                ln.rstrip() for ln in full_output.splitlines() if ln.strip()
            ][-3:]
            step.line_count = (
                line_count if line_count is not None else len(full_output.splitlines())
            )
        elif line_count is not None:
            step.line_count = line_count
        step.duration_s = (
            duration_s
            if duration_s is not None
            else max(0.0, now - step.started_at)
            if now is not None and step.started_at
            else step.duration_s
        )
        if wrote_file:
            step.wrote_file = wrote_file
            if (
                self.current_turn is not None
                and wrote_file not in self.current_turn.files_written
            ):
                self.current_turn.files_written.append(wrote_file)
        if diff is not None:
            step.diff = diff
        return step

    def record_effects(self, metadata: dict[str, Any]) -> None:
        """Add the files a ``run_code`` receipt proves were written."""
        written = self.current_turn.files_written if self.current_turn else []
        for _, path in completed_file_effects(metadata):
            if path not in written:
                written.append(path)

    def _duration(self, duration_s: float | None, now: float | None) -> float | None:
        if duration_s is not None:
            return duration_s
        if self.current_turn is None or now is None:
            return self.current_turn.duration_s if self.current_turn else None
        return max(0.0, now - self.current_turn.started_at)

    def _settle_steps(self, state: StepState) -> None:
        if self.current_turn is None:
            return
        for step in self.current_turn.steps:
            if step.state in (StepState.RUNNING, StepState.QUEUED, StepState.AWAITING):
                step.state = state

    def complete_turn(
        self,
        *,
        token_in: int = 0,
        token_out: int = 0,
        answer_text: str = "",
        duration_s: float | None = None,
        now: float | None = None,
    ) -> TurnRecord | None:
        """Mark the current turn done with final metrics."""
        turn = self.current_turn
        if turn is None:
            return None
        self.finish_thinking(now=now)
        self._settle_steps(StepState.DONE)
        turn.state = self.state = TurnState.DONE
        if token_in:
            turn.token_in = token_in
        if token_out:
            turn.token_out = token_out
        if answer_text:
            turn.answer_text = answer_text
        turn.duration_s = self._duration(duration_s, now)
        return turn

    def fail_turn(
        self, error: str, *, stderr: str = "", now: float | None = None
    ) -> TurnRecord | None:
        """Mark the current turn failed, paused for user action."""
        turn = self.current_turn
        if turn is None:
            return None
        self._settle_steps(StepState.FAILED)
        turn.state = self.state = TurnState.FAILED
        turn.failed_error, turn.failed_stderr = error, stderr
        turn.duration_s = self._duration(None, now)
        return turn

    def interrupt_turn(self, *, now: float | None = None) -> TurnRecord | None:
        """Interrupt active steps and mark the turn interrupted."""
        turn = self.current_turn
        self.state = TurnState.INTERRUPTED
        if turn is None:
            return None
        self._settle_steps(StepState.INTERRUPTED)
        turn.state = TurnState.INTERRUPTED
        turn.duration_s = self._duration(None, now)
        return turn

    def set_context_usage(self, ctx_pct: float | None) -> None:
        self.ctx_pct = ctx_pct

    def reset(self) -> None:
        self._state_before_awaiting = None
        self.current_turn = None
        self.history, self.turn_count, self.ctx_pct = [], 0, None
        self.state = TurnState.IDLE


__all__ = [
    "StepRecord",
    "StepState",
    "TurnRecord",
    "TurnState",
    "TurnStateMachine",
    "extract_wrote_file",
    "first_line_summary",
    "interrupted_summary",
    "step_counts_summary",
    "summarize_tool_args",
    "truncate_cols",
]

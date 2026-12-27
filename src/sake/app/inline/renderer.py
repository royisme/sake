"""Primary-buffer Rich renderer: turn chrome, streamed Markdown, and tool records."""

from __future__ import annotations

import json
import time
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rich.cells import cell_len, chop_cells
from rich.console import Console, Group, RenderableType
from rich.live import Live
from rich.markdown import Markdown
from rich.text import Text

from sake.agent.runtime.tape import InMemoryTape, TapeEntryKind
from sake.agent.runtime.tool_events import ToolEvent
from sake.app.inline.diff_format import (
    INLINE_EXPANDED_LINES,
    INLINE_PREVIEW_LINES,
    detail_arguments,
    render_diff_lines,
)
from sake.app.inline.reveal import InlineReveal
from sake.app.motion.env import motion_disabled
from sake.app.tape_replay import recorded_response_errors
from sake.provider.types.stream import StreamEvent

_SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
_PREVIEW_LINES = 12
_TAIL_LINES = 3
_ERROR_LINES = 4
_TARGET_KEYS = ("path", "file_path", "command", "pattern", "query", "url")


@dataclass(frozen=True)
class ToolRecord:
    """One finished tool call, kept for ``Ctrl+O`` / ``/expand`` replay."""

    tool_call_id: str
    tool_name: str
    arguments: dict[str, Any]
    status: str
    content: str
    metadata: dict[str, Any]
    duration_s: float | None


def _duration(seconds: float) -> str:
    return f"{round(seconds * 1000)}ms" if seconds < 1 else f"{seconds:.1f}s"


def _spinner() -> str:
    return _SPINNER[int(time.monotonic() * 12) % len(_SPINNER)]


def _clip(text: str, width: int = 60) -> str:
    return text if len(text) <= width else f"{text[: width - 1]}…"


def _clip_cells(text: str, width: int) -> str:
    if cell_len(text) <= width:
        return text
    if width <= 0:
        return ""
    return f"{chop_cells(text, width - 1)[0]}…" if width > 1 else "…"


def _welcome_head(
    version: str,
    workspace: str | None,
    branch: str | None,
    limit: int,
) -> Text:
    head = Text("sake ", style="bold")
    head.append(version, style="dim")
    ws_name = (Path(workspace).name or workspace) if workspace else ""
    branch_label = f" ({branch})" if branch else ""
    ws_label = f" · {ws_name}" if ws_name else ""
    if cell_len(f"sake {version}{ws_label}{branch_label}") <= limit:
        if ws_label:
            head.append(ws_label, style="dim")
        if branch_label:
            head.append(branch_label, style="dim")
        return head
    if ws_name and branch_label:
        rem = limit - cell_len(f"sake {version}")
        ws_budget = rem - cell_len(" · ") - cell_len(branch_label)
        if ws_budget >= 2:
            head.append(f" · {_clip_cells(ws_name, ws_budget)}", style="dim")
            head.append(branch_label, style="dim")
            return head
        head.append(branch_label, style="dim")
        head.truncate(limit, overflow="ellipsis")
        return head
    if ws_label:
        head.append(ws_label, style="dim")
    if branch_label:
        head.append(branch_label, style="dim")
    head.truncate(limit, overflow="ellipsis")
    return head


def _tool_target(tool_name: str, arguments: dict[str, Any]) -> str:
    for key in _TARGET_KEYS:
        value = arguments.get(key)
        if isinstance(value, str) and value.strip():
            head = value.strip().splitlines()[0]
            return f"$ {head}" if tool_name == "bash" else head
    return ""


def _tool_detail(record: ToolRecord) -> str:
    if "exit_code" in record.metadata:
        return f"exit {record.metadata['exit_code']}"
    diff = record.metadata.get("diff")
    if isinstance(diff, Mapping):
        return f"+{diff.get('added', 0)} -{diff.get('removed', 0)}"
    if record.tool_name == "read" and record.content:
        return f"{len(record.content.splitlines())} lines"
    return ""


def _summary(record: ToolRecord) -> Text:
    ok = record.status == "ok"
    line = Text("✓ " if ok else "✗ ", style="green" if ok else "red")
    line.append(record.tool_name, style="bold")
    target = _tool_target(record.tool_name, record.arguments)
    if target:
        line.append(f" {_clip(target)}", style="dim")
    detail = _tool_detail(record)
    if detail:
        line.append(f" · {detail}", style="dim")
    if record.duration_s is not None:
        line.append(f" · {_duration(record.duration_s)}", style="dim")
    return line


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = [
            part["text"]
            for part in content
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        ]
        return "\n".join(parts).strip()
    return ""


def _response_text(response: Any) -> str:
    choices = getattr(response, "choices", None) or ()
    if not choices:
        return ""
    message = getattr(choices[0], "message", None)
    return _content_text(getattr(message, "content", None))


class InlineRenderer:
    """Render one inline turn: transient Live block plus committed scrollback blocks."""

    def __init__(self, console: Console | None = None) -> None:
        self.console = console if console is not None else Console()
        self._records: list[ToolRecord] = []
        self._live: Live | None = None
        self._live_suspended = False
        self._was_live_before_suspend = False
        self._text: list[str] = []
        self._reveal = InlineReveal(self._text)
        self._emitted_text = False
        self._turn_emitted_text = False
        self._last_committed_text = ""
        self._last_error: str | None = None
        self._thinking_since: float | None = None
        self._pending: dict[str, Any] | None = None
        self._tail: deque[str] = deque(maxlen=_TAIL_LINES)
        self._interrupt_hint: str | None = None

    @property
    def _reveal_buffer(self) -> InlineReveal | None:
        return self._reveal if self._reveal.active else None

    @property
    def tool_records(self) -> list[ToolRecord]:
        """Every tool call finished in this session, oldest first."""
        return list(self._records)

    @property
    def turn_emitted_text(self) -> bool:
        """Whether any assistant text has been committed during the current turn."""
        return self._turn_emitted_text

    @property
    def last_committed_text(self) -> str:
        """Most recent assistant Markdown committed in the current turn."""
        return self._last_committed_text

    @property
    def last_error(self) -> str | None:
        """Most recent error line printed in the current turn."""
        return self._last_error

    def clear_records(self) -> None:
        """Discard recorded tool calls (called on ``/clear`` and session switches)."""
        self._records.clear()

    def suspend_live(self) -> None:
        """Pause transient Live updates while an interactive picker owns the TTY."""
        self._was_live_before_suspend = self._live is not None
        self._live_suspended = True
        self._stop_live()

    def resume_live(self) -> None:
        """Resume transient Live updates after an interactive picker finishes."""
        self._live_suspended = False
        has_transient = (
            self._pending is not None
            or bool(self._text)
            or self._reveal.active
            or self._thinking_since is not None
        )
        if self._was_live_before_suspend and has_transient:
            self._refresh()
        self._was_live_before_suspend = False

    def _stop_live(self) -> None:
        if self._live is not None:
            self._live.stop()
            self._live = None

    def _refresh(self) -> None:
        if self._live_suspended:
            return
        if self._live is None:
            self._live = Live(
                console=self.console,
                transient=True,
                refresh_per_second=12,
                get_renderable=self._live_block,
            )
            self._live.start()
        self._live.refresh()

    def _live_block(self) -> RenderableType:
        self._reveal.tick()
        blocks: list[RenderableType] = []
        if self._pending is not None:
            head = Text(f"{_spinner()} ")
            head.append(str(self._pending["name"]), style="bold")
            target = _tool_target(
                str(self._pending["name"]), self._pending["arguments"]
            )
            if target:
                head.append(f" {_clip(target)}", style="dim")
            head.append(f" {_duration(time.monotonic() - self._pending['started'])}")
            blocks.append(head)
            blocks.extend(Text(line, style="dim") for line in self._tail)
        elif self._text:
            blocks.append(Markdown("".join(self._text[-_PREVIEW_LINES:])))
        elif self._thinking_since is not None:
            elapsed = _duration(time.monotonic() - self._thinking_since)
            blocks.append(Text(f"{_spinner()} thinking… {elapsed}", style="dim"))
        if self._interrupt_hint:
            blocks.append(Text(self._interrupt_hint, style="dim"))
        return Group(*blocks) if blocks else Text("")

    def _commit_text(self) -> None:
        self._stop_live()
        self._reveal.flush()
        text = "".join(self._text).strip()
        self._text.clear()
        self._thinking_since = None
        if text:
            self.console.print(Markdown(text))
            self._emitted_text = True
            self._turn_emitted_text = True
            self._last_committed_text = text

    def print_assistant(self, text: str) -> None:
        """Commit an assistant Markdown block directly into primary scrollback."""
        stripped = text.strip()
        if not stripped:
            return
        self._thinking_since = None
        self._stop_live()
        self.console.print(Markdown(stripped))
        self._emitted_text = True
        self._turn_emitted_text = True
        self._last_committed_text = stripped

    def print_welcome(
        self,
        version: str,
        *,
        workspace: str | None = None,
        branch: str | None = None,
        model: str | None = None,
    ) -> None:
        """Print the crisp two-line frameless header into primary scrollback."""
        limit = min(44, self.console.width) if self.console.width < 80 else 72
        self.console.print(_welcome_head(version, workspace, branch, limit))
        second = Text()
        if model:
            second.append(model, style="bold")
            second.append(" · ", style="dim")
        second.append("/help · Esc×2 interrupt", style="dim")  # noqa: RUF001
        second.truncate(limit, overflow="ellipsis")
        self.console.print(second)

    def print_user(self, text: str) -> None:
        """Print a submitted user prompt with an accent caret."""
        self.console.print(Text.assemble(("› ", "cyan bold"), text))  # noqa: RUF001

    def print_system(self, text: str) -> None:
        """Print a muted system notice."""
        self.console.print(Text(text, style="dim"))

    def print_error(self, text: str) -> None:
        """Print a red error notice."""
        self._last_error = text
        self.console.print(Text(f"✗ {text}", style="red"))

    def print_goodbye(self, title: str | None, session_id: str | None) -> None:
        """Print the compact exit line."""
        line = Text(title, style="bold") if title else Text()
        if session_id:
            line.append(" · " if title else "", style="dim")
            line.append(f"session {session_id[:8]}", style="dim")
        line.append(" · resume: sake --continue", style="dim")
        self.console.print(line)

    def print_replay(self, tape: InMemoryTape) -> None:
        """Replay persisted user and assistant turns into primary scrollback."""
        shown = False
        response_errors = recorded_response_errors(tape.entries)
        for entry in tape.lineage():
            payload = entry.payload
            if entry.kind == TapeEntryKind.USER and isinstance(
                payload.get("content"), str
            ):
                self.print_user(payload["content"])
                shown = True
            elif entry.kind == TapeEntryKind.ASSISTANT:
                if text := _content_text((payload.get("message") or {}).get("content")):
                    self.console.print(Markdown(text))
                    shown = True
                if error := response_errors.get(entry.id):
                    self.print_error(error)
                    shown = True
        if not shown:
            self.print_system("(no transcript yet)")

    def print_tool_detail(self, index: int | None = None) -> bool:
        """Expand the latest (or ``index``-th most recent) tool call output."""
        if not self._records:
            self.print_system("No tool output to expand yet.")
            return False
        depth = 1 if index is None else index
        if not 1 <= depth <= len(self._records):
            self.print_system(f"tool #{depth} unavailable (1-{len(self._records)})")
            return False
        record = self._records[-depth]
        self.console.print(_summary(record))
        if arguments := detail_arguments(record.tool_name, record.arguments):
            dumped = json.dumps(arguments, ensure_ascii=False, sort_keys=True)
            self.console.print(Text(dumped, style="dim"))
        diff_lines = render_diff_lines(
            record.metadata.get("diff"),
            width=self.console.width,
            max_lines=INLINE_EXPANDED_LINES,
        )
        for line in diff_lines:
            self.console.print(line)
        if not diff_lines and record.content:
            self.console.print(Text(record.content))
        return True

    def begin_turn(self) -> None:
        """Reset the transient turn state before the agent starts answering."""
        self._stop_live()
        self._live_suspended = False
        self._was_live_before_suspend = False
        self._reveal.reset()
        self._text.clear()
        self._emitted_text = False
        self._turn_emitted_text = False
        self._last_committed_text = ""
        self._last_error = None
        self._thinking_since = None
        self._pending = None
        self._tail.clear()

    def on_stream_event(self, event: StreamEvent) -> None:
        """Render thinking, streaming text, and segment ends for one assistant turn."""
        if event.type == "stream_start":
            self._emitted_text = False
        elif event.type in ("thinking_start", "thinking_delta", "reasoning"):
            self._thinking_since = self._thinking_since or time.monotonic()
            self._refresh()
        elif event.type == "text_start":
            self._thinking_since = None
            self._refresh()
        elif event.type == "text" and event.delta is not None:
            # Converters dual-emit text_delta with text; count the delta once.
            self._thinking_since = None
            if not event.delta:
                return
            if motion_disabled():
                self._text.append(event.delta)
            else:
                self._reveal.feed(event.delta)
            self._refresh()
        elif event.type in ("text_end", "tool_call_start"):
            self._commit_text()
        elif event.type == "done":
            self._commit_text()
            if not self._emitted_text:
                fallback = _response_text(event.response)
                if fallback:
                    self.print_assistant(fallback)
            self._emitted_text = False
        elif event.type == "error" and event.error is not None:
            self._commit_text()
            self.print_error(event.error.message)
            self._emitted_text = False

    def on_tool_event(self, event: ToolEvent) -> None:
        """Render a tool call's pending line, rolling tail, and committed summary."""
        if event.phase == "start":
            self._commit_text()
            self._pending = {
                "name": event.tool_name,
                "arguments": event.arguments or {},
                "started": time.monotonic(),
            }
            self._tail.clear()
            self._refresh()
            return
        if event.phase == "update":
            content = event.update.content if event.update else ""
            self._tail.extend(line for line in content.splitlines() if line.strip())
            self._refresh()
            return
        record = self._record(event)
        self._records.append(record)
        self._pending = None
        self._tail.clear()
        self._stop_live()
        self.console.print(_summary(record))
        if record.status != "ok":
            for line in record.content.splitlines()[:_ERROR_LINES]:
                self.console.print(Text(line, style="red"))
        elif (diff := record.metadata.get("diff")) is not None:
            for line in render_diff_lines(
                diff, width=self.console.width, max_lines=INLINE_PREVIEW_LINES
            ):
                self.console.print(line)

    def _record(self, event: ToolEvent) -> ToolRecord:
        pending = self._pending or {}
        result = event.result
        started = pending.get("started")
        metadata = {
            **pending.get("metadata", {}),
            **(result.metadata if result else {}),
        }
        return ToolRecord(
            tool_call_id=event.tool_call_id,
            tool_name=event.tool_name or str(pending.get("name", "")),
            arguments=event.arguments or pending.get("arguments") or {},
            status=result.status if result is not None else "error",
            content=result.content if result is not None else "",
            metadata=metadata,
            duration_s=time.monotonic() - started if started is not None else None,
        )

    def set_interrupt_hint(self, hint: str | None) -> None:
        """Show or clear the interrupt hint in the transient block."""
        self._interrupt_hint = hint
        if self._live is not None:
            self._refresh()

    def finish_turn(self, *, interrupted: bool = False) -> None:
        """Close the turn: stop Live, flush pending text, note an interrupt."""
        self._commit_text()
        self._pending = None
        self._tail.clear()
        self._stop_live()
        if interrupted:
            self.console.print(Text("■ interrupted", style="yellow"))


__all__ = ["InlineRenderer", "ToolRecord"]

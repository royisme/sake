"""Inline approval panel shown in place of the input bar while awaiting."""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
from dataclasses import dataclass
from typing import Any

from textual import events
from textual.app import ComposeResult
from textual.containers import Vertical, VerticalScroll
from textual.markup import escape as markup_escape
from textual.widgets import Input, Static

from sake.agent.harness.ask import Question
from sake.app.commands.picker import PickerRequest

_BROAD_LABELS = {
    "always": "Allow session",
    "allow_session": "Allow session",
    "allow_run": "Allow this run",
}
_ALLOW_VALUES = frozenset({"once", "allow_once", "accept", *_BROAD_LABELS})
_PREFIX_RE = re.compile(r"^\s*(\[swarm:[^\]]+\])\s*")
_TOOL_RE = re.compile(r"Allow tool\s+`([^`]+)`\s*\?")
_EXIT_RE = re.compile(r"active session\(s\) and exit")


@dataclass(frozen=True)
class ApprovalPromptParts:
    """Parsed pieces of an approval prompt."""

    prefix: str = ""
    tool_name: str = ""
    detail: str = ""
    is_shell: bool = False


def _extract_json_command(detail: str) -> str:
    """Unwrap a JSON `{"command": ...}`/`{"cmd": ...}` detail to the raw command."""
    text = detail.strip()
    if not text.startswith("{"):
        return detail
    try:
        parsed = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return detail
    if isinstance(parsed, dict):
        for key in ("command", "cmd"):
            value = parsed.get(key)
            if isinstance(value, str):
                return value
    return detail


def parse_approval_prompt(prompt: str) -> ApprovalPromptParts:
    """Split an approval prompt into prefix, tool name, and detail."""
    prefix = ""
    body = prompt
    match = _PREFIX_RE.match(prompt)
    if match:
        prefix = match.group(1)
        body = prompt[match.end() :]
    tool_match = _TOOL_RE.search(body)
    if tool_match is None:
        return ApprovalPromptParts(
            prefix=prefix, detail=_extract_json_command(body.strip())
        )
    tool_name = tool_match.group(1)
    detail = _extract_json_command(body[tool_match.end() :].strip())
    return ApprovalPromptParts(
        prefix=prefix,
        tool_name=tool_name,
        detail=detail,
        is_shell=tool_name == "bash",
    )


def is_approval_question(question: Question | PickerRequest) -> bool:
    """Return True for tool-approval questions, not pickers or exit confirms."""
    if not isinstance(question, Question):
        return False
    if _EXIT_RE.search(question.prompt):
        return False
    values = {option.value for option in question.options}
    return "deny" in values and bool(values & _ALLOW_VALUES)


class _ApprovalEditInput(Input):
    """Edit input that returns to awaiting keys on Escape."""

    async def _on_key(self, event: events.Key) -> None:
        if event.key == "escape" and isinstance(self.parent, ApprovalPanel):
            event.prevent_default()
            event.stop()
            self.parent._exit_edit_mode()
            return
        await super()._on_key(event)


class ApprovalPanel(Vertical):
    """Single-key tool approval panel replacing the composer while awaiting."""

    can_focus = True

    DEFAULT_CSS = """
    ApprovalPanel {
        display: none;
        height: auto;
        border: round $warning;
        background: $surface;
        padding: 0 1;
        margin: 0 1;
    }
    ApprovalPanel #approval-header {
        height: auto;
        color: $text;
    }
    ApprovalPanel #approval-detail {
        height: auto;
        max-height: 12;
    }
    ApprovalPanel #approval-command {
        height: auto;
        background: $background;
        color: $text;
        padding: 0 1;
    }
    ApprovalPanel #approval-actions {
        height: auto;
        color: $text-muted;
    }
    ApprovalPanel Input#approval-edit-input {
        display: none;
        height: 1;
        border: none;
        background: $background;
        color: $text;
    }
    ApprovalPanel Input#approval-edit-input.visible {
        display: block;
    }
    """

    edited_command: str | None

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.edited_command = None
        self._future: asyncio.Future[tuple[str, bool]] | None = None
        self._values: list[str] = []
        self._parts = ApprovalPromptParts()
        self._editing = False

    @property
    def is_open(self) -> bool:
        """Return True while an approval prompt is pending."""
        return self._future is not None and not self._future.done()

    def compose(self) -> ComposeResult:
        yield Static("", id="approval-header")
        with VerticalScroll(id="approval-detail"):
            yield Static("", id="approval-command")
        yield Static(
            "[bold $warning]y[/] Allow once  "
            "[bold $warning]a[/] Allow session  "
            "[bold $warning]e[/] Edit & run  "
            "[bold $warning]n[/] Deny",
            id="approval-actions",
        )
        yield _ApprovalEditInput(id="approval-edit-input", placeholder="Edit command…")

    @property
    def _header(self) -> Static:
        return self.query_one("#approval-header", Static)

    @property
    def _command(self) -> Static:
        return self.query_one("#approval-command", Static)

    @property
    def _actions(self) -> Static:
        return self.query_one("#approval-actions", Static)

    @property
    def _detail(self) -> VerticalScroll:
        return self.query_one("#approval-detail", VerticalScroll)

    @property
    def _has_always(self) -> bool:
        return any(value in self._values for value in _BROAD_LABELS)

    @property
    def _edit_input(self) -> Input:
        return self.query_one("#approval-edit-input", Input)

    def _deny_value(self) -> str:
        if "deny" in self._values:
            return "deny"
        return self._values[0] if self._values else "deny"

    def _once_value(self) -> str:
        for value in ("once", "allow_once", "accept"):
            if value in self._values:
                return value
        for value in self._values:
            if value != "deny":
                return value
        return self._deny_value()

    def _always_value(self) -> str:
        for value in _BROAD_LABELS:
            if value in self._values:
                return value
        return self._once_value()

    async def ask_approval(self, question: Question) -> tuple[str, bool]:
        """Show the panel, await a single-key choice, then hide it."""
        if self.is_open:
            self.cancel()
        self._values = [option.value for option in question.options]
        self._parts = parse_approval_prompt(question.prompt)
        self.edited_command = None
        self._editing = False
        self._render_prompt()
        self._sync_key_hints(self._has_always)
        edit_input = self._edit_input
        edit_input.value = ""
        edit_input.remove_class("visible")
        self._future = asyncio.get_running_loop().create_future()
        self.styles.display = "block"
        self.focus()
        self.call_after_refresh(self.focus)
        try:
            return await self._future
        finally:
            self._future = None
            self._editing = False
            self._edit_input.remove_class("visible")
            self.styles.display = "none"
            self._sync_key_hints(True)

    def cancel(self) -> None:
        """Abort the pending prompt as a cancelled deny."""
        self._resolve(self._deny_value(), cancelled=True)

    def _render_prompt(self) -> None:
        parts = self._parts
        if parts.is_shell:
            title = "◆ Run command?"
        elif parts.tool_name:
            title = f"◆ Allow tool {parts.tool_name}?"
        else:
            title = "◆ Approval required"
        tool = parts.tool_name or "tool"
        prefix = f"{parts.prefix} " if parts.prefix else ""
        meta = f"{prefix}{tool} · approval required"
        self._header.update(
            f"[bold $warning]{markup_escape(title)}[/] "
            f"[$text-muted]{markup_escape(meta)}[/]"
        )
        command = f"$ {parts.detail}" if parts.is_shell else parts.detail
        self._command.update(markup_escape(command))
        segments = ["[bold $warning]y[/] Allow once"]
        if self._has_always:
            label = _BROAD_LABELS[self._always_value()]
            segments.append(f"[bold $warning]a[/] {label}")
        segments += [
            "[bold $warning]e[/] Edit & run",
            "[bold $warning]n[/] Deny",
            "[bold $warning]PgUp/PgDn[/] Scroll",
        ]
        self._actions.update("  ".join(segments))

    def _sync_key_hints(self, allow_session: bool) -> None:
        with contextlib.suppress(Exception):
            bar = self.app.query_one("#key-hints")
            setter = getattr(bar, "set_allow_session", None)
            if callable(setter):
                label = _BROAD_LABELS.get(self._always_value(), "Allow session")
                setter(allow_session, label=label)

    def _scroll_detail(self, key: str) -> None:
        detail = self._detail
        if key == "pageup":
            detail.scroll_page_up(animate=False)
        elif key == "pagedown":
            detail.scroll_page_down(animate=False)
        elif key == "up":
            detail.scroll_relative(y=-3, animate=False)
        elif key == "down":
            detail.scroll_relative(y=3, animate=False)

    def _resolve(self, value: str, *, cancelled: bool) -> None:
        if self._future is not None and not self._future.done():
            self._future.set_result((value, cancelled))

    def _enter_edit_mode(self) -> None:
        self._editing = True
        edit_input = self._edit_input
        edit_input.value = self._parts.detail
        edit_input.add_class("visible")
        edit_input.focus()

    def _exit_edit_mode(self) -> None:
        self._editing = False
        self._edit_input.remove_class("visible")
        self.focus()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        """Resolve with the edited text when the edit input is submitted."""
        if event.input.id != "approval-edit-input" or not self._editing:
            return
        text = event.value.strip()
        if not text:
            return
        event.stop()
        # Never allow the original command after an edit: deny it here and
        # let the app re-submit the edited text as a fresh instruction.
        self.edited_command = text
        self._editing = False
        self._resolve(self._deny_value(), cancelled=False)

    def on_key(self, event: events.Key) -> None:
        """Handle approval shortcuts; swallow other keys while open."""
        if not self.is_open:
            return
        if self._editing:
            if event.key == "escape":
                event.prevent_default()
                event.stop()
                self._exit_edit_mode()
            return
        if event.key == "y":
            event.prevent_default()
            event.stop()
            self._resolve(self._once_value(), cancelled=False)
        elif event.key == "a" and self._has_always:
            event.prevent_default()
            event.stop()
            self._resolve(self._always_value(), cancelled=False)
        elif event.key in ("pageup", "pagedown", "up", "down"):
            event.prevent_default()
            event.stop()
            self._scroll_detail(event.key)
        elif event.key == "e":
            event.prevent_default()
            event.stop()
            self._enter_edit_mode()
        elif event.key == "n":
            event.prevent_default()
            event.stop()
            self._resolve(self._deny_value(), cancelled=False)
        elif event.key == "escape":
            event.prevent_default()
            event.stop()
            self._resolve(self._deny_value(), cancelled=True)
        elif self._future is not None:
            event.prevent_default()
            event.stop()


__all__ = [
    "ApprovalPanel",
    "ApprovalPromptParts",
    "is_approval_question",
    "parse_approval_prompt",
]

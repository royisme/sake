"""Unit, Console, and PTY tests for the primary-buffer inline UI core."""

from __future__ import annotations

import ast
import asyncio
import errno
import fcntl
import io
import os
import pty
import re
import subprocess
import termios
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from prompt_toolkit.completion import CompleteEvent
from prompt_toolkit.document import Document
from rich.cells import cell_len
from rich.console import Console

from sake.agent.runtime.tape import InMemoryTape, TapeEntryKind
from sake.agent.runtime.tool_events import ToolEvent, ToolUpdate
from sake.agent.tools.types import ToolResult
from sake.app.inline import status as status_module
from sake.app.inline.completer import SlashCompleter, default_command_descriptions
from sake.app.inline.interrupt import TurnInterruptWatcher
from sake.app.inline.renderer import InlineRenderer, ToolRecord
from sake.app.inline.status import (
    InlineStatusSnapshot,
    _clip,
    _git_info,
    build_inline_status,
    current_git_branch,
    format_cwd_compact,
    render_toolbar_ansi,
    render_toolbar_text,
)
from sake.provider.types.completion_response import Choice as CompletionChoice
from sake.provider.types.completion_response import CompletionResponse
from sake.provider.types.enums import Role
from sake.provider.types.message import Message
from sake.provider.types.stream import StreamError, StreamEvent

INLINE_DIR = Path(__file__).resolve().parents[1] / "src" / "sake" / "app" / "inline"
_INTERRUPT_HINT = "Esc×2 interrupt"  # noqa: RUF001 - the rendered literal is dotted
_USER_MARKER = "›"  # noqa: RUF001 - the rendered literal is dotted


@pytest.fixture(autouse=True)
def _clear_git_cache() -> Any:
    _git_info.cache_clear()
    yield
    _git_info.cache_clear()


def _snapshot(**overrides: Any) -> InlineStatusSnapshot:
    base: dict[str, Any] = {
        "cwd": "/Users/z/projects/sake/src/sake/app/inline",
        "branch": "feat/inline-ui-core",
        "git_dirty": True,
        "profile": "work",
        "model": "work/gpt-5.1-codex",
        "provider_label": "openai",
        "reasoning": "high",
        "ctx_used": 48_000,
        "ctx_pct": 24.0,
        "ctx_window": 200_000,
        "token_in": 12_345,
        "token_out": 3_456,
        "cache_hit_pct": 40,
        "cost": 0.041,
    }
    base.update(overrides)
    return InlineStatusSnapshot(**base)


class _FakeRuntime:
    def __init__(
        self,
        *,
        cwd: str = "/tmp/sake-inline",
        entries: list[Any] | None = None,
        ctx_tokens: int = 0,
        reasoning: Any = "high",
        provider: Any = None,
    ) -> None:
        self.record = SimpleNamespace(
            meta=SimpleNamespace(cwd=cwd), tape=SimpleNamespace(entries=entries or [])
        )
        self.profile: str | None = "work"
        self.model: str | None = "unknown-inline-model"
        self.provider = provider
        self._ctx_tokens = ctx_tokens
        self._reasoning = reasoning

    def estimate_context_tokens(self) -> int:
        return self._ctx_tokens

    def effective_reasoning(self) -> Any:
        return self._reasoning


def _entry(kind: str, payload: dict[str, Any] | None = None) -> Any:
    return SimpleNamespace(kind_value=kind, payload=payload or {})


_CSI_RE = re.compile(r"\x1b\[([0-9;?]*)([A-Za-z])")


def _console(width: int = 70) -> tuple[InlineRenderer, io.StringIO]:
    buffer = io.StringIO()
    console = Console(
        file=buffer, force_terminal=True, width=width, height=24, color_system=None
    )
    return InlineRenderer(console), buffer


def _replay_terminal(raw: str) -> str:
    lines: list[str] = [""]
    row = col = pos = 0
    while pos < len(raw):
        if raw[pos] == "\x1b":
            match = _CSI_RE.match(raw, pos)
            if match:
                params_raw, cmd = match.groups()
                pos = match.end()
                if params_raw.startswith("?"):
                    continue
                params = (
                    [int(p) if p else 0 for p in params_raw.split(";")]
                    if params_raw
                    else []
                )
                n = params[0] if params and params[0] > 0 else 1
                if cmd == "A":
                    row = max(0, row - n)
                elif cmd == "B":
                    row += n
                    while len(lines) <= row:
                        lines.append("")
                elif cmd == "C":
                    col += n
                elif cmd == "D":
                    col = max(0, col - n)
                elif cmd == "G":
                    col = max(0, (params[0] if params and params[0] > 0 else 1) - 1)
                elif cmd == "K":
                    mode = params[0] if params else 0
                    line = lines[row]
                    if mode == 2:
                        lines[row] = ""
                    elif mode == 1:
                        lines[row] = (" " * min(col, len(line))) + line[col:]
                    else:
                        lines[row] = line[:col]
                continue
        ch = raw[pos]
        pos += 1
        if ch == "\r":
            col = 0
        elif ch == "\n":
            row += 1
            col = 0
            while len(lines) <= row:
                lines.append("")
        else:
            line = lines[row]
            if col > len(line):
                line = line.ljust(col)
            lines[row] = f"{line[:col]}{ch}{line[col + 1 :]}"
            col += 1
    return "\n".join(line.rstrip() for line in lines).rstrip("\n")


def _without_driver_pending_bit(attributes: list[Any]) -> list[Any]:
    pending = getattr(termios, "PENDIN", 0)
    return [*attributes[:3], attributes[3] & ~pending, *attributes[4:]]


def _text_of(buffer: io.StringIO) -> str:
    return buffer.getvalue()


def _tool_result(
    status: str = "ok", content: str = "ok", **metadata: Any
) -> ToolResult:
    return ToolResult(
        tool_call_id="c1",
        tool_name="bash",
        status=status,
        content=content,
        metadata=metadata,
    )


def test_inline_package_imports_neither_textual_nor_tui() -> None:
    forbidden = ("textual", "sake/app/tui")
    for path in INLINE_DIR.glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                continue
            for name in names:
                dotted = name.replace(".", "/")
                assert not any(
                    dotted == bad or dotted.startswith(f"{bad}/") for bad in forbidden
                ), f"{path.name} imports {name}"


def test_clip_respects_cell_width_and_ellipsis() -> None:
    assert _clip("abcdef", 3) == "ab…"
    assert _clip("abcdef", 6) == "abcdef"
    assert _clip("abcdef", 0) == ""
    assert _clip("abcdef", 1) == "…"
    assert cell_len(_clip("日本語です", 5)) <= 5


def test_format_cwd_compact_keeps_leaf_and_home(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: Path("/Users/z")))
    assert format_cwd_compact("/Users/z", 40) == "~"
    assert format_cwd_compact("/Users/z/proj/sake", 40) == "~/proj/sake"
    shortened = format_cwd_compact("/Users/z/proj/sake/src", 20)
    assert shortened.endswith("/src") and len(shortened) <= 20
    assert format_cwd_compact("/Users/z/proj", 0) == ""
    assert format_cwd_compact("/tmp/xyz", 1) == "…"


def test_toolbar_wide_layout_has_two_rows_and_metrics() -> None:
    text = render_toolbar_text(_snapshot(), 100)
    top, bottom = text.splitlines()
    assert top.startswith(
        "/Users/z/projects/sake/src/sake/app/inline (feat/inline-ui-core*)"
    )
    assert top.rstrip().endswith("[work] gpt-5.1-codex · high")
    assert "ctx [██░░░░░░] 24% (48k/200k)" in bottom
    assert "│ ↑12.3k ↓3.5k │ $0.041" in bottom
    assert bottom.rstrip().endswith("/model · /help")
    for line in (top, bottom):
        assert cell_len(line) <= 100


@pytest.mark.parametrize("width", [40, 60, 100])
def test_toolbar_shows_the_permission_mode(width: int) -> None:
    bottom = render_toolbar_text(_snapshot(permission_mode="plan"), width)
    assert bottom.splitlines()[1].startswith("plan")


def test_print_tool_detail_prints_content_when_the_diff_has_no_lines() -> None:
    renderer, buffer = _console()
    renderer.on_tool_event(
        ToolEvent(
            phase="finish",
            tool_call_id="c1",
            tool_name="write",
            arguments=None,
            result=_tool_result(
                content="wrote big.txt", diff={"path": "big.txt", "hunks": []}
            ),
        )
    )
    buffer.truncate(0)
    assert renderer.print_tool_detail() is True
    assert "wrote big.txt" in _text_of(buffer)


@pytest.mark.parametrize("width", [50, 60, 79])
def test_toolbar_narrow_layout_keeps_model_on_screen(width: int) -> None:
    text = render_toolbar_text(_snapshot(), width)
    top, bottom = text.splitlines()
    assert top.startswith("inline")
    assert "[work] gpt-5.1-codex" in top
    assert top.index("inline") < top.index("[work]")
    assert "ctx 24% (48k/200k)" in bottom
    assert "·" in bottom
    for line in (top, bottom):
        assert cell_len(line) <= width


def test_toolbar_wide_row_shrinks_cwd_before_right_column() -> None:
    text = render_toolbar_text(_snapshot(), 80)
    top = text.splitlines()[0]
    assert "[work] gpt-5.1-codex" in top
    assert cell_len(top) <= 80


def test_toolbar_running_state_shows_interrupt_hint() -> None:
    text = render_toolbar_text(_snapshot(run_state="running"), 100)
    assert text.splitlines()[1].rstrip().endswith(_INTERRUPT_HINT)


def test_toolbar_honours_honest_telemetry_rules() -> None:
    unknown = _snapshot(ctx_used=14_200, ctx_pct=None, ctx_window=None, cost=None)
    text = render_toolbar_text(unknown, 100)
    assert "ctx 14.2k" in text
    assert "/200k" not in text and "1.4%" not in text
    assert "$" not in text

    fresh = _snapshot(
        ctx_used=0, ctx_pct=0.0, ctx_window=None, token_in=None, token_out=None
    )
    assert "ctx 0" in render_toolbar_text(fresh, 100)

    no_context = _snapshot(ctx_used=None, ctx_pct=None, ctx_window=None)
    assert "ctx" not in render_toolbar_text(no_context, 100)


def test_toolbar_cost_thresholds_never_show_zero() -> None:
    assert "<$0.001" in render_toolbar_text(_snapshot(cost=0.0004), 100)
    assert "$0.039" in render_toolbar_text(_snapshot(cost=0.039), 100)
    assert "$0.15" in render_toolbar_text(_snapshot(cost=0.152), 100)
    assert "$0.000" not in render_toolbar_text(_snapshot(cost=0.0), 100)


@pytest.mark.parametrize(
    ("pct", "tone"), [(24.0, "\x1b[2m"), (70.0, "\x1b[33m"), (95.0, "\x1b[31m")]
)
def test_toolbar_ansi_uses_threshold_colors(pct: float, tone: str) -> None:
    ansi = render_toolbar_ansi(_snapshot(ctx_pct=pct), 100)
    rendered = ansi.value
    assert rendered.count("\n") == 1
    assert f"{tone} {round(pct)}%\x1b[0m" in rendered
    assert "\x1b[1m" in rendered


def test_toolbar_ansi_keeps_plain_text() -> None:
    snapshot = _snapshot()
    plain = re.sub(r"\x1b\[[0-9;]*m", "", render_toolbar_ansi(snapshot, 100).value)
    assert plain == render_toolbar_text(snapshot, 100)


def test_build_inline_status_reports_zero_context_for_fresh_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(status_module, "_git_info", lambda cwd, tick: ("main", False))
    monkeypatch.setattr(status_module, "resolve_context_window", lambda m, p: 200_000)
    snapshot = build_inline_status(_FakeRuntime())
    assert snapshot.ctx_used == 0
    assert snapshot.ctx_pct == 0.0
    assert snapshot.ctx_window == 200_000
    assert snapshot.branch == "main"
    assert snapshot.reasoning == "high"
    assert snapshot.token_in is None and snapshot.cost is None


def test_build_inline_status_reports_usage_after_turns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(status_module, "_git_info", lambda cwd, tick: (None, False))
    monkeypatch.setattr(status_module, "resolve_context_window", lambda m, p: 10_000)
    entries = [
        _entry("user", {"content": "hi"}),
        _entry(
            "usage",
            {
                "usage": {
                    "prompt_tokens": 2_000,
                    "completion_tokens": 500,
                    "cached_tokens": 1_000,
                }
            },
        ),
    ]
    snapshot = build_inline_status(_FakeRuntime(entries=entries, ctx_tokens=4_000))
    assert snapshot.ctx_used == 4_000
    assert snapshot.ctx_pct == 40.0
    assert snapshot.token_in == 2_000 and snapshot.token_out == 500
    assert snapshot.cache_hit_pct == 50
    assert snapshot.branch is None and snapshot.git_dirty is False


def test_build_inline_status_keeps_window_unknown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(status_module, "_git_info", lambda cwd, tick: ("main", True))
    monkeypatch.setattr(status_module, "resolve_context_window", lambda m, p: None)
    snapshot = build_inline_status(
        _FakeRuntime(entries=[_entry("assistant")], ctx_tokens=1_400)
    )
    assert snapshot.ctx_window is None
    assert snapshot.ctx_pct is None
    assert snapshot.ctx_used == 1_400
    assert snapshot.git_dirty is True


def test_build_inline_status_reads_host_run_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(status_module, "_git_info", lambda cwd, tick: ("main", False))
    monkeypatch.setattr(status_module, "resolve_context_window", lambda m, p: None)

    class _Host:
        def snapshot(self, session_id: str) -> Any:
            assert session_id == "s1"
            return SimpleNamespace(
                status=SimpleNamespace(value="running"), reason="tool"
            )

    snapshot = build_inline_status(_FakeRuntime(), host=_Host(), active_session_id="s1")
    assert (snapshot.run_state, snapshot.run_reason) == ("running", "tool")

    idle_host = SimpleNamespace(
        snapshot=lambda _sid: SimpleNamespace(
            status=SimpleNamespace(value="idle"), reason=None
        )
    )
    idle = build_inline_status(_FakeRuntime(), host=idle_host, active_session_id="s1")
    assert idle.run_state is None and idle.run_reason is None


def test_build_inline_status_tolerates_missing_reasoning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(status_module, "_git_info", lambda cwd, tick: ("main", False))
    monkeypatch.setattr(status_module, "resolve_context_window", lambda m, p: None)

    class _Broken(_FakeRuntime):
        def effective_reasoning(self) -> Any:
            raise AttributeError("no reasoning")

    assert build_inline_status(_Broken()).reasoning is None


def test_git_info_parses_branch_and_dirty(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []

    def _run(*_args: Any, **_kwargs: Any) -> Any:
        calls.append(1)
        return SimpleNamespace(
            returncode=0,
            stdout="# branch.head main\n1 .M N... 100644 100644 100644 a b file\n",
        )

    monkeypatch.setattr(subprocess, "run", _run)
    assert _git_info("/tmp/repo", 1) == ("main", True)
    assert _git_info("/tmp/repo", 1) == ("main", True)
    assert len(calls) == 1


def test_git_info_handles_detached_and_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **k: SimpleNamespace(
            returncode=0, stdout="# branch.head (detached)\n"
        ),
    )
    assert _git_info("/tmp/detached", 2) == (None, False)

    monkeypatch.setattr(
        subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=1, stdout="")
    )
    assert _git_info("/tmp/norepo", 2) == (None, False)

    def _boom(*_args: Any, **_kwargs: Any) -> Any:
        raise OSError("git missing")

    monkeypatch.setattr(subprocess, "run", _boom)
    assert _git_info("/tmp/nogit", 2) == (None, False)


def test_commands_catalog_includes_builtins_extras_and_custom() -> None:
    catalog = default_command_descriptions({"deploy": "Ship it"})
    assert catalog["help"] == "Show available commands"
    assert catalog["expand"] and catalog["evolve"]
    assert catalog["deploy"] == "Ship it"


def test_completer_ignores_text_without_leading_slash() -> None:
    completer = SlashCompleter(dict)
    assert list(completer.get_completions(Document("hello"), CompleteEvent())) == []


def test_completer_prefix_matches_rank_before_subsequence() -> None:
    completer = SlashCompleter(dict)
    names = [
        completion.text
        for completion in completer.get_completions(Document("/pro"), CompleteEvent())
    ]
    assert names[:2] == ["/provider", "/profile"]
    assert {name.lstrip("/") for name in names} <= set(default_command_descriptions())


def test_completer_matches_subsequence_and_custom_commands() -> None:
    completer = SlashCompleter(lambda: {"deploy": "Ship it"})
    assert [
        c.text for c in completer.get_completions(Document("/dpl"), CompleteEvent())
    ] == ["/deploy"]
    assert [
        c.text for c in completer.get_completions(Document("/deploy"), CompleteEvent())
    ] == ["/deploy"]


def test_completer_lists_subcommands_and_filters_them() -> None:
    completer = SlashCompleter(dict)
    everything = [
        completion.text
        for completion in completer.get_completions(
            Document("/provider "), CompleteEvent()
        )
    ]
    assert everything == ["list", "add", "models", "window", "refresh", "remove"]
    filtered = [
        completion.text
        for completion in completer.get_completions(
            Document("/provider l"), CompleteEvent()
        )
    ]
    assert filtered == ["list", "models"]
    assert [
        c.text
        for c in completer.get_completions(Document("/unknown x"), CompleteEvent())
    ] == []


def test_completer_survives_broken_command_provider() -> None:
    def _provider() -> dict[str, str]:
        raise OSError("cannot read templates")

    completer = SlashCompleter(_provider)
    matches = [
        c.text for c in completer.get_completions(Document("/he"), CompleteEvent())
    ]
    assert matches[0] == "/help" and "/help" in matches


def test_welcome_header_is_two_frameless_narrow_lines() -> None:
    renderer, buffer = _console(width=60)
    renderer.print_welcome(
        "0.1.0",
        workspace="/Users/z/projects/sake",
        branch="main",
        model="work/gpt-5.1-codex",
    )
    lines = [line for line in _text_of(buffer).splitlines() if line.strip()]
    assert len(lines) == 2
    assert lines[0].startswith("sake 0.1.0 · sake (main)")
    assert "gpt-5.1-codex" in lines[1]
    for line in lines:
        assert cell_len(line.rstrip()) <= 44
        assert "█" not in line and "┃" not in line


def test_welcome_header_preserves_branch_when_workspace_is_long(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TERM", "xterm-256color")
    renderer, buffer = _console(width=60)
    renderer.print_welcome(
        "0.1.0",
        workspace="/tmp/very-long-workspace-directory-name",
        branch="main",
        model="fake-model",
    )
    lines = [line for line in _text_of(buffer).splitlines() if line.strip()]
    assert len(lines) == 2
    assert lines[0].startswith("sake 0.1.0 · ")
    assert "(main)" in lines[0]
    for line in lines:
        assert cell_len(line.rstrip()) <= 44


def test_welcome_header_handles_extremely_long_branch_within_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TERM", "xterm-256color")
    renderer, buffer = _console(width=60)
    renderer.print_welcome(
        "0.1.0",
        workspace="/tmp/some-workspace",
        branch="feat/extremely-long-branch-name-beyond-forty-four-cols",
        model="fake-model",
    )
    lines = [line for line in _text_of(buffer).splitlines() if line.strip()]
    assert len(lines) == 2
    for line in lines:
        assert cell_len(line.rstrip()) <= 44


def test_welcome_omits_absent_parts_and_clips_wide() -> None:
    renderer, buffer = _console(width=120)
    renderer.print_welcome("9.9.9", workspace=None, branch=None, model=None)
    text = _text_of(buffer)
    assert "sake 9.9.9" in text
    assert "/help" in text.replace("\x1b", "")


def test_turn_chrome_prints_user_system_error_and_goodbye() -> None:
    renderer, buffer = _console()
    renderer.print_user("hello there")
    renderer.print_system("note")
    renderer.print_error("boom")
    renderer.print_goodbye("Resume   sake --resume abcdef123456")
    renderer.print_goodbye(None)
    text = _text_of(buffer)
    assert f"{_USER_MARKER} hello there" in text
    assert "note" in text
    assert "✗ boom" in text
    assert text.endswith("Resume   sake --resume abcdef123456\n")


def test_streaming_text_commits_one_markdown_block() -> None:
    renderer, buffer = _console()
    renderer.begin_turn()
    renderer.on_stream_event(StreamEvent(type="thinking_start"))
    renderer.on_stream_event(StreamEvent(type="text_start"))
    renderer.on_stream_event(StreamEvent(type="text", delta="Hello **world**"))
    assert renderer._live is not None
    renderer.on_stream_event(StreamEvent(type="text_end"))
    assert renderer._live is None
    assert "Hello world" in _text_of(buffer)


def test_streaming_text_is_committed_before_tool_call() -> None:
    renderer, buffer = _console()
    renderer.begin_turn()
    renderer.on_stream_event(StreamEvent(type="text", delta="partial answer"))
    renderer.on_stream_event(StreamEvent(type="tool_call_start"))
    assert renderer._live is None
    assert "partial answer" in _text_of(buffer)


def test_stream_error_commits_text_and_reports_error() -> None:
    renderer, buffer = _console()
    renderer.begin_turn()
    renderer.on_stream_event(StreamEvent(type="text", delta="half"))
    error = StreamError(error_type="AuthError", message="bad key")
    renderer.on_stream_event(StreamEvent(type="error", error=error))
    text = _text_of(buffer)
    assert "half" in text and "bad key" in text
    assert renderer._live is None


def test_tool_lifecycle_reports_pending_tail_and_summary() -> None:
    renderer, buffer = _console()
    renderer.begin_turn()
    renderer.set_interrupt_hint(_INTERRUPT_HINT)
    renderer.on_tool_event(
        ToolEvent(
            phase="start",
            tool_call_id="c1",
            tool_name="bash",
            arguments={"command": "npm test"},
        )
    )
    renderer.on_tool_event(
        ToolEvent(
            phase="update",
            tool_call_id="c1",
            tool_name="bash",
            update=ToolUpdate(content="one\ntwo\nthree\nfour"),
        )
    )
    assert list(renderer._tail) == ["two", "three", "four"]
    renderer.on_tool_event(
        ToolEvent(
            phase="finish",
            tool_call_id="c1",
            tool_name="bash",
            result=_tool_result(exit_code=0),
        )
    )
    assert renderer._live is None
    text = _text_of(buffer)
    assert "✓ bash $ npm test · exit 0" in text
    assert len(renderer.tool_records) == 1
    record = renderer.tool_records[0]
    assert record.status == "ok" and record.arguments == {"command": "npm test"}


def test_tool_error_finish_prints_bounded_red_lines() -> None:
    renderer, buffer = _console()
    renderer.begin_turn()
    renderer.on_tool_event(
        ToolEvent(
            phase="start",
            tool_call_id="c2",
            tool_name="read",
            arguments={"path": "CLAUDE.md"},
        )
    )
    renderer.on_tool_event(
        ToolEvent(
            phase="finish",
            tool_call_id="c2",
            tool_name="read",
            result=_tool_result(status="error", content="l1\nl2\nl3\nl4\nl5"),
        )
    )
    text = _text_of(buffer)
    assert "✗ read CLAUDE.md" in text
    assert "l4" in text and "l5" not in text


def test_finish_without_start_still_records() -> None:
    renderer, buffer = _console()
    renderer.on_tool_event(
        ToolEvent(
            phase="finish",
            tool_call_id="c3",
            tool_name="grep",
            arguments=None,
            result=None,
        )
    )
    record = renderer.tool_records[0]
    assert record.status == "error" and record.tool_name == "grep"
    assert "✗ grep" in _text_of(buffer)


def test_tool_records_property_returns_a_copy() -> None:
    renderer, _buffer = _console()
    renderer.tool_records.append(ToolRecord("x", "bash", {}, "ok", "", {}, None))
    assert renderer.tool_records == []


def test_print_tool_detail_expands_reverse_index() -> None:
    renderer, buffer = _console()
    assert renderer.print_tool_detail() is False
    renderer.begin_turn()
    for index, command in enumerate(("first", "second"), start=1):
        renderer.on_tool_event(
            ToolEvent(
                phase="start",
                tool_call_id=f"c{index}",
                tool_name="bash",
                arguments={"command": command},
            )
        )
        renderer.on_tool_event(
            ToolEvent(
                phase="finish",
                tool_call_id=f"c{index}",
                tool_name="bash",
                result=_tool_result(content=f"{command} output"),
            )
        )
    assert renderer.print_tool_detail() is True
    assert renderer.print_tool_detail(2) is True
    assert renderer.print_tool_detail(3) is False
    assert renderer.print_tool_detail(0) is False
    text = _text_of(buffer)
    assert '"command": "second"' in text
    assert "first output" in text
    assert "tool #3 unavailable (1-2)" in text


def test_print_replay_renders_user_and_assistant_turns() -> None:
    renderer, buffer = _console()
    tape = InMemoryTape()
    tape.append_system("ignored")
    tape.append_user("what is sake?")
    tape.append(
        TapeEntryKind.ASSISTANT,
        {"message": {"content": [{"type": "text", "text": "A CLI harness."}]}},
    )
    renderer.print_replay(tape)
    text = _text_of(buffer)
    assert f"{_USER_MARKER} what is sake?" in text
    assert "A CLI harness." in text


def test_print_replay_reports_empty_transcript() -> None:
    renderer, buffer = _console()
    renderer.print_replay(InMemoryTape())
    assert "(no transcript yet)" in _text_of(buffer)


def test_finish_turn_flushes_text_and_marks_interrupt() -> None:
    renderer, buffer = _console()
    renderer.begin_turn()
    renderer.on_stream_event(StreamEvent(type="text", delta="trailing"))
    renderer.finish_turn(interrupted=True)
    text = _text_of(buffer)
    assert "trailing" in text
    assert "■ interrupted" in text
    assert renderer._live is None


def test_interrupt_hint_updates_live_block() -> None:
    renderer, _buffer = _console()
    renderer.begin_turn()
    renderer.on_stream_event(StreamEvent(type="thinking_start"))
    renderer.set_interrupt_hint(_INTERRUPT_HINT)
    assert renderer._interrupt_hint == _INTERRUPT_HINT
    renderer.on_stream_event(StreamEvent(type="thinking_delta"))
    renderer.set_interrupt_hint(None)
    renderer.finish_turn()
    assert renderer._interrupt_hint is None


def test_renderer_never_emits_alternate_screen_or_wrap_disable() -> None:
    renderer, buffer = _console()
    renderer.print_welcome("0.1.0", workspace="/tmp/x", branch="main", model="m")
    renderer.begin_turn()
    renderer.on_stream_event(StreamEvent(type="thinking_start"))
    renderer.on_stream_event(StreamEvent(type="text", delta="text"))
    renderer.on_tool_event(
        ToolEvent(
            phase="start",
            tool_call_id="c",
            tool_name="bash",
            arguments={"command": "ls"},
        )
    )
    renderer.on_tool_event(
        ToolEvent(
            phase="finish",
            tool_call_id="c",
            tool_name="bash",
            result=_tool_result(),
        )
    )
    renderer.finish_turn()
    text = _text_of(buffer)
    assert "\x1b[?1049h" not in text
    assert "\x1b[?7l" not in text


def test_ctrl_c_interrupts_immediately() -> None:
    hits: list[int] = []
    watcher = TurnInterruptWatcher(lambda: hits.append(1), lambda: hits.append(0))
    watcher.feed_bytes(b"\x03")
    assert hits == [1]


def test_bare_escape_arms_then_interrupts_on_second_press() -> None:
    events: list[str] = []
    watcher = TurnInterruptWatcher(
        lambda: events.append("interrupt"), lambda: events.append("arm")
    )
    watcher.feed_bytes(b"\x1b")
    assert events == ["arm"]
    watcher.feed_bytes(b"\x1b")
    assert events == ["arm", "interrupt"]


def test_arrow_keys_and_other_input_do_not_interrupt() -> None:
    events: list[str] = []
    watcher = TurnInterruptWatcher(
        lambda: events.append("interrupt"), lambda: events.append("arm")
    )
    watcher.feed_bytes(b"\x1b[A")
    watcher.feed_bytes(b"\x1bOB")
    watcher.feed_bytes(b"a")
    assert events == []


def test_pending_escape_disarms_after_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    clock = [0.0]
    monkeypatch.setattr("sake.app.inline.interrupt.time.monotonic", lambda: clock[0])
    watcher = TurnInterruptWatcher(
        lambda: events.append("interrupt"),
        lambda: events.append("arm"),
        window_s=2.0,
    )
    watcher.feed_bytes(b"\x1b")
    clock[0] = 5.0
    watcher.feed_bytes(b"\x1b")
    assert events == ["arm", "arm"]


def test_double_escape_in_one_chunk_interrupts() -> None:
    events: list[str] = []
    watcher = TurnInterruptWatcher(
        lambda: events.append("interrupt"), lambda: events.append("arm")
    )
    watcher.feed_bytes(b"\x1b\x1b")
    assert events == ["arm", "interrupt"]


async def test_watcher_is_noop_without_a_tty() -> None:
    stream = io.StringIO()
    watcher = TurnInterruptWatcher(lambda: None, stream=stream)
    async with watcher as entered:
        assert entered._fd is None
    assert watcher._saved is None


async def test_watcher_restores_termios_on_a_real_pty() -> None:
    master, slave = pty.openpty()
    stream = os.fdopen(slave, "rb", buffering=0)
    before = termios.tcgetattr(slave)
    hits: list[int] = []
    watcher = TurnInterruptWatcher(lambda: hits.append(1), stream=stream)
    try:
        async with watcher:
            assert watcher._fd == slave
            during = termios.tcgetattr(slave)
            assert not during[3] & termios.ICANON
            os.write(master, b"\x03")
            for _ in range(200):
                if hits:
                    break
                await asyncio.sleep(0.01)
        assert hits == [1]
        assert _without_driver_pending_bit(
            termios.tcgetattr(slave)
        ) == _without_driver_pending_bit(before)
    finally:
        watcher._restore()
        stream.close()
        os.close(master)


def test_toolbar_formats_large_windows_and_missing_used_tokens() -> None:
    snapshot = _snapshot(ctx_used=None, ctx_pct=33.0, ctx_window=2_500_000)
    bottom = render_toolbar_text(snapshot, 120).splitlines()[1]
    assert "(/2.5M)" in bottom
    rounded = _snapshot(ctx_window=200_000, ctx_used=48_000, ctx_pct=24.0)
    assert "(48k/200k)" in render_toolbar_text(rounded, 120)


def test_model_row_falls_back_to_provider_label() -> None:
    snapshot = _snapshot(profile=None, model="gpt-5.1", provider_label="openai")
    top = render_toolbar_text(snapshot, 120).splitlines()[0]
    assert "(openai) gpt-5.1" in top


def test_model_row_without_any_label_or_model() -> None:
    assert (
        render_toolbar_text(_snapshot(model=None), 100)
        .splitlines()[0]
        .rstrip()
        .endswith(")")
    )
    unlabeled = _snapshot(profile=None, model="bare-model", provider_label=None)
    assert "bare-model" in render_toolbar_text(unlabeled, 120)


def test_replay_accepts_string_assistant_content() -> None:
    renderer, buffer = _console()
    tape = InMemoryTape()
    tape.append(TapeEntryKind.ASSISTANT, {"message": {"content": "plain answer"}})
    tape.append(TapeEntryKind.ASSISTANT, {"message": {"content": {"unexpected": True}}})
    renderer.print_replay(tape)
    assert "plain answer" in _text_of(buffer)


def test_replay_with_no_renderable_turns_reports_empty() -> None:
    renderer, buffer = _console()
    tape = InMemoryTape()
    tape.append(TapeEntryKind.ASSISTANT, {"message": {"content": {}}})
    renderer.print_replay(tape)
    assert "(no transcript yet)" in _text_of(buffer)


@pytest.mark.parametrize(
    "record_error_event", [False, True], ids=["legacy", "recorded"]
)
def test_print_replay_renders_truncated_empty_error_once_on_active_branch(
    record_error_event: bool,
) -> None:
    tape = InMemoryTape()
    user = tape.append_user("first prompt")
    tape.append_event("loop.start", {})
    tape.append(
        TapeEntryKind.ASSISTANT,
        {"message": {"content": "  "}, "finish_reason": "length"},
    )
    if record_error_event:
        tape.append_event(
            "loop.error",
            {"error_type": "OutputTruncatedEmpty", "message": "Recorded failure"},
        )
    tape.append_event("loop.finish", {"stop_reason": "output_truncated_empty"})
    tape.append_user("second prompt")
    tape.append(TapeEntryKind.ASSISTANT, {"message": {"content": "Recovered"}})

    renderer, buffer = _console(width=180)
    renderer.print_replay(tape)
    text = _text_of(buffer)
    expected = (
        "Recorded failure" if record_error_event else "Response truncated at max_tokens"
    )
    assert text.count(expected) == 1
    assert text.index("first prompt") < text.index(expected) < text.index("Recovered")

    tape.append_leaf(user.id, reason="rewind")
    renderer, buffer = _console()
    renderer.print_replay(tape)
    assert expected not in _text_of(buffer)


def test_readable_stream_rejects_objects_without_isatty() -> None:
    class _Boom:
        def isatty(self) -> bool:
            raise ValueError("closed")

    async def _enter() -> None:
        async with TurnInterruptWatcher(lambda: None, stream=_Boom()) as watcher:
            assert watcher._fd is None

    asyncio.run(_enter())


def test_reader_swallows_os_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    hits: list[int] = []
    watcher = TurnInterruptWatcher(lambda: hits.append(1))
    watcher._fd = 0

    def _boom(*_args: Any) -> bytes:
        raise OSError("gone")

    monkeypatch.setattr("sake.app.inline.interrupt.os.read", _boom)
    watcher._on_readable()
    assert hits == []
    monkeypatch.setattr("sake.app.inline.interrupt.os.read", lambda *a: b"")
    watcher._on_readable()
    watcher.feed_bytes(b"")
    assert hits == []


def test_current_git_branch_reuses_git_info_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(status_module, "_git_info", lambda cwd, tick: ("feat/ui", True))
    assert current_git_branch("/tmp/repo") == "feat/ui"


def test_renderer_clear_records_and_single_empty_hint() -> None:
    renderer, buffer = _console()
    renderer.on_tool_event(
        ToolEvent(
            phase="finish",
            tool_call_id="c1",
            tool_name="bash",
            result=_tool_result(content="done"),
        )
    )
    assert len(renderer.tool_records) == 1
    renderer.clear_records()
    assert renderer.tool_records == []
    assert renderer.print_tool_detail() is False
    text = _text_of(buffer)
    assert text.count("No tool output to expand yet.") == 1


def test_renderer_streaming_plus_done_never_duplicates_text() -> None:
    renderer, buffer = _console()
    response = CompletionResponse(
        choices=[
            CompletionChoice(message=Message(role=Role.ASSISTANT, content="Hello"))
        ]
    )
    renderer.begin_turn()
    renderer.on_stream_event(StreamEvent(type="text", delta="Hello"))
    renderer.on_stream_event(StreamEvent(type="text_end"))
    renderer.on_stream_event(StreamEvent(type="done", response=response))
    renderer.finish_turn()
    assert _replay_terminal(_text_of(buffer)).count("Hello") == 1
    assert renderer.last_committed_text == "Hello"


def test_renderer_non_streaming_done_prints_response_body() -> None:
    renderer, buffer = _console()
    response = CompletionResponse(
        choices=[
            CompletionChoice(
                message=Message(role=Role.ASSISTANT, content="Non-streamed reply")
            )
        ]
    )
    renderer.begin_turn()
    renderer.on_stream_event(StreamEvent(type="done", response=response))
    renderer.finish_turn()
    assert _text_of(buffer).count("Non-streamed reply") == 1
    assert renderer.last_committed_text == "Non-streamed reply"


def test_renderer_stream_then_tool_then_non_streaming_done() -> None:
    renderer, buffer = _console()
    first = CompletionResponse(
        choices=[
            CompletionChoice(message=Message(role=Role.ASSISTANT, content="Step 1"))
        ]
    )
    second = CompletionResponse(
        choices=[
            CompletionChoice(message=Message(role=Role.ASSISTANT, content="Step 2"))
        ]
    )
    renderer.begin_turn()
    renderer.on_stream_event(StreamEvent(type="stream_start"))
    renderer.on_stream_event(StreamEvent(type="text", delta="Step 1"))
    renderer.on_stream_event(StreamEvent(type="tool_call_start"))
    renderer.on_stream_event(StreamEvent(type="done", response=first))
    renderer.on_tool_event(
        ToolEvent(
            phase="finish", tool_call_id="c1", tool_name="read", result=_tool_result()
        )
    )
    renderer.on_stream_event(StreamEvent(type="done", response=second))
    renderer.finish_turn()
    text = _replay_terminal(_text_of(buffer))
    assert text.count("Step 1") == 1
    assert text.count("Step 2") == 1


def test_renderer_xterm_live_streaming_never_duplicates_visible_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TERM", "xterm-256color")
    renderer, buffer = _console()
    response = CompletionResponse(
        choices=[
            CompletionChoice(message=Message(role=Role.ASSISTANT, content="Hello"))
        ]
    )
    renderer.begin_turn()
    renderer.on_stream_event(StreamEvent(type="text", delta="Hello"))
    renderer.on_stream_event(StreamEvent(type="text_end"))
    renderer.on_stream_event(StreamEvent(type="done", response=response))
    renderer.finish_turn()
    visible = _replay_terminal(_text_of(buffer))
    assert visible.count("Hello") == 1


def test_renderer_suspend_and_resume_live_guards_tty() -> None:
    renderer, _buffer = _console()
    renderer.begin_turn()
    renderer.on_stream_event(StreamEvent(type="thinking_start"))
    assert renderer._live is not None
    renderer.suspend_live()
    assert renderer._live is None
    renderer.on_stream_event(StreamEvent(type="thinking_delta"))
    assert renderer._live is None
    renderer.resume_live()
    assert renderer._live is not None
    renderer.finish_turn()
    assert renderer._live is None


async def test_watcher_clears_isig_keeps_blocking_stdout_and_writes_large_output() -> (
    None
):
    master, slave = pty.openpty()
    stdout_fd = os.dup(slave)
    stream = os.fdopen(slave, "rb", buffering=0)
    stdout_stream = os.fdopen(stdout_fd, "wb", buffering=0)
    before_termios = termios.tcgetattr(slave)
    watcher = TurnInterruptWatcher(lambda: None, stream=stream)
    payload = "".join(f"item {i}: " + ("x" * 90) + "\n" for i in range(100)).encode()
    assert len(payload) > 8192
    drained = bytearray()

    def _drain_master() -> None:
        while len(drained) < len(payload):
            chunk = os.read(master, 4096)
            if not chunk:
                break
            drained.extend(chunk)

    try:
        async with watcher:
            during_termios = termios.tcgetattr(slave)
            assert not (during_termios[3] & termios.ISIG)
            assert during_termios[1] & termios.OPOST
            assert not (fcntl.fcntl(slave, fcntl.F_GETFL) & os.O_NONBLOCK)
            assert not (fcntl.fcntl(stdout_fd, fcntl.F_GETFL) & os.O_NONBLOCK)

            reader = asyncio.create_task(asyncio.to_thread(_drain_master))
            written = await asyncio.to_thread(stdout_stream.write, payload)
            await reader
            assert written == len(payload)
            assert len(drained) >= len(payload)

            watcher.suspend()
            assert watcher._fd is None
            watcher.resume()
            assert watcher._fd == slave
        assert not (fcntl.fcntl(slave, fcntl.F_GETFL) & os.O_NONBLOCK)
        assert not (fcntl.fcntl(stdout_fd, fcntl.F_GETFL) & os.O_NONBLOCK)
        assert _without_driver_pending_bit(
            termios.tcgetattr(slave)
        ) == _without_driver_pending_bit(before_termios)
    finally:
        watcher._restore()
        stdout_stream.close()
        stream.close()
        os.close(master)


async def test_watcher_ignores_split_escape_csi_and_ss3_sequences() -> None:
    events: list[str] = []
    watcher = TurnInterruptWatcher(
        lambda: events.append("interrupt"),
        lambda: events.append("arm"),
        esc_delay_s=0.03,
    )
    watcher.feed_bytes(b"\x1b")
    await asyncio.sleep(0.01)
    watcher.feed_bytes(b"[A")
    await asyncio.sleep(0.05)
    assert events == []

    watcher.feed_bytes(b"\x1b")
    await asyncio.sleep(0.01)
    watcher.feed_bytes(b"OB")
    await asyncio.sleep(0.05)
    assert events == []


async def test_watcher_confirms_bare_escape_after_delay_and_cancels_on_exit() -> None:
    events: list[str] = []
    watcher = TurnInterruptWatcher(
        lambda: events.append("interrupt"),
        lambda: events.append("arm"),
        esc_delay_s=0.02,
    )
    watcher.feed_bytes(b"\x1b")
    assert events == []
    await asyncio.sleep(0.04)
    assert events == ["arm"]

    watcher.feed_bytes(b"\x1b")
    await asyncio.sleep(0.04)
    assert events == ["arm", "interrupt"]

    watcher2 = TurnInterruptWatcher(
        lambda: events.append("ghost-int"),
        lambda: events.append("ghost-arm"),
        esc_delay_s=0.03,
    )
    async with watcher2:
        watcher2.feed_bytes(b"\x1b")
    await asyncio.sleep(0.05)
    assert events == ["arm", "interrupt"]


async def test_watcher_detaches_reader_on_eof_or_fatal_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    removed: list[int] = []
    loop = asyncio.get_running_loop()
    monkeypatch.setattr(loop, "remove_reader", removed.append)

    watcher = TurnInterruptWatcher(lambda: None)
    watcher._fd = 99
    watcher._reader_attached = True
    monkeypatch.setattr("sake.app.inline.interrupt.os.read", lambda *a: b"")
    watcher._on_readable()
    assert removed == [99]
    assert watcher._reader_attached is False

    removed.clear()
    watcher._reader_attached = True

    def _eio(*_args: Any) -> bytes:
        raise OSError(errno.EIO, "pty closed")

    monkeypatch.setattr("sake.app.inline.interrupt.os.read", _eio)
    watcher._on_readable()
    assert removed == [99]
    assert watcher._reader_attached is False


def test_inline_reveal_paces_burst_and_flushes_full_text_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SAKE_NO_MOTION", "0")
    monkeypatch.setenv("TERM", "xterm-256color")
    renderer, buffer = _console()
    renderer.begin_turn()
    delta = "alpha beta gamma delta epsilon zeta eta theta"
    renderer.on_stream_event(StreamEvent(type="text", delta=delta))
    assert renderer._live is not None and renderer._reveal_buffer is not None
    time.sleep(0.1)
    renderer._live_block()
    shown = "".join(renderer._text)
    assert 0 < len(shown) < len(delta)
    assert delta.startswith(shown)
    renderer.on_stream_event(StreamEvent(type="text_end"))
    assert renderer._live is None and renderer._reveal_buffer is None
    assert renderer.last_committed_text == delta
    assert _replay_terminal(_text_of(buffer)).count(delta) == 1


def test_inline_reveal_flushes_before_tool_and_ignores_empty_deltas(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SAKE_NO_MOTION", "0")
    monkeypatch.setenv("TERM", "xterm-256color")
    renderer, buffer = _console()
    renderer.begin_turn()
    renderer.on_stream_event(StreamEvent(type="text", delta=""))
    assert renderer._live is None and renderer._text == []
    renderer.on_stream_event(StreamEvent(type="text", delta="first "))
    renderer.on_stream_event(StreamEvent(type="text", delta="second"))
    renderer.on_stream_event(StreamEvent(type="tool_call_start"))
    assert renderer._live is None and renderer._reveal_buffer is None
    assert renderer.last_committed_text == "first second"
    assert _replay_terminal(_text_of(buffer)).count("first second") == 1


def test_inline_motion_disabled_appends_deltas_directly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SAKE_NO_MOTION", "1")
    renderer, _buffer = _console()
    renderer.begin_turn()
    renderer.on_stream_event(StreamEvent(type="text", delta=""))
    assert renderer._live is None and renderer._text == []
    renderer.on_stream_event(StreamEvent(type="text", delta="direct "))
    assert renderer._reveal_buffer is None
    assert renderer._text == ["direct "]
    renderer.on_stream_event(StreamEvent(type="text", delta="text"))
    assert renderer._text == ["direct ", "text"]
    renderer.on_stream_event(StreamEvent(type="text_end"))
    assert renderer.last_committed_text == "direct text"


def test_inline_reveal_preview_shows_tail_not_whole_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Regression (review N2): released chunks are separate _text entries so
    # the last-_PREVIEW_LINES preview is a rolling tail, not the whole
    # message cropped at the top.
    monkeypatch.setenv("SAKE_NO_MOTION", "0")
    monkeypatch.setenv("TERM", "xterm-256color")
    renderer, _buffer = _console()
    renderer.begin_turn()
    delta = " ".join(f"w{i}" for i in range(300)) + " "
    renderer._reveal.feed(delta)
    now = 1000.0
    renderer._reveal.tick(now)  # prime: dt=0, emits nothing
    for _ in range(30):
        now += 0.05
        renderer._reveal.tick(now)
    assert len(renderer._text) > 12
    shown = "".join(renderer._text)
    assert delta.startswith(shown) and len(shown) > 100
    preview = "".join(renderer._text[-12:])
    assert preview != shown
    assert preview.split()[0] != "w0"
    renderer.on_stream_event(StreamEvent(type="text_end"))
    assert renderer.last_committed_text == delta.strip()


def test_inline_resume_live_with_buffered_reveal_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Regression (review N5): text still held in the reveal buffer counts
    # as transient state for resume_live.
    monkeypatch.setenv("SAKE_NO_MOTION", "0")
    monkeypatch.setenv("TERM", "xterm-256color")
    renderer, _buffer = _console()
    renderer.begin_turn()
    renderer.on_stream_event(StreamEvent(type="thinking_start"))
    assert renderer._live is not None
    renderer.suspend_live()
    assert renderer._live is None
    renderer._thinking_since = None  # as a text event would leave it
    renderer._reveal.feed("buffered words ")
    assert renderer._text == [] and renderer._reveal.active
    renderer.resume_live()
    assert renderer._live is not None
    renderer.finish_turn()


def test_inline_commit_text_stops_live_before_flushing_reveal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SAKE_NO_MOTION", "0")
    monkeypatch.setenv("TERM", "xterm-256color")
    renderer, _buffer = _console()
    renderer.begin_turn()
    renderer.on_stream_event(StreamEvent(type="text", delta="alpha beta gamma"))
    assert renderer._live is not None

    order: list[str] = []
    orig_stop_live = renderer._stop_live
    orig_flush = renderer._reveal.flush

    def _recording_stop_live() -> None:
        order.append("stop_live")
        orig_stop_live()

    def _recording_flush() -> None:
        order.append("flush")
        assert renderer._live is None
        orig_flush()

    monkeypatch.setattr(renderer, "_stop_live", _recording_stop_live)
    monkeypatch.setattr(renderer._reveal, "flush", _recording_flush)

    renderer.on_stream_event(StreamEvent(type="text_end"))

    assert order == ["stop_live", "flush"]
    assert renderer.last_committed_text == "alpha beta gamma"


@pytest.mark.asyncio
async def test_inline_submit_turn_finishes_renderer_before_awaiting_cancel_tasks() -> (
    None
):
    from sake.app.inline.app import InlineApp

    cancel_started = asyncio.Event()
    release = asyncio.Event()
    captured: dict[str, Any] = {}

    class _Watcher:
        def __init__(self, cancel: Any, arm: Any) -> None:
            captured["cancel"] = cancel

        async def __aenter__(self) -> _Watcher:
            return self

        async def __aexit__(self, *exc: Any) -> None:
            return None

    class _Submission:
        async def wait(self) -> Any:
            return None

    class _Host:
        async def submit(
            self, session_id: str, text: str, *, on_turn: Any = None
        ) -> _Submission:
            captured["cancel"]()
            return _Submission()

        async def cancel(self, session_id: str) -> None:
            cancel_started.set()
            await release.wait()

    class _Renderer:
        def __init__(self) -> None:
            self.calls: list[tuple[str, Any]] = []

        def print_user(self, text: str) -> None:
            self.calls.append(("print_user", text))

        def begin_turn(self) -> None:
            self.calls.append(("begin_turn", None))

        def set_interrupt_hint(self, hint: Any) -> None:
            self.calls.append(("set_interrupt_hint", hint))

        def finish_turn(self, *, interrupted: bool = False) -> None:
            self.calls.append(("finish_turn", interrupted))

    renderer = _Renderer()
    host = _Host()
    app = InlineApp(
        runtime=SimpleNamespace(),
        host=host,  # type: ignore[arg-type]
        renderer=renderer,
        interrupt_factory=lambda cancel, arm: _Watcher(cancel, arm),
    )
    app.session_id = "sid-1"
    task = asyncio.create_task(app._submit_turn("work"))
    await asyncio.wait_for(cancel_started.wait(), timeout=3)
    assert app._active_watcher is None
    assert ("set_interrupt_hint", None) in renderer.calls
    assert ("finish_turn", True) in renderer.calls
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    release.set()
    await asyncio.sleep(0)
    assert renderer.calls.count(("finish_turn", True)) == 1


class _RecordingRenderer:
    def __init__(self) -> None:
        self.system_lines: list[str] = []
        self.finish_calls: list[bool] = []

    def print_user(self, text: str) -> None:
        pass

    def begin_turn(self) -> None:
        pass

    def set_interrupt_hint(self, hint: Any) -> None:
        pass

    def finish_turn(self, *, interrupted: bool = False) -> None:
        self.finish_calls.append(interrupted)

    def print_system(self, text: str) -> None:
        self.system_lines.append(text)


class _NoopWatcher:
    def __init__(self, cancel: Any, arm: Any) -> None:
        pass

    async def __aenter__(self) -> Any:
        return self

    async def __aexit__(self, *exc: Any) -> None:
        return None


@pytest.mark.asyncio
async def test_inline_shows_served_model_drift_line() -> None:
    from sake.agent.runtime.events import RuntimeEvent
    from sake.app.inline.app import InlineApp

    renderer = _RecordingRenderer()
    app = InlineApp(runtime=SimpleNamespace(), renderer=renderer)
    await app._on_runtime_event(
        RuntimeEvent(
            type="provider.served_model",
            data={
                "requested_model": "gpt-5.5",
                "served_model": "gpt-5.5-2026-01",
                "previous_served_model": "gpt-5.4",
            },
        )
    )
    assert renderer.system_lines == [
        "model: requested=gpt-5.5 served=gpt-5.5-2026-01 previous=gpt-5.4"
    ]


@pytest.mark.asyncio
async def test_inline_retry_notice_separates_partial_text_from_retry() -> None:
    from sake.agent.runtime.events import RuntimeEvent
    from sake.app.inline.app import InlineApp

    renderer, output = _console()
    app = InlineApp(runtime=SimpleNamespace(), renderer=renderer)
    await app._on_stream_event(StreamEvent(type="text", delta="partial response"))
    await app._on_runtime_event(RuntimeEvent(type="loop.provider_retry"))
    await app._on_stream_event(StreamEvent(type="text", delta="completed response"))
    renderer.finish_turn()

    text = output.getvalue()
    assert text.index("partial response") < text.index("Retrying")
    assert text.index("Retrying") < text.index("completed response")


@pytest.mark.asyncio
async def test_inline_submit_turn_child_task_cancel_is_interrupt_not_raise() -> None:
    """Host cancels its own child task: ``wait()`` raises CancelledError

    while the caller task was never cancelled — treated as interrupt.
    """
    from sake.app.inline.app import InlineApp

    class _ChildCancelledSubmission:
        async def wait(self) -> Any:
            child = asyncio.create_task(asyncio.sleep(10))
            child.cancel()
            with pytest.raises(asyncio.CancelledError):
                await child
            raise asyncio.CancelledError

    class _Host:
        async def submit(
            self, session_id: str, text: str, *, on_turn: Any = None
        ) -> _ChildCancelledSubmission:
            return _ChildCancelledSubmission()

    renderer = _RecordingRenderer()
    app = InlineApp(
        runtime=SimpleNamespace(),
        host=_Host(),  # type: ignore[arg-type]
        renderer=renderer,
        interrupt_factory=lambda cancel, arm: _NoopWatcher(cancel, arm),
    )
    app.session_id = "sid-1"
    await asyncio.wait_for(app._submit_turn("work"), timeout=3)
    assert renderer.finish_calls == [True]


@pytest.mark.asyncio
async def test_inline_submit_turn_self_cancel_still_raises() -> None:
    """Cancelling the caller task itself still propagates CancelledError."""
    from sake.app.inline.app import InlineApp

    entered = asyncio.Event()

    class _BlockingSubmission:
        async def wait(self) -> Any:
            entered.set()
            await asyncio.Event().wait()

    class _Host:
        async def submit(
            self, session_id: str, text: str, *, on_turn: Any = None
        ) -> _BlockingSubmission:
            return _BlockingSubmission()

    renderer = _RecordingRenderer()
    app = InlineApp(
        runtime=SimpleNamespace(),
        host=_Host(),  # type: ignore[arg-type]
        renderer=renderer,
        interrupt_factory=lambda cancel, arm: _NoopWatcher(cancel, arm),
    )
    app.session_id = "sid-1"
    task = asyncio.create_task(app._submit_turn("work"))
    await asyncio.wait_for(entered.wait(), timeout=3)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

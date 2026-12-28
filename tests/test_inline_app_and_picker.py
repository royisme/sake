"""Unit and headless tests for the primary-buffer inline UI."""

from __future__ import annotations

import asyncio
import io
import os
import pty
import re
import subprocess
import sys
import threading
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from prompt_toolkit import Application, PromptSession
from prompt_toolkit.data_structures import Size
from prompt_toolkit.formatted_text import ANSI
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.keys import Keys
from prompt_toolkit.layout import Layout, Window
from prompt_toolkit.output import DummyOutput
from rich.cells import cell_len
from rich.console import Console
from typer.testing import CliRunner

from sake.agent.harness import AdmissionDecision, Choice, Question
from sake.agent.loop.types import LoopResult, LoopStatus
from sake.agent.runtime.tool_events import ToolEvent
from sake.agent.tools.types import ToolResult
from sake.app.inline import (
    InlineApp,
    inline_ask_user,
    inline_ask_user_async,
    inline_login_wizard_async,
    inline_pick,
    inline_pick_async,
    run_inline_app,
)
from sake.app.inline import actions as actions_module
from sake.app.inline import app as app_module
from sake.app.inline import picker as picker_module
from sake.app.inline.completer import SlashCompleter
from sake.app.inline.picker import (
    CUSTOM_LABEL,
    _clip,
    _Picker,
    deny_or_first,
    inline_login_wizard,
    pick_one,
)
from sake.app.inline.renderer import InlineRenderer
from sake.app.inline.status import build_inline_status, render_toolbar_ansi
from sake.host import AgentHost, HostConfig, HostRunStatus
from sake.provider.exceptions import LlmError
from sake.provider.types.stream import StreamEvent
from sake.session import FileTapeStore

runner = CliRunner()
_CSI_RE = re.compile(r"\x1b\[([0-9;?]*)([A-Za-z])")
ENTER = b"\r"
ESC = b"\x1b"
DOWN = b"\x1b[B"
UP = b"\x1b[A"
CTRL_C = b"\x03"


def question(*labels: str, prompt: str = "Pick", **kwargs: Any) -> Question:
    return Question(
        prompt=prompt,
        options=[Choice(label=label, value=label) for label in labels],
        **kwargs,
    )


def drive(picked: Question, keys: bytes) -> str | None:
    with create_pipe_input() as pipe:
        pipe.send_bytes(keys)
        return inline_pick(picked, input=pipe, output=DummyOutput())


def rows(state: _Picker) -> list[str]:
    return [choice.label for choice in state.rows()]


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


class TestPickerState:
    def test_rows_append_custom_row_only_when_allowed(self) -> None:
        assert rows(_Picker(question("a", "b"))) == ["a", "b"]
        assert rows(_Picker(question("a", "b", allow_custom=True)))[-1] == CUSTOM_LABEL

    def test_query_filters_case_insensitively(self) -> None:
        state = _Picker(question("GPT-4o", "Claude", searchable=True))
        state.set_query("clau")
        assert rows(state) == ["Claude"]
        assert state.index == 0

    def test_filtered_out_custom_row_stays_reachable(self) -> None:
        state = _Picker(question("a", "b", allow_custom=True, searchable=True))
        state.set_query("nothing-matches")
        assert rows(state) == [CUSTOM_LABEL]

    def test_query_ignored_when_not_searchable(self) -> None:
        state = _Picker(question("a", "b"))
        state.set_query("zzz")
        assert rows(state) == ["a", "b"]

    def test_move_wraps_around(self) -> None:
        state = _Picker(question("a", "b"))
        state.move(-1)
        assert state.selected() is not None
        assert state.selected().label == "b"
        state.move(1)
        assert state.selected().label == "a"

    def test_viewport_scrolls_with_selection(self) -> None:
        state = _Picker(question(*[f"m{i}" for i in range(25)]))
        assert state.viewport() == (0, 10)
        state.index = 12
        assert state.viewport() == (7, 17)
        state.index = 24
        assert state.viewport() == (15, 25)

    def test_viewport_shows_everything_in_a_short_list(self) -> None:
        assert _Picker(question("a", "b")).viewport() == (0, 2)

    def test_selection_outside_the_rows_is_none(self) -> None:
        state = _Picker(question("a", "b"))
        state.index = 9
        assert state.selected() is None


class TestPickerRender:
    def test_selected_row_is_highlighted_and_clipped(self) -> None:
        state = _Picker(question("a-very-long-model-name", "b"))
        fragments = state.list_lines(12)
        text = "".join(piece for _, piece in fragments)
        assert fragments[0][0] == "class:selected"
        assert all(len(line) <= 12 for line in text.split("\n"))
        assert "…" in text

    def test_custom_row_is_accented_when_not_selected(self) -> None:
        state = _Picker(question("a", "b", allow_custom=True))
        state.index = 1
        custom = [f for f in state.list_lines(40) if CUSTOM_LABEL in f[1]]
        assert custom and custom[0][0] == "class:custom"

    def test_header_and_footer_reflect_mode(self) -> None:
        state = _Picker(question("a", "b", prompt="Choose"))
        assert state.header() == [("class:header", "Choose")]
        assert "Esc cancel" in state.footer()[0][1]
        state.custom = True
        assert "Esc back" in state.footer()[0][1]
        assert _Picker(question("a", "b", prompt="")).header() == []

    def test_zero_width_clip_is_empty(self) -> None:
        state = _Picker(question("a", "b"))
        rendered = "".join(piece for _, piece in state.list_lines(0))
        assert all(line == "" for line in rendered.splitlines())

    def test_cjk_labels_are_clipped_by_display_cell_width(self) -> None:
        assert cell_len(_clip("这是一个非常长的中文模型名称用于测试窄屏", 16)) <= 16
        assert _clip("中文", 1) == "…"
        state = _Picker(
            question("中文超长模型名称用于六十列手机窄屏显示溢出检查测试选项一", "b")
        )
        rendered = "".join(piece for _, piece in state.list_lines(20))
        assert all(cell_len(line) <= 20 for line in rendered.splitlines())


class TestPickerApplication:
    def test_enter_selects_the_first_option(self) -> None:
        assert drive(question("a", "b"), ENTER) == "a"

    def test_arrows_move_the_selection(self) -> None:
        assert drive(question("a", "b", "c"), DOWN + DOWN + UP + ENTER) == "b"

    def test_escape_cancels(self) -> None:
        assert drive(question("a", "b"), ESC) is None

    def test_ctrl_c_cancels(self) -> None:
        assert drive(question("a", "b"), CTRL_C) is None

    def test_typing_filters_when_searchable(self) -> None:
        assert drive(
            question("gpt-4o", "claude", searchable=True), b"clau" + ENTER
        ) == ("claude")

    def test_custom_row_accepts_free_text(self) -> None:
        keys = DOWN + DOWN + ENTER + b"my-model" + ENTER
        assert drive(question("a", "b", allow_custom=True), keys) == "my-model"

    def test_empty_custom_text_keeps_prompting(self) -> None:
        keys = DOWN + DOWN + ENTER + ENTER + ESC + ESC
        assert drive(question("a", "b", allow_custom=True), keys) is None

    def test_escape_from_custom_input_returns_to_the_list(self) -> None:
        keys = DOWN + DOWN + ENTER + ESC + DOWN + DOWN + ENTER
        assert drive(question("a", "b", allow_custom=True), keys) == "b"


class TestAskUser:
    def test_cancel_falls_back_to_the_deny_choice(self) -> None:
        asked = Question(
            prompt="Allow?",
            options=[
                Choice(label="Allow", value="allow"),
                Choice(label="Deny", value="deny"),
            ],
        )
        assert deny_or_first(asked) == "deny"
        with create_pipe_input() as pipe:
            pipe.send_bytes(ESC)
            assert inline_ask_user(asked, input=pipe, output=DummyOutput()) == "deny"

    def test_cancel_without_deny_falls_back_to_the_first_option(self) -> None:
        asked = Question(
            prompt="Pick",
            options=[Choice(label="A", value="a"), Choice(label="B", value="b")],
        )
        assert deny_or_first(asked) == "a"

    def test_selection_is_returned_verbatim(self) -> None:
        asked = Question(
            prompt="Pick",
            options=[Choice(label="A", value="a"), Choice(label="B", value="b")],
        )
        with create_pipe_input() as pipe:
            pipe.send_bytes(DOWN + ENTER)
            assert inline_ask_user(asked, input=pipe, output=DummyOutput()) == "b"


class TestLoginWizard:
    def wizard(
        self, picks: list[str | None], prompts: list[str] = (), secret: str = "sk-1"
    ) -> tuple[dict[str, str] | None, list[Question], list[str]]:
        asked: list[Question] = []
        printed: list[str] = []
        answers = iter(prompts)
        pick_iter = iter(picks)

        def ask_fn(item: Question) -> str | None:
            asked.append(item)
            return next(pick_iter)

        result = inline_login_wizard(
            ask_fn=ask_fn,
            prompt_fn=lambda label: next(answers),
            secret_prompt_fn=lambda label: secret,
            print_fn=printed.append,
        )
        return result, asked, printed

    def test_full_flow_persists_profile_and_model(self, monkeypatch) -> None:
        call: dict[str, object] = {}
        saved: dict[str, str] = {}

        async def fake_login(name, provider, *, base_url, api_key):
            call.update(
                name=name, provider=provider, base_url=base_url, api_key=api_key
            )
            return ["gpt-a", "gpt-b"]

        monkeypatch.setattr(picker_module.auth, "login", fake_login)
        monkeypatch.setattr(
            picker_module.auth,
            "select_model",
            lambda name, model: saved.update(profile=name, model=model),
        )
        result, asked, printed = self.wizard(
            ["anthropic", "gpt-b"], ["work", "https://proxy.example"]
        )
        assert result == {"profile": "work", "model": "gpt-b"}
        assert call == {
            "name": "work",
            "provider": "anthropic",
            "base_url": "https://proxy.example",
            "api_key": "sk-1",
        }
        assert asked[-1].searchable and asked[-1].allow_custom
        assert saved == {"profile": "work", "model": "gpt-b"}
        assert "Saved work@gpt-b" in printed

    def test_blank_profile_name_defaults_to_the_provider(self, monkeypatch) -> None:
        async def fake_login(name, provider, **kwargs):
            return []

        monkeypatch.setattr(picker_module.auth, "login", fake_login)
        monkeypatch.setattr(picker_module.auth, "select_model", lambda n, m: None)
        result, _, _ = self.wizard(["openai"], ["", "", "gpt-x"])
        assert result == {"profile": "openai", "model": "gpt-x"}

    def test_single_model_skips_the_picker(self, monkeypatch) -> None:
        async def fake_login(name, provider, **kwargs):
            return ["only-one"]

        monkeypatch.setattr(picker_module.auth, "login", fake_login)
        monkeypatch.setattr(picker_module.auth, "select_model", lambda n, m: None)
        result, asked, _ = self.wizard(["openai"], ["p", ""])
        assert result == {"profile": "p", "model": "only-one"}
        assert len(asked) == 1

    def test_provider_cancel_returns_none(self) -> None:
        result, _, printed = self.wizard([None])
        assert result is None
        assert printed == ["Login cancelled."]

    def test_missing_api_key_cancels(self) -> None:
        result, _, printed = self.wizard(["openai"], ["p", ""], secret="")
        assert result is None
        assert any("API key is required" in line for line in printed)

    def test_provider_error_is_reported_not_raised(self, monkeypatch) -> None:
        async def fake_login(name, provider, **kwargs):
            raise LlmError("401 invalid key")

        monkeypatch.setattr(picker_module.auth, "login", fake_login)
        result, _, printed = self.wizard(["openai"], ["p", ""])
        assert result is None
        assert any("Login failed: 401 invalid key" in line for line in printed)

    def test_missing_model_cancels(self, monkeypatch) -> None:
        async def fake_login(name, provider, **kwargs):
            return []

        monkeypatch.setattr(picker_module.auth, "login", fake_login)
        result, _, printed = self.wizard(["openai"], ["p", "", ""])
        assert result is None
        assert any("model is required" in line for line in printed)

    def test_pick_one_skips_the_prompt_for_a_single_label(self) -> None:
        assert pick_one(lambda item: "never", "Pick", ["solo"]) == "solo"
        assert pick_one(lambda item: "never", "Pick", []) is None


class Call(SimpleNamespace):
    name: str
    args: tuple[Any, ...]
    kwargs: dict[str, Any]


class FakeRenderer:
    """Records every renderer call as ``(name, args, kwargs)``."""

    def __init__(self) -> None:
        self.calls: list[Call] = []
        self.tool_detail = False

    def __getattr__(self, name: str):
        def record(*args: Any, **kwargs: Any) -> None:
            self.calls.append(Call(name=name, args=args, kwargs=kwargs))

        return record

    def print_tool_detail(self, index: int | None = None) -> bool:
        self.calls.append(Call(name="print_tool_detail", args=(index,), kwargs={}))
        return self.tool_detail

    def messages(self, name: str) -> list[Call]:
        return [call for call in self.calls if call.name == name]

    def last(self, name: str) -> Any:
        return self.messages(name)[-1].args[0]


class FakeStore:
    def __init__(self, metas: list[Any] | None = None) -> None:
        self.metas = metas or []

    def list(self, **kwargs: Any) -> list[Any]:
        return self.metas


class FakeRuntime:
    def __init__(self, entries: list[Any] | None = None, sid: str = "sid-1") -> None:
        self.session = SimpleNamespace(stream_sinks=[], tool_event_sinks=[])
        self.record = SimpleNamespace(
            tape=SimpleNamespace(entries=list(entries or [])),
            meta=SimpleNamespace(id=sid, title="first"),
        )
        self.store = FakeStore()
        self.commands: dict[str, Any] = {}
        self.profile = "coding"
        self.model = "fake-model"
        self.provider = None
        self.workspace = Path(".")
        self.submitted: list[str] = []
        self.switched: list[tuple[str, str]] = []

    async def submit_user(self, text: str) -> Any:
        self.submitted.append(text)
        return SimpleNamespace(status="completed")

    def switch_provider(self, client: Any, *, profile: str, model: str) -> None:
        self.switched.append((profile, model))


class FakeSubmission:
    def __init__(self, result: Any) -> None:
        self.result = result

    async def wait(self) -> Any:
        return self.result


class FakeHost:
    def __init__(
        self, status: HostRunStatus = HostRunStatus.IDLE, session_id: str = "sid-1"
    ) -> None:
        self.status = status
        self.session_id = session_id
        self.decision = AdmissionDecision.PROCESS
        self.adopted: list[Any] = []
        self.submitted: list[tuple[str, str]] = []
        self.cancelled: list[str] = []
        self.opened: list[str | None] = []
        self.started = 0
        self.stopped = 0

    def adopt(self, runtime: Any) -> str:
        self.adopted.append(runtime)
        self.session_id = runtime.record.meta.id
        return self.session_id

    async def start(self) -> None:
        self.started += 1

    async def stop(self) -> None:
        self.stopped += 1

    async def submit(self, session_id: str, text: str, *, on_turn: Any = None) -> Any:
        self.submitted.append((session_id, text))
        result = await on_turn(SimpleNamespace(decision=self.decision))
        return FakeSubmission(result)

    async def cancel(self, session_id: str) -> None:
        self.cancelled.append(session_id)

    def open_session(self, session_id: str | None = None) -> FakeRuntime:
        self.opened.append(session_id)
        self.session_id = session_id or "new-sid"
        return FakeRuntime(sid=self.session_id)

    def list_sessions(self) -> list[Any]:
        return [SimpleNamespace(id="sid-1")]

    def snapshot(self, session_id: str) -> Any:
        return SimpleNamespace(status=self.status)

    def get_session(self, session_id: str) -> Any:
        return None


class FakePromptSession:
    def __init__(self, lines: list[Any]) -> None:
        self.lines = list(lines)
        self.default_buffer = SimpleNamespace(text="draft")
        self.prompts = 0
        self.defaults: list[str] = []

    async def prompt_async(self, default: str = "") -> str:
        self.prompts += 1
        self.defaults.append(default)
        item = self.lines.pop(0)
        if isinstance(item, BaseException):
            raise item
        return str(item)


class FakePromptApp:
    """The prompt_toolkit ``Application`` surface the key bindings touch."""

    def __init__(self, text: str = "") -> None:
        self.app = self
        self.current_buffer = SimpleNamespace(text=text, reset=self.reset)
        self.exited: list[Any] = []
        self.invalidated = 0
        self.cleared = 0
        self.renderer = SimpleNamespace(clear=self.clear)

    def reset(self) -> None:
        self.current_buffer.text = ""

    def clear(self) -> None:
        self.cleared += 1

    def invalidate(self) -> None:
        self.invalidated += 1

    def exit(self, exception: Any = None) -> None:
        self.exited.append(exception)


def make_app(
    *,
    runtime: Any = None,
    host: Any = None,
    renderer: Any = None,
    workspace: Path | None = None,
    **kwargs: Any,
) -> InlineApp:
    return InlineApp(
        workspace=workspace if workspace is not None else Path("."),
        runtime=runtime if runtime is not None else FakeRuntime(),
        host=host if host is not None else FakeHost(),
        renderer=renderer if renderer is not None else FakeRenderer(),
        **kwargs,
    )


def key_handler(fake: InlineApp, keys: tuple[str, ...]) -> Any:
    return next(b.handler for b in fake._key_bindings().bindings if b.keys == keys)


class TestInlineAppStart:
    async def test_start_attaches_sinks_adopts_host_and_greets(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
        runtime, host, renderer = FakeRuntime(), FakeHost(), FakeRenderer()
        fake = make_app(
            runtime=runtime, host=host, renderer=renderer, workspace=tmp_path
        )
        await fake.start()
        assert runtime.session.stream_sinks == [fake._on_stream_event]
        assert runtime.session.tool_event_sinks == [fake._on_tool_event]
        assert host.adopted == [runtime]
        assert fake.session_id == "sid-1"
        assert fake.router is not None
        welcome = renderer.messages("print_welcome")[0]
        assert welcome.kwargs["workspace"] == str(tmp_path)
        assert welcome.kwargs["model"] == "fake-model"
        assert not renderer.messages("print_replay")

    async def test_start_builds_runtime_through_the_trust_gate(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
        runtime = FakeRuntime()

        def fake_build(*_args: Any, **kwargs: Any) -> FakeRuntime:
            runtime.session.stream_sinks.extend(kwargs.get("stream_sinks") or [])
            runtime.session.tool_event_sinks.extend(
                kwargs.get("tool_event_sinks") or []
            )
            return runtime

        monkeypatch.setattr("sake.app.build.build_app_runtime", fake_build)
        asked: list[Question] = []

        def ask_fn(item: Question) -> str:
            asked.append(item)
            return "yes"

        fake = InlineApp(
            workspace=tmp_path, host=FakeHost(), renderer=FakeRenderer(), ask_fn=ask_fn
        )
        await fake.start()
        assert fake.trusted is True
        assert asked and "Trust the files" in asked[0].prompt
        assert runtime.session.stream_sinks == [fake._on_stream_event]
        assert fake.session_id == "sid-1"

    async def test_saved_trust_skips_the_prompt(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
        monkeypatch.setattr(
            "sake.app.build.build_app_runtime", lambda *a, **k: FakeRuntime()
        )
        monkeypatch.setattr(
            app_module.config, "trust_decision", lambda workspace: False
        )
        asked: list[Question] = []
        fake = InlineApp(
            workspace=tmp_path,
            host=FakeHost(),
            renderer=FakeRenderer(),
            ask_fn=lambda item: asked.append(item) or "yes",
        )
        await fake.start()
        assert fake.trusted is False
        assert not asked

    async def test_start_replays_an_existing_tape(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
        renderer = FakeRenderer()
        fake = make_app(
            runtime=FakeRuntime([object()]),
            renderer=renderer,
            workspace=tmp_path,
            session_id="old-sid",
        )
        await fake.start()
        assert renderer.messages("print_replay")

    async def test_owned_host_is_started_and_stopped(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
        host = FakeHost()
        fake = InlineApp(
            workspace=tmp_path,
            runtime=FakeRuntime(),
            renderer=FakeRenderer(),
            host=host,
        )
        fake.host_owned = True
        await fake.start()
        assert host.started == 1
        await fake.shutdown()
        assert host.stopped == 1

    async def test_injected_host_is_left_to_its_owner(self) -> None:
        host = FakeHost()
        fake = make_app(host=host)
        await fake.start()
        await fake.shutdown()
        assert (host.started, host.stopped) == (0, 0)


class TestInlineAppTurns:
    async def test_plain_text_runs_one_turn_through_the_host(self) -> None:
        runtime, host, renderer = FakeRuntime(), FakeHost(), FakeRenderer()
        fake = make_app(runtime=runtime, host=host, renderer=renderer)
        await fake.start()
        assert await fake.handle_submission("hello") is False
        assert runtime.submitted == ["hello"]
        assert host.submitted == [("sid-1", "hello")]
        assert renderer.messages("print_user")[0].args == ("hello",)
        assert renderer.messages("begin_turn")
        assert renderer.messages("finish_turn")[0].kwargs == {"interrupted": False}

    async def test_queued_turn_is_acknowledged_not_run(self) -> None:
        runtime, renderer = FakeRuntime(), FakeRenderer()
        host = FakeHost()
        host.decision = AdmissionDecision.FOLLOW_UP
        fake = make_app(runtime=runtime, host=host, renderer=renderer)
        await fake.start()
        await fake.handle_submission("later")
        assert runtime.submitted == []
        assert "Queued" in renderer.last("print_system")

    async def test_interrupt_watcher_arms_and_cancels_the_run(self) -> None:
        host, renderer = FakeHost(), FakeRenderer()
        captured: dict[str, Any] = {}

        class Watcher:
            def __init__(self, cancel: Any, arm: Any) -> None:
                captured.update(cancel=cancel, arm=arm)

            async def __aenter__(self) -> Watcher:
                return self

            async def __aexit__(self, *exc: Any) -> None:
                return None

        class InterruptibleRuntime(FakeRuntime):
            async def submit_user(self, text: str) -> Any:
                captured["arm"]()
                captured["cancel"]()
                return await super().submit_user(text)

        fake = make_app(
            runtime=InterruptibleRuntime(),
            host=host,
            renderer=renderer,
            interrupt_factory=lambda cancel, arm: Watcher(cancel, arm),
        )
        await fake.start()
        await fake.handle_submission("work")
        assert renderer.messages("set_interrupt_hint")[0].args == (
            "Esc twice to interrupt",
        )
        assert host.cancelled == ["sid-1"]
        assert renderer.messages("finish_turn")[0].kwargs == {"interrupted": True}


class TestInlineAppCommands:
    async def test_quit_returns_true(self) -> None:
        fake = make_app()
        await fake.start()
        assert await fake.handle_submission("/quit") is True

    async def test_clear_clears_the_screen_and_resets_the_session(
        self, monkeypatch
    ) -> None:
        host = FakeHost()
        fake = make_app(host=host)
        await fake.start()
        cleared: list[bool] = []
        monkeypatch.setattr(
            fake, "_clear_screen", lambda *, scrollback=True: cleared.append(scrollback)
        )
        assert await fake.handle_submission("/clear") is False
        assert cleared == [True]
        assert host.opened == [None]
        assert fake.session_id == "new-sid"
        assert fake.renderer.messages("clear_records")
        assert "cleared" in fake.renderer.last("print_system").lower()

    async def test_expand_without_tool_output_reports_a_hint(self) -> None:
        fake = make_app()
        await fake.start()
        await fake.handle_submission("/expand 2")
        assert fake.renderer.messages("print_tool_detail")[0].args == (2,)
        assert not fake.renderer.messages("print_system")

    async def test_expand_reports_detail_when_available(self) -> None:
        renderer = FakeRenderer()
        renderer.tool_detail = True
        fake = make_app(renderer=renderer)
        await fake.start()
        await fake.handle_submission("/expand")
        assert not renderer.messages("print_system")

    async def test_sessions_picker_switches_to_the_chosen_session(self) -> None:
        runtime, host = FakeRuntime(), FakeHost()
        runtime.store = FakeStore(
            [SimpleNamespace(id="sid-2", title="second", updated=datetime.now(UTC))]
        )
        asked: list[Question] = []

        def ask_fn(item: Question) -> str:
            asked.append(item)
            return "sid-2"

        fake = make_app(runtime=runtime, host=host, ask_fn=ask_fn)
        await fake.start()
        await fake.handle_submission("/sessions")
        assert fake.runtime is not runtime
        assert fake.session_id == host.session_id == "sid-2"
        assert len(asked[0].options) == 2
        assert fake.router is not None

    async def test_sessions_picker_can_open_a_new_session(self) -> None:
        runtime = FakeRuntime()
        runtime.store = FakeStore(
            [SimpleNamespace(id="sid-2", title="x", updated=datetime.now(UTC))]
        )
        host = FakeHost()
        fake = make_app(
            runtime=runtime, host=host, ask_fn=lambda item: app_module.NEW_SESSION
        )
        await fake.start()
        await fake.handle_submission("/sessions")
        assert host.opened == [None]
        assert fake.session_id == "new-sid"

    async def test_sessions_without_history_says_so(self) -> None:
        fake = make_app()
        await fake.start()
        await fake.handle_submission("/sessions")
        assert fake.renderer.last("print_system") == "No saved sessions."

    async def test_sessions_cancel_keeps_the_current_session(self) -> None:
        runtime = FakeRuntime()
        runtime.store = FakeStore(
            [SimpleNamespace(id="sid-2", title="x", updated=datetime.now(UTC))]
        )
        fake = make_app(runtime=runtime, ask_fn=lambda item: None)
        await fake.start()
        await fake.handle_submission("/sessions")
        assert fake.runtime is runtime

    async def test_switching_to_the_active_session_is_a_noop(self) -> None:
        runtime = FakeRuntime()
        fake = make_app(runtime=runtime)
        await fake.start()
        fake._switch_session("sid-1")
        assert fake.runtime is runtime

    async def test_profile_switch_rebuilds_the_runtime(
        self, monkeypatch, tmp_path: Path
    ) -> None:
        rebuilt = FakeRuntime(sid="sid-3")
        monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
        monkeypatch.setattr("sake.app.build.build_app_runtime", lambda *a, **k: rebuilt)
        fake = make_app(workspace=tmp_path)
        await fake.start()
        await fake.handle_submission("/profile coding")
        assert fake.runtime is rebuilt
        assert fake.session_id == "sid-3"
        assert fake.renderer.last("print_system") == (
            "Switched agent persona to coding "
            "(new session started; previous session saved in /sessions)."
        )

    async def test_profile_unknown_name_is_reported(self, tmp_path: Path) -> None:
        fake = make_app(workspace=tmp_path)
        await fake.start()
        await fake.handle_submission("/profile nope")
        assert "Unknown agent persona: nope" in fake.renderer.last("print_system")

    async def test_profile_picker_uses_the_discovered_names(
        self, monkeypatch, tmp_path: Path
    ) -> None:
        monkeypatch.setattr(
            "sake.app.build.build_app_runtime", lambda *a, **k: FakeRuntime()
        )
        fake = make_app(workspace=tmp_path, ask_fn=lambda item: "coding")
        await fake.start()
        await fake.handle_submission("/profile")
        assert fake.renderer.last("print_system") == (
            "Switched agent persona to coding "
            "(new session started; previous session saved in /sessions)."
        )

    async def test_login_wizard_applies_the_saved_profile(self, monkeypatch) -> None:
        fake = make_app()
        await fake.start()

        async def fake_wizard(**kwargs: Any) -> dict[str, str]:
            return {"profile": "work", "model": "m"}

        monkeypatch.setattr(app_module.picker, "inline_login_wizard_async", fake_wizard)
        monkeypatch.setattr(app_module.auth, "current_client", lambda: "client")
        await fake.handle_submission("/login")
        assert fake.runtime.switched == [("work", "m")]

    async def test_login_cancel_leaves_the_provider_alone(self, monkeypatch) -> None:
        fake = make_app()
        await fake.start()

        async def fake_wizard(**kwargs: Any) -> None:
            return None

        monkeypatch.setattr(app_module.picker, "inline_login_wizard_async", fake_wizard)
        await fake.handle_submission("/provider add")
        assert fake.runtime.switched == []

    async def test_editor_round_trips_the_draft(
        self, monkeypatch, tmp_path: Path
    ) -> None:
        script = tmp_path / "editor.sh"
        script.write_text('#!/bin/sh\nprintf "edited draft" > "$1"\n', encoding="utf-8")
        script.chmod(0o755)
        monkeypatch.setenv("EDITOR", str(script))
        session = FakePromptSession([])
        fake = make_app(prompt_session=session)
        await fake.start()
        await fake.handle_submission("/editor")
        assert session.default_buffer.text == "edited draft"
        assert "Edited draft" in fake.renderer.last("print_system")

    async def test_router_message_and_quit_flag(self, monkeypatch) -> None:
        fake = make_app()
        await fake.start()

        async def run(text: str) -> Any:
            return SimpleNamespace(
                message="opened", should_quit=False, prompt=None, effect=None
            )

        monkeypatch.setattr(fake, "_router", lambda: SimpleNamespace(run=run))
        assert await fake.handle_submission("/help") is False
        assert fake.renderer.last("print_system") == "opened"

        async def quit_run(text: str) -> Any:
            return SimpleNamespace(
                message="bye", should_quit=True, prompt=None, effect=None
            )

        monkeypatch.setattr(fake, "_router", lambda: SimpleNamespace(run=quit_run))
        assert await fake.handle_submission("/exit-custom") is True

    async def test_router_prompt_is_submitted_as_a_turn(self, monkeypatch) -> None:
        runtime, host = FakeRuntime(), FakeHost()
        fake = make_app(runtime=runtime, host=host)
        await fake.start()

        async def run(text: str) -> Any:
            return SimpleNamespace(
                message="", should_quit=False, prompt="expanded", effect=None
            )

        monkeypatch.setattr(fake, "_router", lambda: SimpleNamespace(run=run))
        await fake.handle_submission("/goal activate")
        assert runtime.submitted == ["expanded"]

    async def test_real_router_renders_help(self) -> None:
        fake = make_app()
        await fake.start()
        await fake.handle_submission("/help")
        assert "/quit" in fake.renderer.last("print_system")


class TestInlineAppKeys:
    def test_bindings_cover_the_documented_keys(self) -> None:
        fake = make_app()
        assert {b.keys for b in fake._key_bindings().bindings} == {
            (Keys.ControlM,),
            (Keys.ControlJ,),
            (Keys.Escape, Keys.ControlM),
            (Keys.ControlC,),
            (Keys.ControlP,),
            (Keys.ControlO,),
            (Keys.ControlD,),
            (Keys.ControlL,),
            (Keys.ShiftUp,),
            (Keys.ShiftDown,),
            (Keys.ControlX, "="),
            (Keys.ControlX, "-"),
        }

    def test_ctrl_c_clears_a_non_empty_draft(self) -> None:
        fake = make_app()
        event = FakePromptApp(text="draft")
        fake._ctrl_c(event)
        assert event.current_buffer.text == ""
        assert not event.exited

    def test_ctrl_c_twice_on_an_empty_prompt_exits(self) -> None:
        fake = make_app()
        event = FakePromptApp()
        fake._ctrl_c(event)
        assert fake.renderer.last("print_system") == "Press Ctrl+C again to exit"
        fake._ctrl_c(event)
        assert isinstance(event.exited[0], app_module._ExitPrompt)
        assert event.exited[0].confirm is False

    def test_ctrl_c_rearms_after_the_window(self, monkeypatch) -> None:
        fake = make_app()
        event = FakePromptApp()
        fake._ctrl_c(event)
        monkeypatch.setattr(app_module.time, "monotonic", lambda: 1e9)
        fake._ctrl_c(event)
        assert not event.exited
        assert fake._ctrl_c_armed_at == 1e9

    def test_ctrl_c_clearing_a_draft_disarms_the_exit(self) -> None:
        fake = make_app()
        fake._ctrl_c(FakePromptApp())
        assert fake._ctrl_c_armed_at is not None
        fake._ctrl_c(FakePromptApp(text="typed"))
        assert fake._ctrl_c_armed_at is None

    def test_ctrl_d_on_an_empty_prompt_requests_a_confirmed_exit(self) -> None:
        fake = make_app()
        event = FakePromptApp()
        key_handler(fake, ("c-d",))(event)
        assert isinstance(event.exited[0], app_module._ExitPrompt)
        assert event.exited[0].confirm is True

    def test_ctrl_d_ignores_a_non_empty_draft(self) -> None:
        fake = make_app()
        event = FakePromptApp(text="keep me")
        key_handler(fake, ("c-d",))(event)
        assert not event.exited

    def test_ctrl_p_cycles_models(self, monkeypatch) -> None:
        fake = make_app()
        monkeypatch.setattr(app_module, "cycle_next_model", lambda runtime: "Switched")
        event = FakePromptApp()
        key_handler(fake, ("c-p",))(event)
        assert fake.renderer.last("print_system") == "Switched"
        assert event.invalidated == 1

    def test_ctrl_p_without_alternatives_explains(self, monkeypatch) -> None:
        fake = make_app()
        monkeypatch.setattr(app_module, "cycle_next_model", lambda runtime: None)
        key_handler(fake, ("c-p",))(FakePromptApp())
        assert "Need two configured models" in fake.renderer.last("print_system")

    def test_ctrl_o_expands_tool_output(self) -> None:
        renderer = FakeRenderer()
        renderer.tool_detail = True
        fake = make_app(renderer=renderer)
        key_handler(fake, ("c-o",))(FakePromptApp())
        assert renderer.messages("print_tool_detail")

    def test_ctrl_o_without_output_reports_a_hint(self) -> None:
        fake = make_app()
        event = FakePromptApp()
        key_handler(fake, ("c-o",))(event)
        assert fake.renderer.messages("print_tool_detail")
        assert not fake.renderer.messages("print_system")
        assert event.invalidated == 1

    def test_ctrl_l_clears_the_screen(self, monkeypatch) -> None:
        fake = make_app()
        cleared: list[bool] = []
        monkeypatch.setattr(
            fake, "_clear_screen", lambda *, scrollback=True: cleared.append(scrollback)
        )
        event = FakePromptApp()
        key_handler(fake, ("c-l",))(event)
        assert cleared == [False]
        assert event.cleared == 1
        assert event.invalidated == 1

    def test_enter_submits_and_control_j_inserts_a_newline(self) -> None:
        fake = make_app()
        inserted: list[str] = []
        applied: list[Any] = []
        buffer = SimpleNamespace(
            text="",
            complete_state=SimpleNamespace(current_completion="COMP"),
            apply_completion=applied.append,
            validate_and_handle=lambda: inserted.append("submit"),
            insert_text=inserted.append,
        )
        event = SimpleNamespace(current_buffer=buffer)
        enter_handlers = [
            b.handler
            for b in fake._key_bindings().bindings
            if b.keys == (Keys.ControlM,)
        ]
        assert len(enter_handlers) == 2
        enter_handlers[0](event)
        enter_handlers[1](event)
        key_handler(fake, (Keys.ControlJ,))(event)
        key_handler(fake, (Keys.Escape, Keys.ControlM))(event)
        assert applied == ["COMP"]
        assert inserted == ["submit", "\n", "\n"]


class TestInlineAppSurface:
    def test_placeholder_fits_a_mobile_viewport(self) -> None:
        assert app_module.INLINE_PLACEHOLDER == ""

    def test_prompt_session_configures_the_inline_surface(self, monkeypatch) -> None:
        captured: dict[str, Any] = {}
        monkeypatch.setattr(
            app_module, "PromptSession", lambda **kwargs: captured.update(kwargs)
        )
        fake = make_app(completer_factory=lambda provider, **kw: "completer")
        fake._prompt_app()
        assert captured["multiline"] is False
        assert captured["complete_while_typing"] is True
        assert captured["completer"] == "completer"
        assert captured["placeholder"] is None

    def test_completer_reads_the_live_runtime_commands(self) -> None:
        seen: list[dict[str, Any]] = []
        fake = make_app(
            completer_factory=lambda provider, **kw: seen.append(provider())
        )
        fake._completer()
        fake.runtime.commands["/x"] = "desc"
        fake._completer()
        assert "/x" not in seen[0]
        assert seen[1]["/x"] == "desc"

    def test_toolbar_renders_with_the_live_width(self, monkeypatch) -> None:
        monkeypatch.setattr(
            app_module.shutil,
            "get_terminal_size",
            lambda *a, **kw: os.terminal_size((100, 24)),
        )
        widths: list[int] = []
        fake = make_app(
            status_builder=lambda runtime, **kwargs: "snapshot",
            toolbar_renderer=lambda snapshot, width: widths.append(width) or "row",
        )
        assert fake._toolbar().value == "row"
        assert widths == [100]

    def test_toolbar_is_empty_without_a_runtime(self) -> None:
        assert InlineApp()._toolbar() == ""

    def test_toolbar_passes_formatted_text_through(self) -> None:
        fake = make_app(
            status_builder=lambda runtime, **kwargs: "snapshot",
            toolbar_renderer=lambda snapshot, width: ANSI("styled"),
        )
        assert fake._toolbar().value == "styled"

    def test_status_builder_sees_the_active_session(self) -> None:
        seen: list[dict[str, Any]] = []
        fake = make_app(
            status_builder=lambda runtime, **kwargs: seen.append(kwargs) or "s",
            toolbar_renderer=lambda snapshot, width: "row",
        )
        fake._toolbar()
        assert seen == [{"host": fake.host, "active_session_id": None}]

    async def test_stream_and_tool_sinks_forward_to_the_renderer(self) -> None:
        renderer = FakeRenderer()
        fake = make_app(renderer=renderer)
        await fake._on_stream_event("stream-event")
        await fake._on_tool_event("tool-event")
        assert renderer.messages("on_stream_event")[0].args == ("stream-event",)
        assert renderer.messages("on_tool_event")[0].args == ("tool-event",)

    def test_detach_removes_the_sinks(self) -> None:
        runtime = FakeRuntime()
        fake = make_app(runtime=runtime)
        fake._attach(runtime)
        fake._detach(runtime)
        assert runtime.session.stream_sinks == []
        assert runtime.session.tool_event_sinks == []

    def test_clear_screen_writes_the_reset_sequence(self, monkeypatch) -> None:
        written: list[str] = []
        monkeypatch.setattr(
            app_module.sys,
            "stdout",
            SimpleNamespace(write=written.append, flush=lambda: None),
        )
        make_app()._clear_screen()
        assert written == ["\x1b[2J\x1b[3J\x1b[H"]


class TestInlineAppLoop:
    async def test_run_async_handles_input_then_eof(self) -> None:
        runtime, host = FakeRuntime(), FakeHost()
        fake = make_app(
            runtime=runtime,
            host=host,
            prompt_session=FakePromptSession(["  hello  ", EOFError()]),
        )
        fake.host_owned = True
        await fake.run_async()
        assert runtime.submitted == ["hello"]
        assert fake.renderer.messages("print_goodbye")
        assert host.stopped == 1

    async def test_run_async_exits_on_a_confirmed_ctrl_d(self) -> None:
        fake = make_app(
            prompt_session=FakePromptSession([app_module._ExitPrompt(confirm=True)])
        )
        await fake.run_async()
        assert fake.renderer.messages("print_goodbye")

    async def test_run_async_continues_when_the_exit_is_declined(self) -> None:
        session = FakePromptSession(
            [app_module._ExitPrompt(confirm=True), "still here", EOFError()]
        )
        fake = make_app(prompt_session=session, ask_fn=lambda item: "no")
        fake.host = FakeHost(HostRunStatus.RUNNING)
        await fake.run_async()
        assert "still here" in fake.runtime.submitted

    @pytest.mark.parametrize("kind", ["user", "meta_update"])
    async def test_goodbye_offers_resume_only_for_a_conversation(
        self, kind: str
    ) -> None:
        runtime = FakeRuntime([SimpleNamespace(kind_value=kind, payload={})])
        fake = make_app(runtime=runtime, prompt_session=FakePromptSession([EOFError()]))
        await fake.run_async()
        banner = fake.renderer.last("print_goodbye")
        if kind == "user":
            assert f"sake --inline --resume {fake.session_id}" in banner
        else:
            assert banner is None

    async def test_run_async_stops_when_the_exit_is_confirmed(self) -> None:
        fake = make_app(
            prompt_session=FakePromptSession([app_module._ExitPrompt(confirm=True)]),
            ask_fn=lambda item: "yes",
        )
        fake.host = FakeHost(HostRunStatus.RUNNING)
        await fake.run_async()
        assert fake.renderer.messages("print_goodbye")

    async def test_confirm_exit_is_immediate_when_idle(self) -> None:
        asked: list[Question] = []
        fake = make_app(ask_fn=lambda item: asked.append(item) or "yes")
        fake.host = FakeHost(HostRunStatus.IDLE)
        assert await fake._confirm_exit() is True
        assert not asked

    async def test_confirm_exit_is_immediate_without_a_host(self) -> None:
        fake = make_app()
        fake.host = None
        assert await fake._confirm_exit() is True

    def test_run_builds_a_coroutine_for_asyncio(self, monkeypatch) -> None:
        fake = make_app()
        seen: list[Any] = []

        def fake_run(coro: Any) -> None:
            seen.append(coro)
            coro.close()

        monkeypatch.setattr(app_module.asyncio, "run", fake_run)
        fake.run()
        assert len(seen) == 1

    def test_run_inline_app_builds_and_runs_the_app(self, monkeypatch) -> None:
        captured: dict[str, Any] = {}

        async def fake_run_async(self) -> None:
            captured.update(
                workspace=self.workspace,
                session_id=self.session_id,
                continue_latest=self.continue_latest,
            )

        monkeypatch.setattr(app_module.InlineApp, "run_async", fake_run_async)
        run_inline_app(workspace=Path("/tmp/x"), session_id="s", continue_latest=True)
        assert captured == {
            "workspace": Path("/tmp/x"),
            "session_id": "s",
            "continue_latest": True,
        }


class TestCliRouting:
    def test_default_launches_the_textual_tui(self, monkeypatch) -> None:
        from sake.app.tui import SakeApp
        from sake.cli import app as cli

        launched: dict[str, Any] = {}

        def fake_run(self) -> None:
            launched.update(
                workspace=self.workspace,
                session_id=self.session_id,
                continue_latest=self.continue_latest,
            )

        monkeypatch.delenv("SAKE_UI", raising=False)
        monkeypatch.setattr(SakeApp, "run", fake_run)
        result = runner.invoke(cli, ["--resume", "sid-1"])
        assert result.exit_code == 0
        assert launched == {
            "workspace": Path.cwd(),
            "session_id": "sid-1",
            "continue_latest": False,
        }

    def test_inline_flag_launches_the_inline_ui(self, monkeypatch) -> None:
        from sake.cli import app as cli

        called: dict[str, Any] = {}
        monkeypatch.delenv("SAKE_UI", raising=False)
        monkeypatch.setattr(
            "sake.app.inline.run_inline_app", lambda **kwargs: called.update(kwargs)
        )
        result = runner.invoke(cli, ["--inline", "--continue"])
        assert result.exit_code == 0
        assert called["continue_latest"] is True

    def test_sake_ui_env_selects_the_inline_ui(self, monkeypatch) -> None:
        from sake.cli import app as cli

        called: dict[str, Any] = {}
        monkeypatch.setenv("SAKE_UI", "INLINE")
        monkeypatch.setattr(
            "sake.app.inline.run_inline_app", lambda **kwargs: called.update(kwargs)
        )
        assert runner.invoke(cli, ["--resume", "sid-1"]).exit_code == 0
        assert called["session_id"] == "sid-1"

    def test_tui_flag_overrides_sake_ui_inline_env(self, monkeypatch) -> None:
        from sake.app.tui import SakeApp
        from sake.cli import app as cli

        launched: dict[str, Any] = {}

        def fake_run(self) -> None:
            launched.update(workspace=self.workspace, session_id=self.session_id)

        monkeypatch.setenv("SAKE_UI", "inline")
        monkeypatch.setattr(SakeApp, "run", fake_run)
        result = runner.invoke(cli, ["--tui", "--resume", "sid-1"])
        assert result.exit_code == 0
        assert launched == {"workspace": Path.cwd(), "session_id": "sid-1"}

    def test_cli_attribute_resolves_the_tui_class_lazily(self) -> None:
        from sake import cli

        assert cli.SakeApp.__name__ == "SakeApp"
        assert not hasattr(cli, "does_not_exist")

    def test_importing_the_cli_never_loads_textual(self) -> None:
        code = (
            "import sys, sake.cli;"
            "assert 'textual' not in sys.modules, 'textual imported eagerly';"
            "assert 'sake.app.tui' not in sys.modules"
        )
        subprocess.run([sys.executable, "-c", code], check=True)


class TestInlineRegressions:
    async def test_vt100_output_never_emits_disable_autowrap_or_alt_screen(
        self,
    ) -> None:
        buf = io.StringIO()
        output = actions_module.PrimaryBufferVt100Output(
            buf, lambda: Size(rows=24, columns=60)
        )
        picked = question("gpt-4o", "claude-sonnet", prompt="Pick model")
        with create_pipe_input() as pipe:
            pipe.send_bytes(DOWN + ENTER)
            chosen = await inline_pick_async(picked, input=pipe, output=output)
        assert chosen == "claude-sonnet"

        prompt_buf = io.StringIO()
        prompt_out = actions_module.PrimaryBufferVt100Output(
            prompt_buf, lambda: Size(rows=24, columns=60)
        )
        fake = make_app(
            status_builder=lambda runtime, **kw: "snap",
            toolbar_renderer=lambda snap, width: ANSI("row1\nrow2"),
        )
        session: PromptSession[str] = PromptSession(
            message="› ",  # noqa: RUF001
            completer=SlashCompleter(dict),
            bottom_toolbar=fake._toolbar,
            key_bindings=fake._key_bindings(),
            erase_when_done=True,
            input=None,
            output=prompt_out,
        )
        with create_pipe_input() as pipe:
            session.app.input = pipe
            pipe.send_bytes(b"hello" + ENTER)
            entered = await session.prompt_async()
        assert entered == "hello"

        for raw in (buf.getvalue(), prompt_buf.getvalue()):
            assert "\x1b[?7l" not in raw
            assert "\x1b[?1049h" not in raw

    def test_create_inline_output_uses_primary_vt100_on_real_pty(self) -> None:
        master, slave = pty.openpty()
        stream = os.fdopen(slave, "w", encoding="utf-8")
        try:
            out = actions_module.create_inline_output(stream)
            assert isinstance(out, actions_module.PrimaryBufferVt100Output)
        finally:
            stream.close()
            os.close(master)

    async def test_multiline_approval_prompt_is_fully_visible(self) -> None:
        buf = io.StringIO()
        output = actions_module.PrimaryBufferVt100Output(
            buf, lambda: Size(rows=24, columns=60)
        )
        approval = Question(
            prompt="Approve bash?\ncommand: pytest -q\ncwd: /tmp/repo\nrisk: medium",
            options=[
                Choice(label="Allow", value="allow"),
                Choice(label="Deny", value="deny"),
            ],
        )
        with create_pipe_input() as pipe:
            pipe.send_bytes(ENTER)
            chosen = await inline_pick_async(approval, input=pipe, output=output)
        assert chosen == "allow"
        rendered = buf.getvalue()
        assert "Approve bash?" in rendered
        assert "command: pytest -q" in rendered
        assert "cwd: /tmp/repo" in rendered
        assert "risk: medium" in rendered

        ten_lines = "\n".join(f"detail line {i}" for i in range(10))
        app = picker_module._build_app(
            _Picker(question("allow", "deny", prompt=ten_lines)), None, DummyOutput()
        )
        header_window = app.layout.container.get_children()[0]
        assert header_window.preferred_height(60, 24).preferred == 10

    async def test_async_picker_ask_user_and_login_run_on_main_loop_thread(
        self, monkeypatch
    ) -> None:
        main_tid = threading.get_ident()
        seen_tids: list[int] = []

        picked = Question(
            prompt="Allow?",
            options=[
                Choice(label="Allow", value="allow"),
                Choice(label="Deny", value="deny"),
            ],
        )
        with create_pipe_input() as pipe:
            pipe.send_bytes(ESC)
            assert (
                await inline_ask_user_async(picked, input=pipe, output=DummyOutput())
                == "deny"
            )

        async def fake_login(name: str, provider: str, **kwargs: Any) -> list[str]:
            seen_tids.append(threading.get_ident())
            return ["m1", "m2"]

        monkeypatch.setattr(picker_module.auth, "login", fake_login)
        monkeypatch.setattr(picker_module.auth, "select_model", lambda n, m: None)

        async def async_ask(q: Question) -> str:
            seen_tids.append(threading.get_ident())
            return q.options[0].value

        answers = iter(["work", ""])

        async def async_prompt(label: str) -> str:
            seen_tids.append(threading.get_ident())
            return next(answers)

        async def async_secret(label: str) -> str:
            seen_tids.append(threading.get_ident())
            return "sk-secret"

        result = await inline_login_wizard_async(
            ask_fn=async_ask,
            prompt_fn=async_prompt,
            secret_prompt_fn=async_secret,
            print_fn=lambda _msg: None,
        )
        assert result == {"profile": "work", "model": "m1"}
        assert seen_tids and all(tid == main_tid for tid in seen_tids)

    async def test_picker_suspends_and_resumes_watcher_and_live_renderer(self) -> None:
        order: list[str] = []

        class SpyWatcher:
            def suspend(self) -> None:
                order.append("watcher.suspend")

            def resume(self) -> None:
                order.append("watcher.resume")

        class SpyRenderer(FakeRenderer):
            def suspend_live(self) -> None:
                order.append("live.suspend")

            def resume_live(self) -> None:
                order.append("live.resume")

        async def ask_fn(q: Question) -> str:
            order.append("ask")
            return q.options[0].value

        fake = make_app(renderer=SpyRenderer(), ask_fn=ask_fn)
        fake._active_watcher = SpyWatcher()
        answer = await fake.ask_user(question("allow", "deny"))
        assert answer == "allow"
        assert order == [
            "watcher.suspend",
            "live.suspend",
            "ask",
            "live.resume",
            "watcher.resume",
        ]

    def test_emit_in_prompt_uses_run_in_terminal_for_real_application(
        self, monkeypatch
    ) -> None:
        ran: list[str] = []
        scheduled: list[Any] = []
        monkeypatch.setattr(
            actions_module,
            "run_in_terminal",
            lambda fn: scheduled.append(fn) or fn(),
        )
        real_app: Application[None] = Application(
            layout=Layout(Window()), output=DummyOutput()
        )
        event = SimpleNamespace(app=real_app)
        actions_module.emit_in_prompt(event, lambda: ran.append("real"))
        assert len(scheduled) == 1
        assert ran == ["real"]

    async def test_ctrl_o_and_expand_print_single_notice_with_real_renderer(
        self,
    ) -> None:
        buf = io.StringIO()
        renderer = InlineRenderer(
            Console(
                file=buf, force_terminal=True, width=70, height=24, color_system=None
            )
        )
        fake = make_app(renderer=renderer)
        await fake.start()
        buf.truncate(0)
        buf.seek(0)
        key_handler(fake, (Keys.ControlO,))(FakePromptApp())
        assert buf.getvalue().count("No tool output to expand yet.") == 1

        renderer.on_tool_event(
            ToolEvent(
                phase="finish",
                tool_call_id="t1",
                tool_name="read",
                result=ToolResult(
                    tool_call_id="t1", tool_name="read", status="ok", content="line1"
                ),
            )
        )
        buf.truncate(0)
        buf.seek(0)
        await fake.handle_submission("/expand 99")
        out = buf.getvalue()
        assert "tool #99 unavailable (1-1)" in out
        assert "No tool output to expand yet." not in out

    async def test_turn_result_surfaces_errors_plain_text_and_max_steps(self) -> None:
        buf = io.StringIO()
        renderer = InlineRenderer(
            Console(
                file=buf, force_terminal=True, width=70, height=24, color_system=None
            )
        )
        results = [
            LoopResult(
                status=LoopStatus.PROVIDER_ERROR,
                steps=[],
                assistant_text="",
                error="No model selected; run /login or /switch first.",
            ),
            LoopResult(
                status=LoopStatus.COMPLETED,
                steps=[],
                assistant_text="Non-streamed answer",
            ),
            LoopResult(
                status=LoopStatus.MAX_STEPS,
                steps=[],
                assistant_text="",
                stop_reason="step budget reached",
            ),
        ]

        class ScriptedRuntime(FakeRuntime):
            async def submit_user(self, text: str) -> Any:
                return results.pop(0)

        fake = make_app(runtime=ScriptedRuntime(), renderer=renderer)
        await fake.start()
        await fake.handle_submission("first")
        await fake.handle_submission("second")
        await fake.handle_submission("third")
        text = buf.getvalue()
        assert "No model selected; run /login or /switch first." in text
        assert "Non-streamed answer" in text
        assert "Stopped: step budget reached." in text

    async def test_turn_result_surfaces_truncated_empty_reply_error(self) -> None:
        buf = io.StringIO()
        renderer = InlineRenderer(
            Console(
                file=buf, force_terminal=True, width=70, height=24, color_system=None
            )
        )
        error = (
            "Response truncated at max_tokens (finish_reason=length) with empty "
            "output; increase max_tokens or reduce reasoning effort."
        )

        class ScriptedRuntime(FakeRuntime):
            async def submit_user(self, text: str) -> Any:
                return LoopResult(
                    status=LoopStatus.PROVIDER_ERROR,
                    steps=[],
                    assistant_text="",
                    stop_reason="output_truncated_empty",
                    error=error,
                    error_type="OutputTruncatedEmpty",
                )

        fake = make_app(runtime=ScriptedRuntime(), renderer=renderer)
        await fake.start()
        await fake.handle_submission("hello")

        text = buf.getvalue()
        assert error in " ".join(text.split())
        assert "> you · auto" not in text

    async def test_multistep_stream_with_tool_call_never_duplicates_turn_text(
        self,
    ) -> None:
        buf = io.StringIO()
        renderer = InlineRenderer(
            Console(
                file=buf, force_terminal=True, width=70, height=24, color_system=None
            )
        )

        class MultiStepRuntime(FakeRuntime):
            async def submit_user(self, text: str) -> Any:
                renderer.on_stream_event(StreamEvent(type="stream_start"))
                renderer.on_stream_event(
                    StreamEvent(type="text", delta="I'll read the file.")
                )
                renderer.on_stream_event(StreamEvent(type="tool_call_start"))
                renderer.on_stream_event(StreamEvent(type="done"))
                renderer.on_tool_event(
                    ToolEvent(
                        phase="finish",
                        tool_call_id="c1",
                        tool_name="read",
                        result=ToolResult(
                            tool_call_id="c1",
                            tool_name="read",
                            status="ok",
                            content="contents",
                        ),
                    )
                )
                renderer.on_stream_event(StreamEvent(type="stream_start"))
                renderer.on_stream_event(
                    StreamEvent(type="text", delta="Here is the summary.")
                )
                renderer.on_stream_event(StreamEvent(type="text_end"))
                renderer.on_stream_event(StreamEvent(type="done"))
                return LoopResult(
                    status=LoopStatus.COMPLETED,
                    steps=[],
                    assistant_text="I'll read the file.Here is the summary.",
                )

        fake = make_app(runtime=MultiStepRuntime(), renderer=renderer)
        await fake.start()
        await fake.handle_submission("summarize")
        text = _replay_terminal(buf.getvalue())
        assert text.count("I'll read the file.") == 1
        assert text.count("Here is the summary.") == 1
        assert "I'll read the file.Here is the summary." not in text

    async def test_interrupting_turn_catches_cancelled_error_and_awaits_cancel(
        self,
    ) -> None:
        cancel_finished = False
        captured: dict[str, Any] = {}

        class CancelWatcher:
            def __init__(self, cancel: Any, arm: Any) -> None:
                captured.update(cancel=cancel, arm=arm)

            async def __aenter__(self) -> CancelWatcher:
                return self

            async def __aexit__(self, *exc: Any) -> None:
                return None

        class CancellingHost(FakeHost):
            async def submit(
                self, session_id: str, text: str, *, on_turn: Any = None
            ) -> Any:
                captured["cancel"]()

                class CancelledSub:
                    async def wait(self) -> Any:
                        raise asyncio.CancelledError

                return CancelledSub()

            async def cancel(self, session_id: str) -> None:
                nonlocal cancel_finished
                await asyncio.sleep(0)
                self.cancelled.append(session_id)
                cancel_finished = True

        renderer = FakeRenderer()
        fake = make_app(
            host=CancellingHost(),
            renderer=renderer,
            interrupt_factory=lambda c, a: CancelWatcher(c, a),
        )
        await fake.start()
        assert await fake.handle_submission("queued work") is False
        assert cancel_finished is True
        assert renderer.messages("finish_turn")[0].kwargs == {"interrupted": True}

    async def test_external_cancellation_propagates_out_of_turn(self) -> None:
        entered = asyncio.Event()
        release = asyncio.Event()

        class BlockingHost(FakeHost):
            async def submit(
                self, session_id: str, text: str, *, on_turn: Any = None
            ) -> Any:
                class BlockingSub:
                    async def wait(self) -> Any:
                        entered.set()
                        await release.wait()
                        return None

                return BlockingSub()

        fake = make_app(host=BlockingHost())
        await fake.start()
        turn_task = asyncio.create_task(fake.handle_submission("work"))
        await entered.wait()
        turn_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await turn_task

    async def test_session_commands_keep_host_mapping_and_clear_tool_records(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
        store = FileTapeStore(tmp_path / "sessions")

        def make_session(workspace: Path, **kwargs: Any) -> Any:
            sid = kwargs.get("session_id")
            record = (
                store.load(sid)
                if sid is not None
                else store.create(cwd=workspace, model="test-model")
            )
            rt = FakeRuntime(entries=record.tape.entries, sid=record.meta.id)
            rt.record = record
            rt.store = store
            rt.workspace = workspace
            rt.session = SimpleNamespace(
                stream_sinks=[], tool_event_sinks=[], tape=record.tape
            )
            return rt

        host = AgentHost(
            workspace=tmp_path,
            store=store,
            provider=None,
            session_factory=make_session,
            config=HostConfig(),
        )
        first = make_session(tmp_path)
        first.record.tape.append_event("user", {"content": "orig prompt"})
        renderer = InlineRenderer(
            Console(
                file=io.StringIO(), force_terminal=True, width=70, color_system=None
            )
        )
        fake = InlineApp(
            workspace=tmp_path,
            runtime=first,
            store=store,
            host=host,
            renderer=renderer,
        )
        await fake.start()
        orig_id = fake.session_id
        assert orig_id == first.record.meta.id

        renderer.on_tool_event(
            ToolEvent(
                phase="finish",
                tool_call_id="c1",
                tool_name="read",
                result=ToolResult(
                    tool_call_id="c1", tool_name="read", status="ok", content="x"
                ),
            )
        )
        assert len(renderer.tool_records) == 1

        await fake.handle_submission("/fork")
        fork_id = fake.session_id
        assert fork_id != orig_id
        assert renderer.tool_records == []
        assert host.open_session(orig_id).record.meta.id == orig_id
        assert host.open_session(fork_id).record.meta.id == fork_id

        await fake.handle_submission("/clear")
        cleared_id = fake.session_id
        assert cleared_id not in (orig_id, fork_id)
        assert host.open_session(orig_id).record.meta.id == orig_id

        await fake.handle_submission(f"/resume {orig_id}")
        assert fake.session_id == orig_id

        await fake.handle_submission("/new")
        assert fake.session_id not in (orig_id, fork_id, cleared_id)

    async def test_editor_draft_seeds_next_prompt_once(
        self, monkeypatch, tmp_path: Path
    ) -> None:
        script = tmp_path / "editor.sh"
        script.write_text(
            '#!/bin/sh\nprintf "line 1\\nline 2\\n" > "$1"\n', encoding="utf-8"
        )
        script.chmod(0o755)
        monkeypatch.setenv("EDITOR", str(script))
        session = FakePromptSession(["/editor", "submitted", EOFError()])
        fake = make_app(prompt_session=session)
        await fake.run_async()
        assert session.defaults == ["", "line 1\nline 2", ""]

    async def test_slash_completer_enter_applies_completion_without_submitting_prefix(
        self,
    ) -> None:
        fake = make_app()
        with create_pipe_input() as pipe:
            session: PromptSession[str] = PromptSession(
                completer=SlashCompleter(dict),
                complete_while_typing=True,
                key_bindings=fake._key_bindings(),
                input=pipe,
                output=DummyOutput(),
            )
            task = asyncio.create_task(session.prompt_async())
            await asyncio.sleep(0.02)
            pipe.send_bytes(b"/mo")
            await asyncio.sleep(0.03)
            pipe.send_bytes(DOWN)
            await asyncio.sleep(0.02)
            pipe.send_bytes(ENTER)
            await asyncio.sleep(0.02)
            assert not task.done()
            assert session.default_buffer.text == "/model"
            pipe.send_bytes(ENTER)
            result = await task
        assert result == "/model"

        with create_pipe_input() as pipe:
            session2: PromptSession[str] = PromptSession(
                completer=SlashCompleter(dict),
                complete_while_typing=True,
                key_bindings=fake._key_bindings(),
                input=pipe,
                output=DummyOutput(),
            )
            pipe.send_bytes(b"/help\r")
            direct = await session2.prompt_async()
        assert direct == "/help"

    async def test_start_passes_git_branch_to_welcome_and_ctrl_l_keeps_scrollback(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        monkeypatch.setattr(
            "sake.app.inline.status.current_git_branch", lambda _cwd: "feat/inline"
        )
        renderer = FakeRenderer()
        fake = make_app(renderer=renderer, workspace=tmp_path)
        await fake.start()
        assert renderer.messages("print_welcome")[0].kwargs["branch"] == "feat/inline"

        written: list[str] = []
        monkeypatch.setattr(
            app_module.sys,
            "stdout",
            SimpleNamespace(write=written.append, flush=lambda: None),
        )
        fake._clear_screen(scrollback=False)
        assert written == ["\x1b[2J\x1b[H"]

    async def test_real_end_to_end_inline_composition_on_main_loop(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
        monkeypatch.setattr(
            "sake.app.inline.status._git_info", lambda _cwd, _tick: ("main", False)
        )
        console_buf = io.StringIO()
        renderer = InlineRenderer(
            Console(
                file=console_buf,
                force_terminal=True,
                width=60,
                height=24,
                color_system=None,
            )
        )
        vt_buf = io.StringIO()
        vt_out = actions_module.PrimaryBufferVt100Output(
            vt_buf, lambda: Size(rows=24, columns=60)
        )

        async def real_picker_ask(q: Question) -> str | None:
            with create_pipe_input() as pipe:
                pipe.send_bytes(DOWN + ENTER)
                return await inline_pick_async(q, input=pipe, output=vt_out)

        runtime = FakeRuntime()
        runtime.record.meta.cwd = str(tmp_path)
        runtime.estimate_context_tokens = lambda: 0  # type: ignore[attr-defined]
        runtime.effective_reasoning = lambda: "high"  # type: ignore[attr-defined]

        fake = InlineApp(
            workspace=tmp_path,
            runtime=runtime,
            host=FakeHost(),
            renderer=renderer,
            ask_fn=real_picker_ask,
            status_builder=build_inline_status,
            toolbar_renderer=render_toolbar_ansi,
        )
        await fake.start()

        toolbar = fake._toolbar()
        assert isinstance(toolbar, ANSI)
        assert "fake-model" in toolbar.value

        chosen = await fake.ask_user(
            Question(
                prompt="Select model",
                options=[
                    Choice(label="gpt-4o", value="gpt-4o"),
                    Choice(label="claude-sonnet", value="claude-sonnet"),
                ],
                searchable=True,
                allow_custom=True,
            )
        )
        assert chosen == "claude-sonnet"
        assert "sake " in console_buf.getvalue()
        assert "(main)" in console_buf.getvalue()
        assert "\x1b[?7l" not in vt_buf.getvalue()
        assert "\x1b[?1049h" not in vt_buf.getvalue()

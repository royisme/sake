"""Contract 1 structural guards and B5 unified live/replay DOM tests."""

from __future__ import annotations

import ast
import asyncio
import json
from collections.abc import AsyncIterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from textual.containers import VerticalScroll
from textual.widgets import Static

from sake import config
from sake.agent.tools import ToolResult
from sake.app.build import build_app_runtime
from sake.app.tui import SakeApp
from sake.app.tui.live_sessions import replay_session, switch_session
from sake.app.tui.tape_replay import replay_tape
from sake.app.tui.turn_state import TurnState
from sake.app.tui.turn_view import (
    ActivityGroupView,
    ThinkingBlock,
    TurnDivider,
    TurnHeader,
)
from sake.app.tui.widgets import AssistantMessageView, MessageView
from sake.provider.types import (
    ChatCompletionMessageToolCall,
    Choice,
    CompletionResponse,
    FinishReason,
    Function,
    Message,
    MessageInput,
    ReasoningBlock,
    Role,
    StreamEvent,
)
from sake.provider.types.provider_config import ProviderConfig
from sake.session import FileTapeStore

TUI_ROOT = Path(__file__).resolve().parents[1] / "src" / "sake" / "app" / "tui"


def _dom_signature(app: SakeApp) -> list[tuple[str, Any]]:
    transcript = app.query_one("#transcript", VerticalScroll)
    sig: list[tuple[str, Any]] = []
    for child in transcript.children:
        if isinstance(child, TurnDivider):
            sig.append(("TurnDivider", "Turn" not in str(child.render())))
        elif isinstance(child, TurnHeader):
            sig.append(("TurnHeader", "✦ sake"))
        elif isinstance(child, ThinkingBlock):
            sig.append(("ThinkingBlock", (child.text, child.finished)))
        elif isinstance(child, ActivityGroupView):
            sig.append(
                (
                    "ActivityGroupView",
                    [
                        (s.call_id, s.tool_name, s.state.value, s.args_summary)
                        for s in child.steps
                    ],
                )
            )
        elif isinstance(child, AssistantMessageView):
            sig.append(("AssistantMessageView", child.source))
        elif isinstance(child, MessageView):
            sig.append(("MessageView", (sorted(child.classes), child.text)))
        elif isinstance(child, Static):
            sig.append(("Static", (sorted(child.classes), str(child._Static__content))))
    return sig


def test_contract1_single_transcript_mount_and_no_partial_widget_remove() -> None:
    """Only TranscriptView.append mounts to #transcript; no partial .remove() exists."""
    mount_offenders: list[str] = []
    remove_offenders: list[str] = []
    allowed_remove_files = {"chrome.py", "transcript_widgets.py"}

    for py in sorted(TUI_ROOT.rglob("*.py")):
        rel = str(py.relative_to(TUI_ROOT))
        source = py.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=rel)
        lines = source.splitlines()

        if rel != "views/transcript.py":
            for idx, line in enumerate(lines, start=1):
                if "#transcript" in line and ".mount(" in line:
                    mount_offenders.append(f"{rel}:{idx}")
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "mount"
                ):
                    src_seg = ast.get_source_segment(source, node.func.value) or ""
                    if "#transcript" in src_seg:
                        mount_offenders.append(f"{rel}:{node.lineno}")

        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "remove"
            ):
                target_src = ast.get_source_segment(source, node.func.value) or ""
                if (
                    "sinks" in target_src
                    or "queue" in target_src
                    or rel in allowed_remove_files
                ):
                    continue
                remove_offenders.append(f"{rel}:{node.lineno}: {target_src}")

    assert not mount_offenders, f"Unexpected #transcript mount(s): {mount_offenders}"
    assert not remove_offenders, f"Unexpected .remove() call(s): {remove_offenders}"


def _make_response(
    content: str | None = None,
    *,
    thinking: str | None = None,
    reasoning_blocks: list[ReasoningBlock] | None = None,
    tool_calls: list[ChatCompletionMessageToolCall] | None = None,
) -> CompletionResponse:
    return CompletionResponse(
        choices=[
            Choice(
                finish_reason=FinishReason.TOOL_CALLS
                if tool_calls
                else FinishReason.STOP,
                message=Message(
                    role=Role.ASSISTANT,
                    content=content,
                    reasoning_content=thinking,
                    reasoning_blocks=reasoning_blocks,
                    tool_calls=tool_calls,
                ),
            )
        ]
    )


def _tc(call_id: str, name: str, args: dict[str, Any]) -> ChatCompletionMessageToolCall:
    return ChatCompletionMessageToolCall(
        id=call_id,
        type="function",
        function=Function(name=name, arguments=json.dumps(args)),
    )


class _ScriptedStreamProvider:
    def __init__(
        self, scripts: list[tuple[list[StreamEvent], CompletionResponse]]
    ) -> None:
        self.scripts = list(scripts)
        self.config = ProviderConfig()
        self.step_gate: asyncio.Event | None = None
        self.first_started = asyncio.Event()

    async def create_chat_completion(
        self,
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> CompletionResponse:
        _, resp = self.scripts.pop(0)
        return resp

    async def stream_chat_completion(
        self,
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamEvent]:
        if self.step_gate is not None:
            self.first_started.set()
            await self.step_gate.wait()
            self.step_gate = None
        events, resp = self.scripts.pop(0)
        for ev in events:
            yield ev
        yield StreamEvent(type="done", response=resp)

    def request_options(self, **_kwargs: Any) -> dict[str, Any]:
        return {}


@pytest.mark.asyncio
async def test_live_and_replay_produce_identical_dom_across_complex_flow(
    tmp_path: Path,
) -> None:
    target = tmp_path / "note.txt"
    target.write_text("hello\n", encoding="utf-8")

    tc1 = _tc("c1", "read", {"path": str(target)})
    tc2 = _tc("c2", "read", {"path": str(target)})
    tc3 = _tc("c3", "read", {"path": str(target)})
    tc4 = _tc("c4", "read", {"path": str(target)})

    scripts: list[tuple[list[StreamEvent], CompletionResponse]] = [
        # Step 1: thinking + preface text + 2 parallel tools
        (
            [
                StreamEvent(type="thinking_start"),
                StreamEvent(type="thinking_delta", delta="plan read"),
                StreamEvent(type="text_start"),
                StreamEvent(type="text", delta="Let me inspect"),
                StreamEvent(type="tool_call_start"),
            ],
            _make_response(
                "Let me inspect",
                reasoning_blocks=[ReasoningBlock(thinking="plan read", signature="s1")],
                tool_calls=[tc1, tc2],
            ),
        ),
        # Step 2: tool-only batch (empty text, merges into existing ActivityGroupView)
        (
            [StreamEvent(type="tool_call_start")],
            _make_response(None, tool_calls=[tc3]),
        ),
        # Step 3: short inter-tool text (stays visible!) + new tool batch
        (
            [
                StreamEvent(type="thinking_start"),
                StreamEvent(type="thinking_delta", delta="check again"),
                StreamEvent(type="text_start"),
                StreamEvent(type="text", delta="short note"),
                StreamEvent(type="tool_call_start"),
            ],
            _make_response(
                "short note",
                reasoning_blocks=[
                    ReasoningBlock(thinking="check again", signature="s2")
                ],
                tool_calls=[tc4],
            ),
        ),
        # Step 4: final answer after tools
        (
            [
                StreamEvent(type="text_start"),
                StreamEvent(type="text", delta="all done"),
            ],
            _make_response("all done"),
        ),
        # Step 5: reply after mid-run follow-up injection
        (
            [
                StreamEvent(type="text_start"),
                StreamEvent(type="text", delta="follow-up handled"),
            ],
            _make_response("follow-up handled"),
        ),
    ]
    gate = asyncio.Event()
    provider = _ScriptedStreamProvider(scripts)
    provider.step_gate = gate
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=provider,
        trusted=True,
    )
    app = SakeApp(runtime=runtime)

    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause()
        run_task = asyncio.create_task(app.submit_text("inspect file"))
        await provider.first_started.wait()
        await app.submit_text("also check tail")
        gate.set()
        await asyncio.wait_for(run_task, timeout=10.0)
        await pilot.pause()

        live_sig = _dom_signature(app)

        # Verify expected live invariants first
        assert [b.text for b in app.query(ThinkingBlock)] == [
            "plan read",
            "check again",
        ]
        groups = list(app.query(ActivityGroupView))
        assert len(groups) == 2
        assert [s.call_id for s in groups[0].steps] == ["c1", "c2", "c3"]
        assert [s.call_id for s in groups[1].steps] == ["c4"]
        assert [a.source for a in app.query(AssistantMessageView)] == [
            "Let me inspect",
            "short note",
            "all done",
            "follow-up handled",
        ]
        assert [
            v.text for v in app.query("MessageView.user") if isinstance(v, MessageView)
        ] == ["inspect file", "also check tail"]

        # Replay from tape and verify DOM matches live 1:1
        await replay_session(app.controller)
        await pilot.pause()
        replay_sig = _dom_signature(app)

        assert replay_sig == live_sig


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("content", "reasoning"),
    [("", None), (None, "Considering options"), ("  \n", None)],
    ids=["empty", "reasoning-only", "whitespace"],
)
async def test_replay_truncated_empty_turn_stays_failed_until_next_turn(
    tmp_path: Path, content: str | None, reasoning: str | None
) -> None:
    truncated = _make_response(content, thinking=reasoning)
    truncated.choices[0].finish_reason = FinishReason.LENGTH
    provider = _ScriptedStreamProvider(
        [
            (
                [
                    StreamEvent(type="thinking_start"),
                    StreamEvent(type="thinking_delta", delta="Considering options"),
                ],
                truncated,
            ),
            ([], _make_response("Recovered")),
        ]
    )
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=provider,
        trusted=True,
    )
    app = SakeApp(runtime=runtime)

    async with app.run_test() as pilot:
        await app.submit_text("first prompt")
        await pilot.pause()
        await replay_session(app.controller)
        sm = app._transcript.state_machine
        assert sm.current_turn is not None
        assert sm.state is sm.current_turn.state is TurnState.FAILED
        error = sm.current_turn.failed_error
        assert error is not None and "increase max_tokens" in error
        assert app._transcript.last_user_prompt == "first prompt"
        assert app._transcript.active_thinking is None
        assert [b.text for b in app.query(ThinkingBlock)] == (
            [reasoning] if reasoning else []
        )
        assert [a.source for a in app.query(AssistantMessageView)] == [
            f"**error:** {error}"
        ]

        await app.submit_text("second prompt")
        await pilot.pause()
        await replay_session(app.controller)
        sm = app._transcript.state_machine
        assert [turn.state for turn in sm.history] == [TurnState.FAILED]
        assert sm.state is TurnState.DONE
        assert [a.source for a in app.query(AssistantMessageView)] == [
            f"**error:** {error}",
            "Recovered",
        ]


@pytest.mark.asyncio
async def test_replay_session_handles_nudges_compaction_and_unfinished_tools(
    tmp_path: Path,
) -> None:
    store = FileTapeStore(tmp_path / "sessions")
    record = store.create(cwd=tmp_path, title="replay-edge")
    tape = record.tape
    tape.append_compaction(keep_from_id=1, summary="prior summary", source_entry_ids=[])
    tape.append_user("first task")
    tape.append_assistant_response(
        _make_response(
            "working", thinking="hmm", tool_calls=[_tc("t1", "bash", {"cmd": "ls"})]
        )
    )
    tape.append_user(
        "You have 1 incomplete task(s) — finish or update them:\n"
        "  - T1 [in_progress] finish\n"
        "Use the `task` tool to mark them done/abandoned when finished."
    )
    tape.append_event(
        "steering.injected", {"turn": 2, "count": 1, "source": "pre_stop"}
    )
    tape.append_assistant_response(_make_response("finished after nudge"))

    runtime = build_app_runtime(tmp_path, store=store, session_id=record.meta.id)
    app = SakeApp(runtime=runtime)

    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause()
        tags = [str(w._Static__content) for w in app.query(".role-tag")]
        assert "› you" in tags  # noqa: RUF001
        assert "› you · auto" in tags  # noqa: RUF001
        sys_msgs = [
            v.text
            for v in app.query("MessageView.system")
            if isinstance(v, MessageView)
        ]
        assert any("prior summary" in m for m in sys_msgs)
        thinking = list(app.query(ThinkingBlock))
        assert len(thinking) == 1
        assert thinking[0].text == "hmm"
        assert thinking[0].finished
        groups = list(app.query(ActivityGroupView))
        assert len(groups) == 1
        assert groups[0].steps[0].state.value == "interrupted"
        assert [a.source for a in app.query(AssistantMessageView)] == [
            "working",
            "finished after nudge",
        ]


@pytest.mark.asyncio
async def test_live_and_replay_injected_followup_tool_only_mounts_assistant_tag(
    tmp_path: Path,
) -> None:
    target = tmp_path / "note.txt"
    target.write_text("hello\n", encoding="utf-8")
    tc = _tc("c1", "read", {"path": str(target)})

    scripts: list[tuple[list[StreamEvent], CompletionResponse]] = [
        (
            [
                StreamEvent(type="text_start"),
                StreamEvent(type="text", delta="first answer"),
            ],
            _make_response("first answer"),
        ),
        (
            [StreamEvent(type="tool_call_start")],
            _make_response(None, tool_calls=[tc]),
        ),
        (
            [
                StreamEvent(type="text_start"),
                StreamEvent(type="text", delta="done"),
            ],
            _make_response("done"),
        ),
    ]
    gate = asyncio.Event()
    provider = _ScriptedStreamProvider(scripts)
    provider.step_gate = gate
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=provider,
        trusted=True,
    )
    app = SakeApp(runtime=runtime)

    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause()
        run_task = asyncio.create_task(app.submit_text("go"))
        await provider.first_started.wait()
        await app.submit_text("also read file")
        gate.set()
        await asyncio.wait_for(run_task, timeout=10.0)
        await pilot.pause()

        live_sig = _dom_signature(app)
        injected_user_idx = live_sig.index(
            ("MessageView", (["user"], "also read file"))
        )
        assistant_tag_idx = live_sig.index(
            ("Static", (["role-assistant", "role-tag"], "✦ sake")),
            injected_user_idx,
        )
        group_idx = next(
            i
            for i, item in enumerate(live_sig)
            if i > injected_user_idx and item[0] == "ActivityGroupView"
        )
        done_idx = live_sig.index(("AssistantMessageView", "done"))
        assert injected_user_idx < assistant_tag_idx < group_idx < done_idx
        assert (
            sum(
                1
                for i, item in enumerate(live_sig)
                if i > injected_user_idx
                and item == ("Static", (["role-assistant", "role-tag"], "✦ sake"))
            )
            == 1
        )

        await replay_session(app.controller)
        await pilot.pause()
        assert _dom_signature(app) == live_sig


@pytest.mark.asyncio
async def test_replay_legacy_steering_injected_without_source_defaults_non_auto(
    tmp_path: Path,
) -> None:
    store = FileTapeStore(tmp_path / "sessions")
    record = store.create(cwd=tmp_path, title="legacy-steer")
    tape = record.tape
    tape.append_user("initial")
    tape.append_assistant_response(_make_response("working"))
    tape.append_user("<system-reminder>\nYour goal is not yet satisfied: legacy text")
    tape.append_event("steering.injected", {"turn": 2, "count": 1})
    tape.append_assistant_response(_make_response("resumed"))

    runtime = build_app_runtime(tmp_path, store=store, session_id=record.meta.id)
    app = SakeApp(runtime=runtime)

    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause()
        tags = [str(w._Static__content) for w in app.query(".role-tag")]
        assert "› you" in tags  # noqa: RUF001
        assert "› you · auto" not in tags  # noqa: RUF001


@pytest.mark.asyncio
async def test_replay_multi_turn_mounts_every_assistant_markdown(
    tmp_path: Path,
) -> None:
    store = FileTapeStore(tmp_path / "sessions")
    record = store.create(cwd=tmp_path, title="multi-turn-md")
    tape = record.tape
    tape.append_user("first")
    tape.append_assistant_response(_make_response("# One\n\nfirst **answer**"))
    tape.append_user("second")
    tape.append_assistant_response(
        _make_response(
            "Let me look",
            tool_calls=[_tc("t1", "read", {"path": "x"})],
        )
    )
    tape.append_tool_result(
        ToolResult(tool_call_id="t1", tool_name="read", content="data", status="ok")
    )
    tape.append_assistant_response(_make_response("## Summary\n\n- a\n- b"))

    runtime = build_app_runtime(tmp_path, store=store, session_id=record.meta.id)
    app = SakeApp(runtime=runtime)

    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause()
        views = list(app.query(AssistantMessageView))
        assert [v.source for v in views] == [
            "# One\n\nfirst **answer**",
            "Let me look",
            "## Summary\n\n- a\n- b",
        ]
        assert all(len(v.children) > 0 for v in views)
        assert app._active_stream is None
        assert app._active_assistant is None


@pytest.mark.asyncio
async def test_switch_session_replays_multi_turn_assistant_markdown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    store = FileTapeStore(tmp_path / "sessions")
    empty = store.create(cwd=tmp_path, title="empty")
    record = store.create(cwd=tmp_path, title="multi-turn-md")
    tape = record.tape
    tape.append_user("first")
    tape.append_assistant_response(_make_response("# One\n\nfirst **answer**"))
    tape.append_user("second")
    tape.append_assistant_response(
        _make_response("Let me look", tool_calls=[_tc("t1", "read", {"path": "x"})])
    )
    tape.append_tool_result(
        ToolResult(tool_call_id="t1", tool_name="read", content="data", status="ok")
    )
    tape.append_assistant_response(_make_response("## Summary\n\n- a\n- b"))

    runtime = build_app_runtime(tmp_path, store=store, session_id=empty.meta.id)
    app = SakeApp(runtime=runtime)

    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause(0.1)
        await switch_session(app.controller, record.meta.id)
        await pilot.pause(0.2)
        views = list(app.query(AssistantMessageView))
        assert [v.source for v in views] == [
            "# One\n\nfirst **answer**",
            "Let me look",
            "## Summary\n\n- a\n- b",
        ]
        assert all(len(v.children) > 0 for v in views)


@pytest.mark.asyncio
async def test_workspace_boot_replay_multi_turn_mounts_every_assistant_markdown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    ws = tmp_path / "workspace"
    ws.mkdir()
    config.record_trust(ws, trusted=True)
    tape = FileTapeStore(tmp_path / "tapes").create(cwd=ws, title="multi").tape
    tape.append_user("first")
    tape.append_assistant_response(_make_response("# One\n\nfirst **answer**"))
    tape.append_user("second")
    tape.append_assistant_response(
        _make_response("Let me look", tool_calls=[_tc("t1", "read", {"path": "x"})])
    )
    tape.append_tool_result(
        ToolResult(tool_call_id="t1", tool_name="read", content="data", status="ok")
    )
    tape.append_assistant_response(_make_response("## Summary\n\n- a\n- b"))

    app = SakeApp(workspace=ws)
    async with app.run_test(size=(110, 32)) as pilot:
        await pilot.pause(0.1)
        await app._clear_transcript()
        assert app.runtime is not None
        app.runtime.replace_record(replace(app.runtime.record, tape=tape))
        await replay_tape(app)
        await pilot.pause(0.2)
        views = list(app.query(AssistantMessageView))
        assert [v.source for v in views] == [
            "# One\n\nfirst **answer**",
            "Let me look",
            "## Summary\n\n- a\n- b",
        ]
        assert all(len(v.children) > 0 for v in views)


@pytest.mark.asyncio
@pytest.mark.parametrize("receipt_in_result", [True, False])
async def test_replay_restores_files_written_inside_run_code(
    tmp_path: Path, receipt_in_result: bool
) -> None:
    effect = {
        "seq": 0,
        "tool": "write",
        "side_effect": "write",
        "target": "nested.py",
        "state": "completed",
    }
    store = FileTapeStore(tmp_path / "sessions")
    record = store.create(cwd=tmp_path, title="replay-effects")
    tape = record.tape
    tape.append_user("go")
    tape.append_assistant_response(
        _make_response("", tool_calls=[_tc("t1", "run_code", {"code": "pass"})])
    )
    tape.append_event("trace.ptc_dispatch", {"parent_call_id": "t1", **effect})
    tape.append_tool_result(
        ToolResult(
            tool_call_id="t1",
            tool_name="run_code",
            status="error",
            content="failed",
            metadata={"codemode_effects": [effect]} if receipt_in_result else {},
        )
    )
    runtime = build_app_runtime(tmp_path, store=store, session_id=record.meta.id)
    app = SakeApp(runtime=runtime)
    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause()
        turn = app._transcript.state_machine.current_turn
        assert turn is not None
        assert turn.files_written == ["nested.py"]

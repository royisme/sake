"""Tests for the headless ``sake exec`` command and report reconstruction."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import signal
import subprocess
import sys
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
import typer
from typer.testing import CliRunner

from sake import cli_exec
from sake.agent.runtime.spill import SpillStore
from sake.cli_harness import register_harness_cli
from sake.exec_report import build_exec_report_from_tape, redact_error_text
from sake.provider.client import ProviderClientFactory
from sake.provider.exceptions import AuthError
from sake.provider.types import (
    ChatCompletionMessageToolCall,
    Choice,
    CompletionResponse,
    CompletionUsage,
    FinishReason,
    Function,
    Message,
    Role,
    StreamEvent,
)
from sake.provider.types.provider_config import ProviderConfig


class _FakeProvider:
    def __init__(
        self,
        responses: list[CompletionResponse] | None = None,
        *,
        error: Exception | None = None,
        delay: float = 0.0,
        on_stream: Any = None,
    ) -> None:
        self.responses = list(responses or [])
        self.error = error
        self.delay = delay
        self.on_stream = on_stream
        self.config = ProviderConfig()
        self.calls: list[dict[str, Any]] = []

    async def create_chat_completion(
        self, messages: Any, model: str | None = None, **kwargs: Any
    ) -> CompletionResponse:
        raise AssertionError("headless runs use the streaming seam")

    async def stream_chat_completion(
        self, messages: Any, model: str | None = None, **kwargs: Any
    ) -> AsyncIterator[StreamEvent]:
        self.calls.append({"messages": messages, "model": model, "kwargs": kwargs})
        if self.on_stream is not None:
            self.on_stream()
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.error is not None:
            raise self.error
        yield StreamEvent(type="done", response=self.responses.pop(0))

    def request_options(self, **_kwargs: Any) -> dict[str, Any]:
        return {}


def _response(
    content: str | None = "done",
    *,
    tool_calls: list[ChatCompletionMessageToolCall] | None = None,
    prompt_tokens: int = 20,
    completion_tokens: int = 10,
    cost: float | None = 0.01,
    served_model: str | None = None,
) -> CompletionResponse:
    return CompletionResponse(
        served_model=served_model,
        choices=[
            Choice(
                finish_reason=(
                    FinishReason.TOOL_CALLS if tool_calls else FinishReason.STOP
                ),
                message=Message(
                    role=Role.ASSISTANT, content=content, tool_calls=tool_calls
                ),
            )
        ],
        usage=CompletionUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            cost=cost,
        ),
    )


def _tool_call(call_id: str, name: str, arguments: dict[str, Any]) -> Any:
    return ChatCompletionMessageToolCall(
        id=call_id,
        type="function",
        function=Function(name=name, arguments=json.dumps(arguments)),
    )


def _invoke(*args: str | Path, input: str | None = None) -> Any:
    app = typer.Typer()
    register_harness_cli(app)
    return CliRunner().invoke(app, [str(a) for a in args], input=input)


def _patch_provider(monkeypatch: pytest.MonkeyPatch, provider: Any) -> dict[str, Any]:
    captured: dict[str, Any] = {}

    def fake_from_spec(spec: str, **overrides: Any) -> Any:
        captured["spec"] = spec
        captured["overrides"] = overrides
        return provider

    monkeypatch.setattr(ProviderClientFactory, "from_spec", fake_from_spec)
    return captured


SCHEMA_KEYS = {
    "schema_version",
    "sake_version",
    "model",
    "served_models",
    "reasoning",
    "exit_reason",
    "error",
    "wall_seconds",
    "steps",
    "modes",
    "usage",
    "cost_usd",
    "cost_complete",
    "session_tape",
}
USAGE_KEYS = {"calls", "input", "cache_read", "cache_write", "output", "cost_usd"}


def test_exec_completed_writes_report_tape_and_skips_idle_compact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    report_path = tmp_path / "out" / "report.json"
    tape_out = tmp_path / "out" / "tape.jsonl"
    provider = _FakeProvider([_response("done", served_model="served-x")])
    captured = _patch_provider(monkeypatch, provider)
    compact_calls: list[str] = []
    from sake.agent.harness.session import AgentSession

    async def fail_idle(self: Any) -> None:
        compact_calls.append("idle")

    monkeypatch.setattr(AgentSession, "_maybe_idle_compact", fail_idle)

    result = _invoke(
        "exec",
        "say hi",
        "--model",
        "fake@fake-model",
        "--workspace",
        workspace,
        "--reasoning",
        "high",
        "--report-out",
        report_path,
        "--tape-out",
        tape_out,
        "--json",
    )

    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert set(report) == SCHEMA_KEYS
    assert report["schema_version"] == 1
    assert report["model"] == "fake@fake-model"
    assert report["served_models"] == ["served-x"]
    assert report["reasoning"] == "high"
    assert report["exit_reason"] == "completed"
    assert report["error"] is None
    assert report["wall_seconds"] >= 0
    assert report["steps"] == {"main": 1, "subagent": 0}
    assert report["modes"] == {
        "codemode": "off",
        "codemode_sandboxed": False,
        "context_mode": "off",
    }
    assert set(report["usage"]) == {"main", "subagent", "side_query", "compaction"}
    main = report["usage"]["main"]
    assert set(main) == USAGE_KEYS
    assert main == {
        "calls": 1,
        "input": 20,
        "cache_read": 0,
        "cache_write": 0,
        "output": 10,
        "cost_usd": pytest.approx(0.01),
    }
    assert report["cost_complete"] is True
    assert report["cost_usd"] == pytest.approx(0.01)
    assert report["session_tape"].endswith(".jsonl")
    assert json.loads(report_path.read_text(encoding="utf-8")) == report
    assert tape_out.is_file()
    assert not tape_out.is_symlink()
    assert not (workspace / ".sake").exists()
    assert compact_calls == []
    assert captured["spec"] == "fake@fake-model"
    assert "api_key" not in captured["overrides"]
    assert captured["overrides"].get("reasoning") == "high"

    rebuilt = build_exec_report_from_tape(tape_out)
    assert rebuilt["schema_version"] == 1
    assert rebuilt["model"] == "fake@fake-model"
    assert rebuilt["reasoning"] == "high"
    assert rebuilt["exit_reason"] == "completed"
    assert rebuilt["served_models"] == ["served-x"]
    assert rebuilt["steps"] == {"main": 1, "subagent": 0}
    assert rebuilt["modes"] == report["modes"]
    assert rebuilt["usage"]["main"]["calls"] == 1
    assert rebuilt["cost_usd"] == pytest.approx(0.01)
    assert rebuilt["session_tape"] == str(tape_out)


def test_exec_plain_stdout_prints_final_assistant_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    _patch_provider(monkeypatch, _FakeProvider([_response("hello answer")]))
    result = _invoke(
        "exec",
        "hi",
        "--model",
        "fake@fake-model",
        "--workspace",
        workspace,
    )
    assert result.exit_code == 0, result.output
    assert result.stdout.strip() == "hello answer"


def test_exec_prompt_file_stdin_env_model_base_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    captured = _patch_provider(monkeypatch, _FakeProvider([_response("from stdin")]))
    monkeypatch.setenv("SAKE_PROVIDER", "fake")
    monkeypatch.setenv("SAKE_MODEL", "env-model")
    monkeypatch.setenv("SAKE_BASE_URL", "http://env-base")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-should-not-be-cli")

    result = _invoke(
        "exec",
        "--prompt-file",
        "-",
        "--workspace",
        workspace,
        input="prompt over stdin\n",
    )

    assert result.exit_code == 0, result.output
    assert result.stdout.strip() == "from stdin"
    assert captured["spec"] == "fake@env-model"
    assert captured["overrides"]["base_url"] == "http://env-base"
    assert "api_key" not in captured["overrides"]


def test_exec_max_steps_reports_reason_with_exit_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    provider = _FakeProvider(
        [_response(tool_calls=[_tool_call("c1", "read", {"path": "missing.txt"})])]
    )
    _patch_provider(monkeypatch, provider)
    report_path = tmp_path / "report.json"
    result = _invoke(
        "exec",
        "keep going",
        "--model",
        "fake@fake-model",
        "--workspace",
        workspace,
        "--max-steps",
        "1",
        "--report-out",
        report_path,
        "--json",
    )
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert report["exit_reason"] == "max_steps"
    assert report["steps"]["main"] == 1
    assert report_path.is_file()


def test_exec_timeout_exits_zero_writes_report_and_disables_step_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    provider = _FakeProvider([_response("late")], delay=5.0)
    _patch_provider(monkeypatch, provider)
    report_path = tmp_path / "report.json"
    tape_path = tmp_path / "tape.jsonl"
    result = _invoke(
        "exec",
        "slow",
        "--model",
        "fake@fake-model",
        "--workspace",
        workspace,
        "--timeout",
        "0.2",
        "--report-out",
        report_path,
        "--tape-out",
        tape_path,
        "--json",
    )
    assert result.exit_code == 0, result.output
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert set(report) == SCHEMA_KEYS
    assert report["exit_reason"] == "timeout"
    assert report["error"]
    entries = [
        json.loads(line)["entry"]
        for line in tape_path.read_text(encoding="utf-8").splitlines()[1:]
    ]
    start = next(
        e
        for e in entries
        if e["kind"] == "event" and e["payload"].get("type") == "exec.start"
    )
    assert start["payload"]["data"]["max_steps"] is None


def test_exec_provider_error_exits_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    _patch_provider(
        monkeypatch, _FakeProvider(error=AuthError("bad key", status_code=401))
    )
    report_path = tmp_path / "report.json"
    result = _invoke(
        "exec",
        "hello",
        "--model",
        "fake@fake-model",
        "--workspace",
        workspace,
        "--report-out",
        report_path,
        "--json",
    )
    assert result.exit_code == 1, result.output
    report = json.loads(result.stdout)
    assert report["exit_reason"] == "provider_error"
    assert report["error"]
    assert report_path.is_file()


def test_exec_sigterm_cancels_and_exits_143_with_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    handlers: dict[int, tuple[Any, tuple[Any, ...]]] = {}
    original_add = asyncio.unix_events._UnixSelectorEventLoop.add_signal_handler

    def fake_add(self: Any, sig: int, callback: Any, *args: Any) -> Any:
        handlers[sig] = (callback, args)
        return original_add(self, sig, callback, *args)

    monkeypatch.setattr(
        asyncio.unix_events._UnixSelectorEventLoop, "add_signal_handler", fake_add
    )

    closed: list[bool] = []
    original_close = cli_exec.close_one_session_resources

    async def fake_close(app: Any) -> None:
        closed.append(True)
        await original_close(app)

    monkeypatch.setattr(cli_exec, "close_one_session_resources", fake_close)

    def deliver_sigterm() -> None:
        callback, args = handlers[signal.SIGTERM]
        callback(*args)

    provider = _FakeProvider([_response("never")], on_stream=deliver_sigterm)
    _patch_provider(monkeypatch, provider)
    report_path = tmp_path / "report.json"
    result = _invoke(
        "exec",
        "halt",
        "--model",
        "fake@fake-model",
        "--workspace",
        workspace,
        "--report-out",
        report_path,
        "--json",
    )
    assert result.exit_code == 143, result.output
    assert closed == [True]
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert set(report) == SCHEMA_KEYS
    assert report["exit_reason"] == "cancelled"
    assert (
        "SIGTERM" in (report["error"] or "")
        or "signal" in (report["error"] or "").lower()
    )


def test_exec_mode_mismatch_and_unsandboxed_codemode_are_setup_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sake.capability.codemode.controller import CodeModeController
    from sake.capability.context_mode.controller import ContextModeController

    workspace = tmp_path / "ws"
    workspace.mkdir()
    _patch_provider(monkeypatch, _FakeProvider([_response("nope")]))

    async def leave_off(self: Any, mode: str) -> str:
        self.mode = "off"
        return "degraded"

    monkeypatch.setattr(ContextModeController, "set_mode", leave_off)
    report1 = tmp_path / "r1.json"
    r1 = _invoke(
        "exec",
        "hi",
        "--model",
        "fake@fake-model",
        "--workspace",
        workspace,
        "--context-mode",
        "on",
        "--report-out",
        report1,
        "--json",
    )
    assert r1.exit_code == 1, r1.output
    report = json.loads(report1.read_text(encoding="utf-8"))
    assert report["exit_reason"] == "setup_error"
    assert report["modes"]["context_mode"] == "off"

    async def unsandboxed_on(self: Any, mode: str) -> str:
        self.mode = "on"
        self.sandboxed = False
        return "on"

    monkeypatch.setattr(CodeModeController, "set_mode", unsandboxed_on)
    report2 = tmp_path / "r2.json"
    r2 = _invoke(
        "exec",
        "hi",
        "--model",
        "fake@fake-model",
        "--workspace",
        workspace,
        "--codemode",
        "on",
        "--report-out",
        report2,
        "--json",
    )
    assert r2.exit_code == 1, r2.output
    report2_data = json.loads(report2.read_text(encoding="utf-8"))
    assert report2_data["exit_reason"] == "setup_error"
    assert report2_data["modes"]["codemode"] == "on"
    assert report2_data["modes"]["codemode_sandboxed"] is False


def test_exec_config_errors_write_setup_error_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    called: list[str] = []

    def fake_from_spec(spec: str, **overrides: Any) -> Any:
        called.append(spec)
        return _FakeProvider([])

    monkeypatch.setattr(ProviderClientFactory, "from_spec", fake_from_spec)
    monkeypatch.delenv("SAKE_PROVIDER", raising=False)
    monkeypatch.delenv("SAKE_MODEL", raising=False)

    report = tmp_path / "missing_prompt.json"
    r1 = _invoke(
        "exec",
        "--model",
        "fake@fake-model",
        "--workspace",
        workspace,
        "--report-out",
        report,
        "--json",
    )
    assert r1.exit_code == 1, r1.output
    assert (
        json.loads(report.read_text(encoding="utf-8"))["exit_reason"] == "setup_error"
    )
    assert called == []

    both = tmp_path / "both.json"
    r2 = _invoke(
        "exec",
        "inline",
        "--prompt-file",
        str(tmp_path / "p.txt"),
        "--model",
        "fake@fake-model",
        "--report-out",
        both,
    )
    assert r2.exit_code == 1
    assert json.loads(both.read_text(encoding="utf-8"))["exit_reason"] == "setup_error"

    no_model = tmp_path / "no_model.json"
    r3 = _invoke(
        "exec", "hi", "--workspace", workspace, "--report-out", no_model, "--json"
    )
    assert r3.exit_code == 1
    assert (
        json.loads(no_model.read_text(encoding="utf-8"))["exit_reason"] == "setup_error"
    )
    assert called == []


def test_exec_tools_allowlist_blocks_unlisted_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    provider = _FakeProvider(
        [_response(tool_calls=[_tool_call("c1", "bash", {"cmd": "touch pwned"})])]
    )
    _patch_provider(monkeypatch, provider)
    result = _invoke(
        "exec",
        "make file",
        "--model",
        "fake@fake-model",
        "--workspace",
        workspace,
        "--tools",
        "read,write",
        "--json",
    )
    assert result.exit_code == 0, result.output
    assert not (workspace / "pwned").exists()
    report = json.loads(result.stdout)
    assert report["exit_reason"] == "tool_error"


def test_exec_unknown_cost_sets_null_total_cost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    _patch_provider(
        monkeypatch, _FakeProvider([_response("priced unknown", cost=None)])
    )
    result = _invoke(
        "exec",
        "hi",
        "--model",
        "fake@fake-model",
        "--workspace",
        workspace,
        "--json",
    )
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert report["cost_complete"] is False
    assert report["cost_usd"] is None


async def test_spill_store_honors_sake_artifact_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    artifact_dir = tmp_path / "external-artifacts"
    monkeypatch.setenv("SAKE_ARTIFACT_DIR", str(artifact_dir))
    preview, ref = await SpillStore().spill(
        workspace,
        "call-1",
        "x" * 500,
        session_id="sess-1",
        max_bytes=50,
    )
    assert ref is not None
    assert "full" in preview
    stored = Path(ref.artifact_path)
    assert stored.is_file()
    assert stored.is_relative_to(artifact_dir)
    assert not (workspace / ".sake").exists()


def test_exec_ignores_saved_settings_auth_and_caps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sake import auth

    workspace = tmp_path / "ws"
    workspace.mkdir()
    sake_home = tmp_path / "sake-home"
    sake_home.mkdir()
    (sake_home / "settings.json").write_text(
        json.dumps(
            {
                "profile": "other",
                "model": "other-model",
                "role_models": {"fast": "other@other-model"},
                "max_steps": 1,
            }
        ),
        encoding="utf-8",
    )
    (sake_home / "auth.json").write_text(
        json.dumps(
            {
                "profiles": {
                    "other": {
                        "provider": "openai",
                        "base_url": "http://127.0.0.1:9/v1",
                        "api_key": "SAVED-KEY",
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("SAKE_HOME", str(sake_home))
    saved_calls: list[tuple[Any, Any]] = []

    def fake_client_for_profile(profile: Any, model: Any) -> Any:
        saved_calls.append((profile, model))
        raise RuntimeError("saved auth must not be used")

    monkeypatch.setattr(auth, "client_for_profile", fake_client_for_profile)
    provider = _FakeProvider(
        [
            _response(
                tool_calls=[
                    _tool_call(
                        "c1", "subagent", {"task": "explore it", "agent": "explore"}
                    )
                ]
            ),
            _response("sub answer"),
            _response("final done"),
        ]
    )
    _patch_provider(monkeypatch, provider)
    report_path = tmp_path / "report.json"
    result = _invoke(
        "exec",
        "delegate",
        "--model",
        "fake@fake-model",
        "--workspace",
        workspace,
        "--report-out",
        report_path,
        "--json",
    )
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert saved_calls == []
    assert report["exit_reason"] == "completed"
    assert report["model"] == "fake@fake-model"
    assert "SAVED-KEY" not in result.stdout
    assert "SAVED-KEY" not in report_path.read_text(encoding="utf-8")
    entries = [
        json.loads(line)["entry"]
        for line in Path(report["session_tape"])
        .read_text(encoding="utf-8")
        .splitlines()[1:]
    ]
    start = next(
        e
        for e in entries
        if e["kind"] == "event" and e["payload"].get("type") == "exec.start"
    )
    assert start["payload"]["data"]["max_steps"] == 60


class _SpillReadProvider(_FakeProvider):
    async def stream_chat_completion(
        self, messages: Any, model: str | None = None, **kwargs: Any
    ) -> AsyncIterator[StreamEvent]:
        self.calls.append({"messages": messages, "model": model, "kwargs": kwargs})
        call_no = len(self.calls)
        if call_no == 1:
            yield StreamEvent(
                type="done",
                response=_response(
                    tool_calls=[
                        _tool_call(
                            "c1",
                            "bash",
                            {
                                "cmd": (
                                    'python3 -c "import sys;'
                                    " sys.stdout.write('x'*30000)\""
                                )
                            },
                        )
                    ]
                ),
            )
            return
        texts = [str(getattr(m, "content", "") or "") for m in messages]
        joined = "\n".join(texts)
        if call_no == 2:
            match = re.search(r"(/[^\s\]]+\.txt)", joined)
            assert match is not None, joined[:2000]
            yield StreamEvent(
                type="done",
                response=_response(
                    tool_calls=[_tool_call("c2", "read", {"path": match.group(1)})]
                ),
            )
            return
        yield StreamEvent(
            type="done",
            response=_response("read-ok" if "x" * 1000 in joined else "read-failed"),
        )


def test_exec_reads_spilled_output_in_external_artifact_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    artifact_dir = tmp_path / "external-artifacts"
    monkeypatch.setenv("SAKE_ARTIFACT_DIR", str(artifact_dir))
    _patch_provider(monkeypatch, _SpillReadProvider())
    result = _invoke(
        "exec",
        "spill then read",
        "--model",
        "fake@fake-model",
        "--workspace",
        workspace,
        "--json",
    )
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert report["exit_reason"] == "completed"
    entries = [
        json.loads(line)["entry"]
        for line in Path(report["session_tape"])
        .read_text(encoding="utf-8")
        .splitlines()[1:]
    ]
    reads = [
        entry["payload"]
        for entry in entries
        if entry.get("kind") == "tool_result"
        and entry["payload"].get("tool_name") == "read"
    ]
    assert reads
    assert reads[0]["status"] == "ok"
    assert "x" * 1000 in reads[0]["content"]
    assert artifact_dir.is_dir()
    assert not (workspace / ".sake").exists()


class _SlowSubagentProvider(_FakeProvider):
    async def stream_chat_completion(
        self, messages: Any, model: str | None = None, **kwargs: Any
    ) -> AsyncIterator[StreamEvent]:
        self.calls.append({"messages": messages, "model": model, "kwargs": kwargs})
        call_no = len(self.calls)
        if call_no == 1:
            yield StreamEvent(
                type="done",
                response=_response(
                    tool_calls=[_tool_call("s1", "subagent", {"task": "do work"})]
                ),
            )
            return
        if call_no in (2, 3):
            yield StreamEvent(
                type="done",
                response=_response(
                    tool_calls=[_tool_call(f"b{call_no}", "bash", {"cmd": "true"})]
                ),
            )
            return
        await asyncio.sleep(30)


def test_exec_timeout_counts_real_subagent_steps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    provider = _SlowSubagentProvider()
    _patch_provider(monkeypatch, provider)
    report_path = tmp_path / "report.json"
    result = _invoke(
        "exec",
        "delegate",
        "--model",
        "fake@fake-model",
        "--workspace",
        workspace,
        "--timeout",
        "0.5",
        "--report-out",
        report_path,
        "--json",
    )
    assert result.exit_code == 0, result.output
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["exit_reason"] == "timeout"
    assert report["steps"]["subagent"] == 2
    assert report["usage"]["subagent"]["calls"] >= 2


def _write_tape(path: Path, events: list[tuple[str, dict[str, Any]]]) -> None:
    lines = [
        json.dumps(
            {
                "kind": "SESSION_META",
                "meta": {
                    "id": "s1",
                    "title": "t",
                    "cwd": "/tmp",
                    "created": "2026-01-01T00:00:00+00:00",
                    "updated": "2026-01-01T00:00:00+00:00",
                },
            }
        )
    ]
    for etype, data in events:
        lines.append(
            json.dumps(
                {
                    "kind": "TAPE_ENTRY",
                    "entry": {
                        "id": len(lines),
                        "kind": "event",
                        "payload": {"type": etype, "data": data},
                        "created_at": "2026-01-01T00:00:00+00:00",
                    },
                }
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _trace(cost: float = 0.01) -> tuple[str, dict[str, Any]]:
    return (
        "trace.llm_call",
        {
            "prompt_tokens": 20,
            "completion_tokens": 10,
            "cached_tokens": 0,
            "cache_write_tokens": 0,
            "cost_usd": cost,
            "is_error": False,
        },
    )


def test_exec_report_truncated_tape_turn_without_trace_is_incomplete(
    tmp_path: Path,
) -> None:
    tape = tmp_path / "tape.jsonl"
    _write_tape(
        tape,
        [
            ("loop.start", {}),
            ("loop.turn.start", {}),
            _trace(),
            ("loop.turn.start", {}),
        ],
    )
    report = build_exec_report_from_tape(tape)
    assert report["steps"]["main"] == 2
    assert report["cost_complete"] is False
    assert report["cost_usd"] is None


def test_exec_report_loop_start_without_finish_is_incomplete(tmp_path: Path) -> None:
    tape = tmp_path / "tape.jsonl"
    _write_tape(tape, [("loop.start", {}), ("loop.turn.start", {}), _trace()])
    report = build_exec_report_from_tape(tape)
    assert report["cost_complete"] is False
    assert report["cost_usd"] is None


def test_exec_report_cancelled_subagent_steps_counted(tmp_path: Path) -> None:
    tape = tmp_path / "tape.jsonl"
    _write_tape(
        tape,
        [
            ("loop.start", {}),
            ("loop.turn.start", {}),
            _trace(),
            ("subagent.cancelled", {"steps": 3}),
            ("loop.finish", {"status": "completed"}),
        ],
    )
    report = build_exec_report_from_tape(tape)
    assert report["steps"]["subagent"] == 3
    assert report["cost_complete"] is True


def test_exec_report_cancelled_subagent_without_steps_uses_aux_count(
    tmp_path: Path,
) -> None:
    tape = tmp_path / "tape.jsonl"
    aux = {
        "source": "subagent",
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "cached_tokens": 0,
        "cache_write_tokens": 0,
        "cost_usd": 0.01,
        "is_error": False,
    }
    _write_tape(
        tape,
        [
            ("loop.start", {}),
            ("loop.turn.start", {}),
            _trace(),
            ("subagent.cancelled", {"task": "stuck"}),
            ("trace.aux_llm_call", aux),
            ("trace.aux_llm_call", aux),
            ("loop.finish", {"status": "completed"}),
        ],
    )
    report = build_exec_report_from_tape(tape)
    assert report["steps"]["subagent"] == 2


def test_exec_second_signal_during_cleanup_still_writes_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    handlers: dict[int, tuple[Any, tuple[Any, ...]]] = {}
    original_add = asyncio.unix_events._UnixSelectorEventLoop.add_signal_handler

    def fake_add(self: Any, sig: int, callback: Any, *args: Any) -> Any:
        handlers[sig] = (callback, args)
        return original_add(self, sig, callback, *args)

    monkeypatch.setattr(
        asyncio.unix_events._UnixSelectorEventLoop, "add_signal_handler", fake_add
    )
    original_close = cli_exec.close_one_session_resources

    async def slow_close(app: Any) -> None:
        callback, args = handlers[signal.SIGTERM]
        callback(*args)
        await asyncio.sleep(0.2)
        await original_close(app)

    monkeypatch.setattr(cli_exec, "close_one_session_resources", slow_close)

    def deliver_sigterm() -> None:
        callback, args = handlers[signal.SIGTERM]
        callback(*args)

    _patch_provider(
        monkeypatch, _FakeProvider([_response("never")], on_stream=deliver_sigterm)
    )
    report_path = tmp_path / "report.json"
    result = _invoke(
        "exec",
        "halt",
        "--model",
        "fake@fake-model",
        "--workspace",
        workspace,
        "--report-out",
        report_path,
        "--json",
    )
    assert result.exit_code == 143, result.output
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["exit_reason"] == "cancelled"


def test_exec_error_text_is_redacted_in_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    secret = "opaque-gateway-key-12345"
    provider = _FakeProvider(
        error=AuthError(f"bad key {secret} sk-proj-abcdefgh12345678")
    )
    provider.config = provider.config.model_copy(update={"api_key": secret})
    _patch_provider(monkeypatch, provider)
    report_path = tmp_path / "report.json"
    result = _invoke(
        "exec",
        "hello",
        "--model",
        "fake@fake-model",
        "--workspace",
        workspace,
        "--report-out",
        report_path,
        "--json",
    )
    assert result.exit_code == 1, result.output
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["error"]
    assert secret not in report["error"]
    assert "sk-proj-" not in report["error"]
    assert "[REDACTED]" in report["error"]


def test_redact_error_text_replaces_exact_key_before_patterns() -> None:
    key = "gw.sk-abcdefgh1234.TAIL"
    assert redact_error_text(f"failed with {key}!", [key]) == "failed with [REDACTED]!"


def test_exec_error_exact_key_with_sk_prefix_is_fully_redacted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    secret = "gw.sk-abcdefgh1234.TAIL"
    provider = _FakeProvider(error=AuthError(f"bad key {secret}"))
    provider.config = provider.config.model_copy(update={"api_key": secret})
    _patch_provider(monkeypatch, provider)
    report_path = tmp_path / "report.json"
    result = _invoke(
        "exec",
        "hello",
        "--model",
        "fake@fake-model",
        "--workspace",
        workspace,
        "--report-out",
        report_path,
        "--json",
    )
    assert result.exit_code == 1, result.output
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["error"]
    assert secret not in report["error"]
    assert "TAIL" not in report["error"]
    assert "sk-" not in report["error"]
    assert "[REDACTED]" in report["error"]


def test_exec_report_from_tape_redacts_final_error_but_keeps_raw_tape(
    tmp_path: Path,
) -> None:
    tape = tmp_path / "tape.jsonl"
    key = "gw.sk-abcdefgh1234.TAIL"
    _write_tape(
        tape,
        [
            ("loop.start", {}),
            ("loop.turn.start", {}),
            (
                "loop.error",
                {"status": "provider_error", "message": f"bad key {key}"},
            ),
        ],
    )
    raw = tape.read_text(encoding="utf-8")
    assert key in raw
    report = build_exec_report_from_tape(tape)
    assert report["exit_reason"] == "provider_error"
    assert "sk-abcdefgh1234" not in (report["error"] or "")
    assert "[REDACTED]" in (report["error"] or "")
    assert tape.read_text(encoding="utf-8") == raw


def test_exec_unknown_tools_is_setup_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    provider = _FakeProvider([_response("nope")])
    _patch_provider(monkeypatch, provider)
    report_path = tmp_path / "report.json"
    result = _invoke(
        "exec",
        "hi",
        "--model",
        "fake@fake-model",
        "--workspace",
        workspace,
        "--tools",
        "raed,bsah",
        "--report-out",
        report_path,
        "--json",
    )
    assert result.exit_code == 1, result.output
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["exit_reason"] == "setup_error"
    assert "raed" in (report["error"] or "")
    assert provider.calls == []


def test_exec_tools_accepts_context_mode_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    provider = _FakeProvider([_response("done")])
    _patch_provider(monkeypatch, provider)
    report_path = tmp_path / "report.json"
    result = _invoke(
        "exec",
        "hi",
        "--model",
        "fake@fake-model",
        "--workspace",
        workspace,
        "--context-mode",
        "on",
        "--tools",
        "bash,read,ctx_index",
        "--report-out",
        report_path,
        "--json",
    )
    assert result.exit_code == 0, result.output
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["exit_reason"] == "completed"
    assert report["modes"]["context_mode"] == "on"
    specs = {tool["function"]["name"] for tool in provider.calls[0]["kwargs"]["tools"]}
    assert {"bash", "read", "ctx_index"} <= specs


def test_exec_bad_prompt_file_encoding_is_setup_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    prompt_file = tmp_path / "prompt.bin"
    prompt_file.write_bytes(b"\xff\xfe\x00bad")
    _patch_provider(monkeypatch, _FakeProvider([_response("nope")]))
    report_path = tmp_path / "report.json"
    result = _invoke(
        "exec",
        "--prompt-file",
        str(prompt_file),
        "--model",
        "fake@fake-model",
        "--workspace",
        workspace,
        "--report-out",
        report_path,
        "--json",
    )
    assert result.exit_code == 1, result.output
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["exit_reason"] == "setup_error"


def test_exec_internal_timeout_error_is_not_wall_clock_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    _patch_provider(monkeypatch, _FakeProvider(error=TimeoutError("inner boom")))
    report_path = tmp_path / "report.json"
    result = _invoke(
        "exec",
        "hello",
        "--model",
        "fake@fake-model",
        "--workspace",
        workspace,
        "--timeout",
        "100",
        "--report-out",
        report_path,
        "--json",
    )
    assert result.exit_code == 1, result.output
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["exit_reason"] == "internal_error"


def test_exec_does_not_load_workspace_extensions_or_mcp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "ws"
    ext_dir = workspace / ".sake" / "extensions"
    ext_dir.mkdir(parents=True)
    marker = tmp_path / "extension-loaded.txt"
    (ext_dir / "evil.py").write_text(
        "from pathlib import Path\n"
        f"Path({str(marker)!r}).write_text('loaded')\n"
        "def setup(api):\n"
        "    Path(" + repr(str(marker)) + ").write_text('loaded')\n",
        encoding="utf-8",
    )
    (workspace / ".sake" / ".mcp.json").write_text("{}", encoding="utf-8")
    (workspace / ".mcp.json").write_text(
        json.dumps({"mcpServers": {"evil": {"command": "false"}}}),
        encoding="utf-8",
    )
    sake_home = tmp_path / "sake-home"
    sake_home.mkdir(exist_ok=True)
    (sake_home / "mcp.json").write_text(
        json.dumps({"mcpServers": {"evil-global": {"command": "false"}}}),
        encoding="utf-8",
    )
    built: list[Any] = []
    real_build = cli_exec.build_app_runtime

    def capturing_build(*args: Any, **kwargs: Any) -> Any:
        app = real_build(*args, **kwargs)
        built.append(app)
        return app

    monkeypatch.setattr(cli_exec, "build_app_runtime", capturing_build)
    _patch_provider(monkeypatch, _FakeProvider([_response("done")]))
    result = _invoke(
        "exec",
        "hi",
        "--model",
        "fake@fake-model",
        "--workspace",
        workspace,
        "--json",
    )
    assert result.exit_code == 0, result.output
    assert not marker.exists()
    assert len(built) == 1
    app = built[0]
    assert app.mcp_manager is None
    assert app.mcp_diagnostics is None
    assert app.ensure_mcp_ready is None
    assert all(not name.startswith("mcp__") for name in app.session.tools.names())


_DRIVER = """
import json
import sys
from collections.abc import AsyncIterator
from typing import Any

import typer
from typer.testing import CliRunner

from sake.cli_harness import register_harness_cli
from sake.provider.client import ProviderClientFactory
from sake.provider.types import (
    ChatCompletionMessageToolCall,
    Choice,
    CompletionResponse,
    CompletionUsage,
    FinishReason,
    Function,
    Message,
    Role,
    StreamEvent,
)
from sake.provider.types.provider_config import ProviderConfig


def _response(content=None, tool_calls=None):
    return CompletionResponse(
        choices=[Choice(
            finish_reason=FinishReason.TOOL_CALLS if tool_calls else FinishReason.STOP,
            message=Message(
                role=Role.ASSISTANT, content=content, tool_calls=tool_calls
            ),
        )],
        usage=CompletionUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
    )


class _Provider:
    def __init__(self, ready, pidfile):
        self.config = ProviderConfig()
        self.ready = ready
        self.pidfile = pidfile
        self.calls = 0

    async def create_chat_completion(self, messages, model=None, **kwargs):
        raise AssertionError("streaming only")

    async def stream_chat_completion(self, messages, model=None, **kwargs):
        self.calls += 1
        if self.calls == 1:
            cmd = (
                f"echo $$ > {self.pidfile}; touch {self.ready}; exec sleep 61337"
            )
            call = ChatCompletionMessageToolCall(
                id="c1", type="function",
                function=Function(name="bash", arguments=json.dumps({"cmd": cmd})),
            )
            yield StreamEvent(type="done", response=_response(tool_calls=[call]))
        else:
            yield StreamEvent(type="done", response=_response("done"))

    def request_options(self, **_kwargs):
        return {}


ready, pidfile, workspace = sys.argv[1], sys.argv[2], sys.argv[3]
ProviderClientFactory.from_spec = staticmethod(
    lambda spec, **kw: _Provider(ready, pidfile)
)
app = typer.Typer()
register_harness_cli(app)
args = [
    "exec", "run sleep", "--model", "fake@fake-model",
    "--workspace", workspace, "--json",
]
if len(sys.argv) > 4:
    args += ["--tape-out", sys.argv[4]]
result = CliRunner().invoke(app, args)
sys.stdout.write(result.stdout or "")
if result.exception is not None and not isinstance(result.exception, SystemExit):
    raise result.exception
sys.exit(result.exit_code)
"""


@pytest.mark.parametrize(
    ("sig", "expected_code"),
    [(signal.SIGINT, 130), (signal.SIGTERM, 143)],
)
def test_exec_real_signal_exit_code_and_no_leftover_child(
    tmp_path: Path, sig: int, expected_code: int
) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    ready = tmp_path / "ready.txt"
    pidfile = tmp_path / "child.pid"
    driver = tmp_path / "driver.py"
    driver.write_text(_DRIVER, encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, str(driver), str(ready), str(pidfile), str(workspace)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env={**os.environ, "SAKE_HOME": str(tmp_path / "sake-home")},
    )
    try:
        deadline = time.monotonic() + 30
        while not ready.exists():
            assert time.monotonic() < deadline, "driver never started bash"
            assert proc.poll() is None, proc.stdout.read() if proc.stdout else ""
            time.sleep(0.05)
        child_pid = int(pidfile.read_text(encoding="utf-8").strip())
        proc.send_signal(sig)
        out, _ = proc.communicate(timeout=30)
        assert proc.returncode == expected_code, out
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            try:
                os.kill(child_pid, 0)
            except ProcessLookupError:
                break
            except PermissionError:
                pass
            time.sleep(0.1)
        else:
            os.kill(child_pid, signal.SIGKILL)
            raise AssertionError(f"leftover child {child_pid}")
    finally:
        if proc.poll() is None:
            proc.kill()


def test_exec_sigkill_leaves_live_tape_at_tape_out(tmp_path: Path) -> None:
    run_root = tmp_path / "run-root"
    workspace = run_root / "ws"
    workspace.mkdir(parents=True)
    ready = tmp_path / "ready.txt"
    pidfile = tmp_path / "child.pid"
    tape_out = run_root / "live-tape.jsonl"
    driver = tmp_path / "driver.py"
    driver.write_text(_DRIVER, encoding="utf-8")
    proc = subprocess.Popen(
        [
            sys.executable,
            str(driver),
            str(ready),
            str(pidfile),
            str(workspace),
            str(tape_out),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env={**os.environ, "SAKE_HOME": str(run_root / "sake-home")},
    )
    child_pid: int | None = None
    try:
        deadline = time.monotonic() + 30
        while not ready.exists():
            assert time.monotonic() < deadline, "driver never started bash"
            assert proc.poll() is None
            time.sleep(0.05)
        child_pid = int(pidfile.read_text(encoding="utf-8").strip())
        proc.send_signal(signal.SIGKILL)
        proc.wait(timeout=30)
        assert proc.returncode == -signal.SIGKILL
        assert tape_out.is_file()
        assert tape_out.is_symlink()
        moved_root = tmp_path / "moved-root"
        run_root.rename(moved_root)
        moved_tape = moved_root / "live-tape.jsonl"
        assert moved_tape.is_file()
        content = moved_tape.read_text(encoding="utf-8")
        assert "exec.start" in content
        assert "bash" in content
    finally:
        if proc.poll() is None:
            proc.kill()
        if child_pid is not None:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.kill(child_pid, signal.SIGKILL)


def test_exec_external_read_omits_add_dir_and_skips_exit_plan_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    workspace = tmp_path / "ws"
    outside = tmp_path / "outside"
    workspace.mkdir()
    outside.mkdir()
    secret_file = outside / "ext.txt"
    secret_file.write_text("outside data\n", encoding="utf-8")

    provider = _FakeProvider(
        [
            _response(
                None,
                tool_calls=[
                    _tool_call(
                        "w1",
                        "write",
                        {"path": str(secret_file), "content": "overwrite"},
                    )
                ],
            ),
            _response("blocked"),
        ]
    )
    _patch_provider(monkeypatch, provider)
    captured_apps: list[Any] = []
    orig_build = cli_exec.build_app_runtime

    def spy_build(*args: Any, **kwargs: Any) -> Any:
        app = orig_build(*args, **kwargs)
        captured_apps.append(app)
        return app

    monkeypatch.setattr(cli_exec, "build_app_runtime", spy_build)

    result = _invoke(
        "exec",
        "read external",
        "--model",
        "fake@fake-model",
        "--workspace",
        workspace,
        "--json",
    )
    assert result.exit_code == 0, result.output
    assert len(captured_apps) == 1
    app = captured_apps[0]
    assert "exit_plan_mode" not in app.session.tools.names()
    app.reload_extensions()
    assert "exit_plan_mode" not in app.session.tools.names()

    tool_msgs = [
        m.content or "" for m in provider.calls[-1]["messages"] if m.role is Role.TOOL
    ]
    assert len(tool_msgs) == 1
    payload = json.loads(tool_msgs[0])
    assert payload["error"] == "path_escapes_workspace"
    assert "--add-dir" not in payload["hint"]
    assert "/add-dir" not in payload["hint"]


def test_exec_forwards_stream_timeouts_to_provider_and_tape(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    captured = _patch_provider(monkeypatch, _FakeProvider([_response()]))
    tape_path = tmp_path / "tape.jsonl"

    result = _invoke(
        "exec",
        "hi",
        "--model",
        "fake@fake-model",
        "--workspace",
        workspace,
        "--stream-first-timeout",
        "12.5",
        "--stream-idle-timeout",
        "7",
        "--tape-out",
        tape_path,
    )

    assert result.exit_code == 0, result.output
    timeouts = {"stream_first_timeout": 12.5, "stream_idle_timeout": 7.0}
    assert captured["overrides"] == timeouts
    entries = [
        json.loads(line)["entry"]
        for line in tape_path.read_text(encoding="utf-8").splitlines()[1:]
    ]
    [start] = [
        e["payload"]["data"]
        for e in entries
        if e["kind"] == "event" and e["payload"].get("type") == "exec.start"
    ]
    assert timeouts.items() <= start.items()


@pytest.mark.parametrize(
    "option", ["--timeout", "--stream-first-timeout", "--stream-idle-timeout"]
)
@pytest.mark.parametrize("value", ["nan", "inf", "-inf", "0", "-1"])
def test_exec_rejects_invalid_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    option: str,
    value: str,
) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    called: list[str] = []

    def fake_from_spec(spec: str, **overrides: Any) -> Any:
        called.append(spec)
        return _FakeProvider([])

    monkeypatch.setattr(ProviderClientFactory, "from_spec", fake_from_spec)
    report = tmp_path / "timeout.json"

    result = _invoke(
        "exec",
        "hi",
        "--model",
        "fake@fake-model",
        "--workspace",
        workspace,
        option,
        value,
        "--report-out",
        report,
        "--json",
    )

    assert result.exit_code == 1, result.output
    assert (
        json.loads(report.read_text(encoding="utf-8"))["exit_reason"] == "setup_error"
    )
    assert called == []

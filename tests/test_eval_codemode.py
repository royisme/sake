"""Tests for Code Mode eval isolation and the offline comparison suite."""

from __future__ import annotations

import asyncio
import os
import shutil
import sys
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest

from sake.eval import CaseTrialResult, EvalBudget, EvalCase, EvalRunner
from sake.eval.codemode_report import (
    ModeComparison,
    compare_modes,
    format_comparison,
)
from sake.eval.codemode_suite import (
    CodemodeComparison,
    codemode_suite,
    run_codemode_comparison,
)
from sake.eval.isolation import ModeIsolationError, verify_modes
from sake.provider.client import ProviderClient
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

needs_worker = pytest.mark.skipif(
    sys.platform != "darwin" and shutil.which("bwrap") is None,
    reason="the run_code worker sandbox needs Seatbelt or bubblewrap",
)


class _OneToolThenHang(ProviderClient):
    """Reads one file, then never answers again unless told to finish."""

    def __init__(self, *, hang: bool) -> None:
        super().__init__(ProviderConfig())
        self.tool_names: list[set[str]] = []
        self._hang = hang

    async def create_chat_completion(
        self, messages: list[Any], model: str | None = None, **kwargs: Any
    ) -> CompletionResponse:
        raise NotImplementedError

    async def stream_chat_completion(
        self, messages: list[Any], model: str | None = None, **kwargs: Any
    ) -> AsyncIterator[StreamEvent]:
        self.tool_names.append(
            {t["function"]["name"] for t in kwargs.get("tools") or []}
        )
        first = len(self.tool_names) == 1
        if not first and self._hang:
            await asyncio.sleep(60)
        call = ChatCompletionMessageToolCall(
            id="c1",
            type="function",
            function=Function(name="read", arguments='{"path": "README.md"}'),
        )
        message = Message(
            role=Role.ASSISTANT,
            content=None if first else "done",
            tool_calls=[call] if first else None,
        )
        finish = FinishReason.TOOL_CALLS if first else FinishReason.STOP
        yield StreamEvent(
            type="done",
            response=CompletionResponse(
                choices=[Choice(message=message, finish_reason=finish)],
                usage=CompletionUsage(
                    prompt_tokens=11, completion_tokens=3, total_tokens=14
                ),
            ),
        )


async def _git_repo(root: Path) -> Path:
    root.mkdir()
    (root / "README.md").write_text("seed\n", encoding="utf-8")
    identity = ("-c", "user.email=eval@sake.test", "-c", "user.name=Eval")
    for args in (("init", "-b", "main"), ("add", "."), ("commit", "-m", "init")):
        proc = await asyncio.create_subprocess_exec("git", *identity, *args, cwd=root)
        assert await proc.wait() == 0
    return root


@pytest.mark.asyncio
async def test_trial_ignores_host_modes_and_leaves_no_trace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    prefs = home / "settings.json"
    prefs.write_text('{"codemode": "on", "context_mode": "on"}', encoding="utf-8")
    host = {
        "SAKE_HOME": str(home),
        "SAKE_CODEMODE": "only",
        "SAKE_CONTEXT_MODE": "on",
        "SAKE_CODEMODE_UNSANDBOXED": "1",
    }
    for name, value in host.items():
        monkeypatch.setenv(name, value)
    provider = _OneToolThenHang(hang=False)
    runner = EvalRunner(
        project_root=await _git_repo(tmp_path / "repo"),
        worktrees_root=tmp_path / "wt",
        provider=provider,
    )
    (trial,) = await runner.run_case(EvalCase(id="c", group="golden", prompt="go"))

    assert trial.passed, trial.error
    assert (trial.codemode, trial.context_mode) == ("off", "off")
    assert trial.sandbox_backend == "none"
    assert all("read" in names for names in provider.tool_names)
    assert not any({"run_code", "ctx_search"} & names for names in provider.tool_names)
    assert {name: os.environ.get(name) for name in host} == host
    assert [path.name for path in home.rglob("*") if path.is_file()] == [prefs.name]


@pytest.mark.asyncio
async def test_timed_out_trial_keeps_the_usage_it_already_spent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    runner = EvalRunner(
        project_root=await _git_repo(tmp_path / "repo"),
        worktrees_root=tmp_path / "wt",
        provider=_OneToolThenHang(hang=True),
    )
    case = EvalCase(
        id="c", group="golden", prompt="go", budget=EvalBudget(timeout_seconds=1.5)
    )
    (trial,) = await runner.run_case(case)

    assert not trial.passed
    assert "timed out" in (trial.error or "") or "timeout" in (trial.error or "")
    assert (trial.input_tokens, trial.output_tokens, trial.tool_calls) == (11, 3, 1)


class _Controller:
    def __init__(self, mode: str, *, sandboxed: bool = True) -> None:
        self.mode, self.sandboxed = mode, sandboxed
        self.sandbox_backend = "seatbelt"


class _Session:
    def __init__(self, codemode: _Controller, context_mode: _Controller) -> None:
        self.codemode, self.context_mode = codemode, context_mode


def test_verify_modes_rejects_a_wrong_mode_or_an_unsandboxed_worker() -> None:
    case = EvalCase(
        id="c", group="golden", prompt="p", codemode="only", context_mode="on"
    )
    good = _Session(_Controller("only"), _Controller("on"))
    assert verify_modes(good, case) == "seatbelt"
    with pytest.raises(ModeIsolationError, match="expected"):
        verify_modes(_Session(_Controller("only"), _Controller("off")), case)
    with pytest.raises(ModeIsolationError, match="not sandboxed"):
        verify_modes(
            _Session(_Controller("only", sandboxed=False), _Controller("on")), case
        )


@needs_worker
@pytest.mark.asyncio
async def test_trial_runs_in_the_modes_its_case_asks_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    provider = _OneToolThenHang(hang=False)
    runner = EvalRunner(
        project_root=await _git_repo(tmp_path / "repo"),
        worktrees_root=tmp_path / "wt",
        provider=provider,
    )
    case = EvalCase(
        id="c", group="golden", prompt="go", codemode="on", context_mode="on"
    )
    (trial,) = await runner.run_case(case)

    assert trial.passed, trial.error
    assert trial.sandbox_backend == (
        "seatbelt" if sys.platform == "darwin" else "bwrap"
    )
    assert {"run_code", "ctx_search"} <= provider.tool_names[0]


def test_suite_covers_every_scenario_in_every_mode_pair() -> None:
    cases = codemode_suite().cases
    assert len({case.id for case in cases}) == 24
    assert len({case.tags[0] for case in cases}) == 4
    assert len({(case.codemode, case.context_mode) for case in cases}) == 6


def test_comparison_table_marks_unknown_and_partial_values() -> None:
    trials = [
        CaseTrialResult(
            case_id="scan-only-off",
            trial_index=i,
            passed=i == 0,
            codemode="only",
            context_mode="off",
            latency_ms=10,
            input_tokens=100,
            cached_read_tokens=40 if i == 0 else None,
            coverage={"llm_calls": 1, "input_tokens": 1, "cached_read_tokens": 1 - i},
        )
        for i in range(2)
    ]
    (row,) = compare_modes(trials)
    assert (row.scenario, row.trials, row.pass_rate) == ("scan", 2, 0.5)
    assert (row.model_calls, row.input_tokens, row.wall_ms) == (2, 200, 20)

    header, _, line = format_comparison([row]).splitlines()
    names = [name.strip() for name in header.strip("|").split("|")]
    cells = dict(
        zip(names, [c.strip() for c in line.strip("|").split("|")], strict=True)
    )
    assert cells["pass"] == "50%"
    assert cells["input"] == "200"
    assert cells["cache read"] == "40+"
    assert cells["cache write"] == cells["mcp peak"] == "n/a"


def _row(
    comparison: CodemodeComparison, scenario: str, codemode: str, context_mode: str
) -> ModeComparison:
    return next(
        row
        for row in comparison.rows
        if (row.scenario, row.codemode, row.context_mode)
        == (scenario, codemode, context_mode)
    )


@needs_worker
@pytest.mark.asyncio
async def test_offline_comparison_over_all_modes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    comparison = await run_codemode_comparison(
        await _git_repo(tmp_path / "repo"), worktrees_root=tmp_path / "wt"
    )
    failed = [(t.case_id, t.error) for t in comparison.report.trials if not t.passed]
    assert not failed
    assert not (tmp_path / "home").exists()
    assert len(comparison.rows) == 24
    assert all(row.cached_read_tokens is not None for row in comparison.rows)

    for context_mode in ("off", "on"):
        direct = _row(comparison, "aggregate", "off", context_mode)
        assert direct.nested_tool_calls == 0
        for codemode in ("on", "only"):
            nested = _row(comparison, "aggregate", codemode, context_mode)
            assert nested.model_calls < direct.model_calls
            assert (nested.tool_result_bytes or 0) * 3 < (direct.tool_result_bytes or 0)
            assert (nested.input_tokens or 0) < (direct.input_tokens or 0)
            assert (nested.tool_calls, nested.nested_tool_calls) == (1, 14)

            fanout = _row(comparison, "mcp-fanout", codemode, context_mode)
            assert (fanout.mcp_peak_calls or 0) > 1
            assert fanout.nested_tool_calls == 9
            assert fanout.nested_write_effects == 1

            recovery = _row(comparison, "recovery", codemode, context_mode)
            assert (recovery.tool_calls, recovery.tool_errors) == (2, 1)
            assert (recovery.nested_tool_calls, recovery.nested_tool_errors) == (3, 1)
            assert recovery.nested_write_effects == 2
            assert recovery.nested_unknown_effects == 0

        single = _row(comparison, "single-step", "off", context_mode)
        wrapped = _row(comparison, "single-step", "on", context_mode)
        assert wrapped.model_calls == single.model_calls
        assert (wrapped.input_tokens or 0) > (single.input_tokens or 0)

    plain = _row(comparison, "aggregate", "on", "off")
    indexed = _row(comparison, "aggregate", "on", "on")
    assert (indexed.tool_result_bytes or 0) * 10 < (plain.tool_result_bytes or 0)
    assert indexed.worker_stdout_bytes == plain.worker_stdout_bytes

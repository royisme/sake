"""Offline tests for the Harbor ATIF converter and agent (no container, no network)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from integrations.harbor.atif import (  # noqa: E402
    parse_tape,
    rebuild_summary_from_tape,
    redact_text,
    tape_to_trajectory,
    to_sake_model_spec,
)
from integrations.harbor.usage import per_model_usage  # noqa: E402

SECRET = "sk-live-supersecret99"


def _entry(entry_id: int, kind: str, payload: dict) -> dict:
    return {
        "kind": "TAPE_ENTRY",
        "entry": {
            "id": entry_id,
            "kind": kind,
            "payload": payload,
            "created_at": "2026-12-16T10:00:00+00:00",
            "parent_id": None,
        },
    }


def _write_tape(
    path: Path,
    *,
    torn: bool = False,
    aux_cost_unknown: bool = False,
    secret: str = SECRET,
    main_served: str | None = None,
    aux_model: str = "gpt-test",
    through_entry: int | None = None,
    tool_args: dict | None = None,
) -> Path:
    def served_field() -> dict:
        return {"served_model": main_served} if main_served else {}

    lines = [
        json.dumps(
            {
                "kind": "SESSION_META",
                "meta": {"id": "sess-1", "title": "t", "model": "openai@gpt-test"},
            }
        ),
        json.dumps(_entry(1, "system", {"content": "sys"})),
        json.dumps(_entry(2, "user", {"content": f"do it with {secret}"})),
        json.dumps(
            _entry(
                3,
                "assistant",
                {
                    "message": {
                        "role": "assistant",
                        "content": "running",
                        "reasoning_content": "think",
                        "tool_calls": [
                            {
                                "id": "call-1",
                                "type": "function",
                                "function": {
                                    "name": "bash",
                                    "arguments": json.dumps(
                                        tool_args
                                        if tool_args is not None
                                        else {"command": f"echo {secret} Bearer abc123"}
                                    ),
                                },
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                },
            )
        ),
        json.dumps(
            _entry(
                4,
                "usage",
                {
                    "usage": {
                        "prompt_tokens": 120,
                        "completion_tokens": 30,
                        "prompt_tokens_details": {
                            "cached_tokens": 20,
                            "cache_write_tokens": 5,
                        },
                        "cost": None,
                    },
                    "model": "gpt-test",
                    **served_field(),
                },
            )
        ),
        json.dumps(
            _entry(
                5,
                "tool_result",
                {
                    "tool_call_id": "call-1",
                    "tool_name": "bash",
                    "content": f"out AIzaSyFakeKey1234567890 {secret}",
                    "status": "ok",
                    "metadata": {},
                    "fatal": False,
                    "terminate": False,
                },
            )
        ),
        json.dumps(
            _entry(
                6,
                "assistant",
                {
                    "message": {"role": "assistant", "content": "done"},
                    "finish_reason": "stop",
                },
            )
        ),
        json.dumps(
            _entry(
                7,
                "usage",
                {
                    "usage": {
                        "prompt_tokens": 80,
                        "completion_tokens": 10,
                        "prompt_tokens_details": {"cached_tokens": 0},
                    },
                    "model": "gpt-test",
                    **served_field(),
                },
            )
        ),
        json.dumps(
            _entry(
                8,
                "event",
                {
                    "type": "trace.llm_call",
                    "data": {
                        "prompt_tokens": 120,
                        "cached_tokens": 20,
                        "cache_write_tokens": 5,
                        "completion_tokens": 30,
                        "cost_usd": 0.002,
                        "cost_unknown": False,
                        "is_error": False,
                        "model": "gpt-test",
                        **served_field(),
                    },
                },
            )
        ),
        json.dumps(
            _entry(
                9,
                "event",
                {
                    "type": "trace.llm_call",
                    "data": {
                        "prompt_tokens": 80,
                        "cached_tokens": 0,
                        "cache_write_tokens": 0,
                        "completion_tokens": 10,
                        "cost_usd": 0.001,
                        "cost_unknown": False,
                        "is_error": False,
                        "model": "gpt-test",
                        **served_field(),
                    },
                },
            )
        ),
        json.dumps(
            _entry(
                10,
                "event",
                {
                    "type": "trace.aux_llm_call",
                    "data": {
                        "source": "subagent",
                        "model": aux_model,
                        "prompt_tokens": 50,
                        "cached_tokens": 0,
                        "cache_write_tokens": 0,
                        "completion_tokens": 5,
                        "cost_usd": None if aux_cost_unknown else 0.0005,
                        "cost_unknown": aux_cost_unknown,
                        "is_error": False,
                    },
                },
            )
        ),
    ]
    if through_entry is not None:
        kept = [lines[0]]
        for line in lines[1:]:
            entry_id = json.loads(line)["entry"]["id"]
            if entry_id <= through_entry:
                kept.append(line)
        lines = kept
    if torn:
        lines.append('{"kind": "TAPE_ENTRY", "entry": {"id": 11, "kind": "assist')
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _report(served_models: list[str] | None = None) -> dict:
    return {
        "schema_version": 1,
        "sake_version": "0.1.0",
        "model": "openai@gpt-test",
        "served_models": served_models if served_models is not None else ["gpt-test"],
        "reasoning": "medium",
        "exit_reason": "completed",
        "error": None,
        "wall_seconds": 12.5,
        "steps": {"main": 2, "subagent": 1},
        "modes": {
            "codemode": "off",
            "codemode_sandboxed": False,
            "context_mode": "off",
        },
        "usage": {
            "main": {
                "calls": 2,
                "input": 200,
                "cache_read": 20,
                "cache_write": 5,
                "output": 40,
                "cost_usd": 0.003,
            },
            "subagent": {
                "calls": 1,
                "input": 50,
                "cache_read": 0,
                "cache_write": 0,
                "output": 5,
                "cost_usd": 0.0005,
            },
            "side_query": {
                "calls": 0,
                "input": 0,
                "cache_read": 0,
                "cache_write": 0,
                "output": 0,
                "cost_usd": 0.0,
            },
            "compaction": {
                "calls": 0,
                "input": 0,
                "cache_read": 0,
                "cache_write": 0,
                "output": 0,
                "cost_usd": 0.0,
            },
        },
        "cost_usd": 0.0035,
        "cost_complete": True,
        "session_tape": "session.jsonl",
    }


def test_to_sake_model_spec_maps_supported_providers() -> None:
    assert to_sake_model_spec("openai/gpt-5") == "openai@gpt-5"
    assert (
        to_sake_model_spec("openai/gpt-5", api_format="openai_responses")
        == "openai-responses@gpt-5"
    )
    assert to_sake_model_spec("anthropic/claude-x") == "anthropic@claude-x"
    assert to_sake_model_spec("gemini/gemini-2") == "google@gemini-2"
    assert to_sake_model_spec("google/gemini-2") == "google@gemini-2"


def test_to_sake_model_spec_rejects_unsupported_provider() -> None:
    with pytest.raises(ValueError, match="unsupported provider"):
        to_sake_model_spec("xai/grok-1")
    with pytest.raises(ValueError, match="provider/model"):
        to_sake_model_spec("gpt-5")


def test_tape_to_trajectory_maps_steps_tools_metrics_and_redacts(
    tmp_path: Path,
) -> None:
    tape = _write_tape(tmp_path / "session.jsonl")
    trajectory = tape_to_trajectory(tape, _report(), secrets=(SECRET,))
    assert trajectory["schema_version"] == "ATIF-v1.8"
    assert trajectory["session_id"] == "sess-1"
    assert trajectory["agent"] == {
        "name": "sake",
        "version": "0.1.0",
        "model_name": "openai@gpt-test",
    }
    steps = trajectory["steps"]
    assert [s["step_id"] for s in steps] == list(range(1, len(steps) + 1))
    assert [s["source"] for s in steps] == ["system", "user", "agent", "agent"]
    assistant = steps[2]
    assert assistant["reasoning_content"] == "think"
    assert assistant["tool_calls"][0]["tool_call_id"] == "call-1"
    assert assistant["tool_calls"][0]["function_name"] == "bash"
    assert assistant["metrics"] == {
        "prompt_tokens": 120,
        "completion_tokens": 30,
        "cached_tokens": 20,
        "cost_usd": 0.002,
    }
    observation = assistant["observation"]["results"][0]
    assert observation["source_call_id"] == "call-1"
    assert observation["extra"]["tool_name"] == "bash"
    final = trajectory["final_metrics"]
    assert final["total_prompt_tokens"] == 250
    assert final["total_completion_tokens"] == 45
    assert final["total_cached_tokens"] == 20
    assert final["total_cost_usd"] == 0.0035
    assert final["total_steps"] == len(steps)
    assert final["extra"]["cache_write_tokens"] == 5
    assert final["extra"]["exit_reason"] == "completed"
    assert final["extra"]["cost_complete"] is True
    assert final["extra"]["partial_tape"] is False
    assert final["extra"]["modes"]["codemode"] == "off"
    dumped = json.dumps(trajectory)
    assert SECRET not in dumped
    assert "AIzaSyFakeKey" not in dumped
    assert "abc123" not in dumped


def test_torn_final_tape_line_marks_partial_tape(tmp_path: Path) -> None:
    tape = _write_tape(tmp_path / "session.jsonl", torn=True)
    _meta, entries, partial = parse_tape(tape)
    assert partial is True
    assert len(entries) == 10
    trajectory = tape_to_trajectory(tape, _report())
    assert trajectory["final_metrics"]["extra"]["partial_tape"] is True
    summary = rebuild_summary_from_tape(tape)
    assert summary["cost_complete"] is False
    assert summary["partial_tape"] is True


def test_rebuild_summary_from_tape_includes_aux_cost(tmp_path: Path) -> None:
    tape = _write_tape(tmp_path / "session.jsonl")
    summary = rebuild_summary_from_tape(tape)
    assert summary["usage"]["main"] == {
        "calls": 2,
        "input": 200,
        "cache_read": 20,
        "cache_write": 5,
        "output": 40,
        "cost_usd": pytest.approx(0.003),
    }
    assert summary["usage"]["subagent"]["input"] == 50
    assert summary["cost_usd"] is None
    assert summary["cost_complete"] is False
    assert summary["partial_tape"] is False


def test_rebuild_summary_marks_unknown_aux_cost_incomplete(tmp_path: Path) -> None:
    tape = _write_tape(tmp_path / "session.jsonl", aux_cost_unknown=True)
    summary = rebuild_summary_from_tape(tape)
    assert summary["cost_complete"] is False
    trajectory = tape_to_trajectory(tape)
    assert trajectory["final_metrics"]["total_cost_usd"] is None
    assert trajectory["final_metrics"]["extra"]["cost_complete"] is False


def test_rebuild_keeps_usage_only_call_after_earlier_trace(tmp_path: Path) -> None:
    tape = _write_tape(tmp_path / "session.jsonl", through_entry=8)
    summary = rebuild_summary_from_tape(tape)
    assert summary["usage"]["main"]["calls"] == 2
    assert summary["usage"]["main"]["input"] == 200
    assert summary["usage"]["main"]["output"] == 40
    assert summary["cost_usd"] is None
    assert summary["cost_complete"] is False
    assert summary["partial_tape"] is False


def test_rebuild_torn_tail_keeps_earlier_calls(tmp_path: Path) -> None:
    tape = _write_tape(tmp_path / "session.jsonl", through_entry=9, torn=True)
    summary = rebuild_summary_from_tape(tape)
    assert summary["usage"]["main"]["calls"] == 2
    assert summary["usage"]["main"]["input"] == 200
    assert summary["usage"]["main"]["output"] == 40
    assert summary["cost_usd"] is None
    assert summary["cost_complete"] is False
    assert summary["partial_tape"] is True


def test_reportless_trajectory_total_cost_is_null(tmp_path: Path) -> None:
    tape = _write_tape(tmp_path / "session.jsonl")
    trajectory = tape_to_trajectory(tape)
    final = trajectory["final_metrics"]
    assert final["total_prompt_tokens"] == 250
    assert final["total_completion_tokens"] == 45
    assert final["total_cost_usd"] is None
    assert final["extra"]["cost_complete"] is False
    assert final["extra"]["partial_tape"] is False


def test_to_sake_model_spec_rejects_incompatible_format() -> None:
    with pytest.raises(ValueError, match="incompatible"):
        to_sake_model_spec("anthropic/claude-x", api_format="openai_responses")
    with pytest.raises(ValueError, match="incompatible"):
        to_sake_model_spec("openai/gpt-5", api_format="anthropic_messages")
    with pytest.raises(ValueError, match="incompatible"):
        to_sake_model_spec("google/gemini-2", api_format="openai_chat_completions")
    with pytest.raises(ValueError, match="incompatible"):
        to_sake_model_spec("openai/gpt-5", api_format="google_generate_content")


def test_redact_text_includes_short_supplied_secrets() -> None:
    assert redact_text("value xyz end", secrets=("xyz",)) == "value [REDACTED] end"
    assert "q" not in redact_text("aqb", secrets=("q",))


def test_redaction_preserves_schema_keys_and_timestamps(tmp_path: Path) -> None:
    tape = _write_tape(tmp_path / "session.jsonl")
    trajectory = tape_to_trajectory(tape, _report(), secrets=["message"])
    for step in trajectory["steps"]:
        assert "message" in step
        assert "[REDACTED]" not in step
        assert step["timestamp"] == "2026-12-16T10:00:00+00:00"
    assert [s["source"] for s in trajectory["steps"]] == [
        "system",
        "user",
        "agent",
        "agent",
    ]


def test_tool_argument_mapping_keys_are_redacted_and_validate(
    tmp_path: Path,
) -> None:
    pytest.importorskip("harbor")
    from harbor.utils.trajectory_validator import TrajectoryValidator

    tape = _write_tape(
        tmp_path / "session.jsonl",
        secret="opaque-k",
        tool_args={"headers": {"opaque-k": "v"}, "command": "echo opaque-k"},
    )
    trajectory = tape_to_trajectory(tape, _report(), secrets=("opaque-k",))
    agent_step = next(s for s in trajectory["steps"] if s["source"] == "agent")
    assert agent_step["tool_calls"][0]["arguments"] == {
        "headers": {"[REDACTED]": "v"},
        "command": "echo [REDACTED]",
    }
    dumped = json.dumps(trajectory)
    assert "opaque-k" not in dumped
    path = tmp_path / "trajectory.json"
    path.write_text(dumped, encoding="utf-8")
    assert TrajectoryValidator().validate(path) is True


def test_per_model_usage_returns_none_without_tape_when_report_has_aux_usage() -> None:
    assert (
        per_model_usage([], _report(served_models=["main-v1"]), report_present=True)
        is None
    )


def test_per_model_usage_returns_none_when_totals_mismatch_with_other_model(
    tmp_path: Path,
) -> None:
    tape = _write_tape(
        tmp_path / "session.jsonl", main_served="main-v1", aux_model="small"
    )
    lines = [
        line
        for line in tape.read_text(encoding="utf-8").splitlines()
        if json.loads(line).get("entry", {}).get("id") not in {7, 9}
    ]
    tape.write_text("\n".join(lines) + "\n", encoding="utf-8")
    _meta, entries, _partial = parse_tape(tape)
    assert (
        per_model_usage(
            entries, _report(served_models=["main-v1"]), report_present=True
        )
        is None
    )


def test_optional_usage_matches_own_turn_and_unknown_cost_omitted(
    tmp_path: Path,
) -> None:
    lines = [
        json.dumps(
            {"kind": "SESSION_META", "meta": {"id": "s", "model": "openai@gpt-test"}}
        ),
        json.dumps(_entry(1, "user", {"content": "hi"})),
        json.dumps(
            _entry(
                2,
                "assistant",
                {"message": {"role": "assistant", "content": "a"}},
            )
        ),
        json.dumps(
            _entry(
                3,
                "event",
                {
                    "type": "trace.llm_call",
                    "data": {
                        "prompt_tokens": 0,
                        "cached_tokens": 0,
                        "cache_write_tokens": 0,
                        "completion_tokens": 0,
                        "cost_usd": 0.0,
                        "cost_unknown": True,
                        "is_error": False,
                        "model": "gpt-test",
                    },
                },
            )
        ),
        json.dumps(
            _entry(
                4,
                "assistant",
                {"message": {"role": "assistant", "content": "b"}},
            )
        ),
        json.dumps(
            _entry(
                5,
                "usage",
                {
                    "usage": {"prompt_tokens": 80, "completion_tokens": 10},
                    "model": "gpt-test",
                },
            )
        ),
        json.dumps(
            _entry(
                6,
                "event",
                {
                    "type": "trace.llm_call",
                    "data": {
                        "prompt_tokens": 80,
                        "cached_tokens": 0,
                        "cache_write_tokens": 0,
                        "completion_tokens": 10,
                        "cost_usd": 0.001,
                        "cost_unknown": False,
                        "is_error": False,
                        "model": "gpt-test",
                    },
                },
            )
        ),
    ]
    tape = tmp_path / "session.jsonl"
    tape.write_text("\n".join(lines) + "\n", encoding="utf-8")
    trajectory = tape_to_trajectory(tape)
    assistant_steps = [s for s in trajectory["steps"] if s["source"] == "agent"]
    assert "cost_usd" not in assistant_steps[0].get("metrics", {})
    assert assistant_steps[1]["metrics"] == {
        "prompt_tokens": 80,
        "completion_tokens": 10,
        "cached_tokens": 0,
        "cost_usd": 0.001,
    }
    assert trajectory["final_metrics"]["total_prompt_tokens"] == 80
    assert trajectory["final_metrics"]["total_completion_tokens"] == 10


def test_trajectory_passes_real_harbor_validator(tmp_path: Path) -> None:
    pytest.importorskip("harbor")
    from harbor.utils.trajectory_validator import TrajectoryValidator

    tape = _write_tape(tmp_path / "session.jsonl")
    trajectory = tape_to_trajectory(tape, _report(), secrets=["message"])
    path = tmp_path / "trajectory.json"
    path.write_text(json.dumps(trajectory), encoding="utf-8")
    assert TrajectoryValidator().validate(path) is True


def test_tape_to_trajectory_without_tape_uses_report_only(tmp_path: Path) -> None:
    trajectory = tape_to_trajectory(tmp_path / "missing.jsonl", _report())
    assert len(trajectory["steps"]) == 1
    assert trajectory["final_metrics"]["total_prompt_tokens"] == 250


class _FakeEnvironment:
    def __init__(self) -> None:
        self.default_user = "agent"
        self.commands: list[dict] = []
        self.uploads: list[tuple[Path, str, str]] = []

    async def exec(self, command="", user=None, env=None, cwd=None, timeout_sec=None):
        self.commands.append({"command": command, "user": user, "env": env or {}})
        return SimpleNamespace(stdout="", stderr="", return_code=0)

    async def upload_file(self, source_path, target_path):
        content = Path(source_path).read_text(encoding="utf-8", errors="replace")
        self.uploads.append((Path(source_path), str(target_path), content))


def test_harbor_agent_install_run_and_populate(tmp_path: Path, monkeypatch) -> None:
    harbor = pytest.importorskip("harbor")
    assert harbor is not None
    monkeypatch.setenv("OPENAI_API_KEY", SECRET)
    from integrations.harbor.sake_agent import SakeInstalledAgent

    wheel = tmp_path / "sake-0.1.0-py3-none-any.whl"
    wheel.write_bytes(b"fake-wheel")
    logs_dir = tmp_path / "agent-logs"
    logs_dir.mkdir()
    agent = SakeInstalledAgent(
        logs_dir, model_name="openai/gpt-test", wheel_path=str(wheel)
    )
    env = _FakeEnvironment()

    import asyncio

    asyncio.run(agent.install(env))
    joined = "\n".join(c["command"] for c in env.commands)
    assert "uv tool install --python 3.12" in joined
    assert "chmod a+r" in joined
    assert any(str(wheel.name) in target for _src, target, _c in env.uploads)

    asyncio.run(
        agent.run("build the thing", env, harbor.models.agent.context.AgentContext())
    )
    joined = "\n".join(c["command"] for c in env.commands)
    assert "sake exec" in joined
    assert "--prompt-file" in joined and "prompt.txt" in joined
    assert "--model openai@gpt-test" in joined or "openai@gpt-test" in joined
    assert "--codemode off" in joined
    assert "unset SAKE_GLOBAL_MEMORY SAKE_MAX_STEPS" in joined
    assert any(content == "build the thing" for _s, _t, content in env.uploads)
    run_env = next(c["env"] for c in env.commands if "sake exec" in c["command"])
    assert run_env["SAKE_HOME"].endswith("sake/sake-home")
    assert run_env["SAKE_GLOBAL_SKILLS"].endswith("sake/empty-skills")
    assert run_env["OPENAI_API_KEY"] == SECRET

    sake_log_dir = logs_dir / "sake"
    sake_log_dir.mkdir(parents=True)
    _write_tape(sake_log_dir / "session.jsonl")
    (sake_log_dir / "report.json").write_text(json.dumps(_report()), encoding="utf-8")
    from harbor.models.agent.context import AgentContext

    context = AgentContext()
    agent.populate_context_post_run(context)
    assert context.n_input_tokens == 250
    assert context.n_cache_tokens == 20
    assert context.n_output_tokens == 45
    assert context.cost_usd == pytest.approx(0.0035)
    assert context.metadata["exit_reason"] == "completed"
    assert context.model_usage["gpt-test"].n_input_tokens == 250
    trajectory_path = logs_dir / "trajectory.json"
    assert trajectory_path.exists()
    assert SECRET not in trajectory_path.read_text(encoding="utf-8")


def _make_agent(tmp_path: Path, model_name: str, **kwargs):
    from integrations.harbor.sake_agent import SakeInstalledAgent

    wheel = tmp_path / "sake-0.1.0-py3-none-any.whl"
    wheel.write_bytes(b"fake-wheel")
    logs_dir = tmp_path / "agent-logs"
    logs_dir.mkdir(exist_ok=True)
    return (
        SakeInstalledAgent(
            logs_dir, model_name=model_name, wheel_path=str(wheel), **kwargs
        ),
        logs_dir,
    )


def test_harbor_agent_google_opaque_key_is_forwarded_and_redacted(
    tmp_path: Path, monkeypatch
) -> None:
    pytest.importorskip("harbor")
    opaque = "opaque-example-key"
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GOOGLE_GENERATIVE_AI_API_KEY", opaque)
    agent, logs_dir = _make_agent(tmp_path, "google/gemini-2.5-pro")
    assert opaque in agent._secrets()
    env = _FakeEnvironment()
    import asyncio

    asyncio.run(agent.run("hi", env, object()))
    run_env = next(c["env"] for c in env.commands if "sake exec" in c["command"])
    assert run_env["GOOGLE_API_KEY"] == opaque
    sake_log_dir = logs_dir / "sake"
    sake_log_dir.mkdir(parents=True)
    _write_tape(sake_log_dir / "session.jsonl", secret=opaque)
    (sake_log_dir / "report.json").write_text(json.dumps(_report()), encoding="utf-8")
    from harbor.models.agent.context import AgentContext

    context = AgentContext()
    agent.populate_context_post_run(context)
    trajectory_text = (logs_dir / "trajectory.json").read_text(encoding="utf-8")
    assert opaque not in trajectory_text
    assert "[REDACTED]" in trajectory_text


def test_harbor_agent_per_model_attribution_main_and_aux(
    tmp_path: Path, monkeypatch
) -> None:
    pytest.importorskip("harbor")
    monkeypatch.setenv("OPENAI_API_KEY", SECRET)
    agent, logs_dir = _make_agent(tmp_path, "openai/gpt-test")
    sake_log_dir = logs_dir / "sake"
    sake_log_dir.mkdir(parents=True)
    _write_tape(
        sake_log_dir / "session.jsonl", main_served="main-v1", aux_model="small"
    )
    (sake_log_dir / "report.json").write_text(
        json.dumps(_report(served_models=["main-v1", "small"])), encoding="utf-8"
    )
    from harbor.models.agent.context import AgentContext

    context = AgentContext()
    agent.populate_context_post_run(context)
    assert context.n_input_tokens == 250
    assert context.cost_usd == pytest.approx(0.0035)
    main_usage = context.model_usage["main-v1"]
    assert (
        main_usage.n_input_tokens,
        main_usage.n_cache_tokens,
        main_usage.n_output_tokens,
    ) == (200, 20, 40)
    assert main_usage.cost_usd == pytest.approx(0.003)
    aux_usage = context.model_usage["small"]
    assert (
        aux_usage.n_input_tokens,
        aux_usage.n_cache_tokens,
        aux_usage.n_output_tokens,
    ) == (50, 0, 5)
    assert aux_usage.cost_usd == pytest.approx(0.0005)
    trajectory = json.loads((logs_dir / "trajectory.json").read_text(encoding="utf-8"))
    agent_steps = [s for s in trajectory["steps"] if s["source"] == "agent"]
    assert [s.get("model_name") for s in agent_steps] == ["main-v1", "main-v1"]


def test_pick_wheel_rejects_ambiguous_candidates(tmp_path: Path) -> None:
    pytest.importorskip("harbor")
    from integrations.harbor.sake_agent import pick_wheel

    first = tmp_path / "sake-0.9.0-py3-none-any.whl"
    second = tmp_path / "sake-0.10.0-py3-none-any.whl"
    first.write_bytes(b"a")
    second.write_bytes(b"b")
    assert pick_wheel([first]) == first.resolve()
    with pytest.raises(ValueError, match="wheel_path"):
        pick_wheel([first, second])
    with pytest.raises(FileNotFoundError, match="wheel"):
        pick_wheel([])


def test_harbor_agent_rejects_unsupported_provider(tmp_path: Path) -> None:
    pytest.importorskip("harbor")
    from integrations.harbor.sake_agent import SakeInstalledAgent

    agent = SakeInstalledAgent(tmp_path, model_name="xai/grok-1")
    env = _FakeEnvironment()
    import asyncio

    with pytest.raises(ValueError, match="unsupported provider"):
        asyncio.run(agent.run("hi", env, object()))

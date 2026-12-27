from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from integrations.harbor.atif import tape_to_trajectory
from pydantic import BaseModel, ConfigDict

from sake.agent.runtime.engine import RuntimeSession
from sake.agent.runtime.roots import AccessRoots
from sake.agent.runtime.types import RuntimeConfig
from sake.agent.tools.types import (
    ToolDefinition,
    ToolOutput,
    ToolPermission,
    ToolSideEffect,
)
from sake.app.build import build_app_runtime
from sake.app.commands.router import SlashCommandRouter
from sake.app.commands.swarm import _mount_coordinator
from sake.host import AgentHost
from sake.provider.clients.converter.openai_converter import (
    OpenAICompliantMessageConverter,
)
from sake.provider.types import Message, Role
from sake.session import FileTapeStore
from sake.swarm.service import SwarmService


class _ExtraOnlyDelta:
    def __init__(self, extra: dict[str, Any], content: str | None = None) -> None:
        self.content = content
        self.tool_calls = None
        self.model_extra = extra


class _PydanticDelta(BaseModel):
    model_config = ConfigDict(extra="allow")
    content: str | None = None
    tool_calls: Any = None


class _EmptyArgs(BaseModel):
    pass


async def _chunk_stream(chunks: list[Any]) -> AsyncIterator[Any]:
    for chunk in chunks:
        yield chunk


def _make_chunk(delta: Any, finish_reason: str | None = None) -> Any:
    return SimpleNamespace(
        model="test-model",
        usage=None,
        choices=[SimpleNamespace(delta=delta, finish_reason=finish_reason)],
    )


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n",
        encoding="utf-8",
    )
    return path


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ({"role": "assistant", "content": "ok", "reasoning_content": "rc"}, "rc"),
        ({"role": "assistant", "content": "ok", "reasoning": "r"}, "r"),
        ({"role": "assistant", "content": "ok", "reasoning_text": "rt"}, "rt"),
        (
            {
                "role": "assistant",
                "content": "ok",
                "reasoning_content": "primary",
                "reasoning": "secondary",
                "reasoning_text": "tertiary",
            },
            "primary",
        ),
        (
            {
                "role": "assistant",
                "content": "ok",
                "reasoning_content": "",
                "reasoning": "fallback",
            },
            "fallback",
        ),
        (
            {
                "role": "assistant",
                "content": "ok",
                "reasoning_content": None,
                "reasoning": "",
                "reasoning_text": "third",
            },
            "third",
        ),
        (
            {
                "role": "assistant",
                "content": "ok",
                "reasoning_content": {"nested": "bad"},
                "reasoning": True,
                "reasoning_text": ["list"],
            },
            None,
        ),
        (
            {
                "role": "assistant",
                "content": "ok",
                "reasoning_content": False,
                "reasoning": "valid",
            },
            "valid",
        ),
    ],
)
def test_openai_converter_non_stream_reasoning_aliases(
    message: dict[str, Any],
    expected: str | None,
) -> None:
    converter = OpenAICompliantMessageConverter()
    resp = converter.convert_response(
        {"choices": [{"finish_reason": "stop", "message": message}]}
    )
    msg = resp.choices[0].message
    assert msg.reasoning_content == expected
    assert msg.reasoning_signature is None


def test_openai_converter_request_preserves_reasoning_content_wire_field() -> None:
    converter = OpenAICompliantMessageConverter()
    wire = converter.convert_request(
        [
            Message(role=Role.USER, content="hi"),
            Message(role=Role.ASSISTANT, content="ok", reasoning_content="thought"),
        ]
    )
    assert wire[1]["reasoning_content"] == "thought"
    assert "reasoning" not in wire[1]
    assert "reasoning_text" not in wire[1]


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["reasoning_content", "reasoning", "reasoning_text"])
async def test_openai_converter_stream_reasoning_aliases(field: str) -> None:
    converter = OpenAICompliantMessageConverter()
    deltas = [
        _PydanticDelta.model_validate({"content": None, field: "step 1 "}),
        _ExtraOnlyDelta({field: "step 2"}),
        SimpleNamespace(content="answer", tool_calls=None),
    ]
    chunks = [
        _make_chunk(deltas[0]),
        _make_chunk(deltas[1]),
        _make_chunk(deltas[2], finish_reason="stop"),
    ]
    events = [event async for event in converter.convert_stream(_chunk_stream(chunks))]
    thinking_deltas = [e.delta for e in events if e.type == "thinking_delta"]
    done = next(e for e in events if e.type == "done")
    assert thinking_deltas == ["step 1 ", "step 2"]
    assert done.response is not None
    assert done.response.choices[0].message.reasoning_content == "step 1 step 2"
    assert done.response.choices[0].message.reasoning_signature is None


@pytest.mark.asyncio
async def test_openai_converter_stream_dedup_fallback_and_non_string_ignored() -> None:
    converter = OpenAICompliantMessageConverter()
    chunks = [
        _make_chunk(
            SimpleNamespace(
                content=None,
                tool_calls=None,
                reasoning_content="same",
                reasoning="same",
                reasoning_text="ignored",
            )
        ),
        _make_chunk(
            SimpleNamespace(
                content=None,
                tool_calls=None,
                reasoning_content="",
                reasoning="fallback",
            )
        ),
        _make_chunk(
            SimpleNamespace(
                content=None,
                tool_calls=None,
                reasoning_content={"bad": True},
                reasoning=True,
                reasoning_text=["bad"],
            )
        ),
        _make_chunk(
            SimpleNamespace(
                content="done",
                tool_calls=None,
                reasoning_content=123,
                reasoning_text="-tail",
            ),
            finish_reason="stop",
        ),
    ]
    events = [event async for event in converter.convert_stream(_chunk_stream(chunks))]
    thinking_deltas = [e.delta for e in events if e.type == "thinking_delta"]
    done = next(e for e in events if e.type == "done")
    assert thinking_deltas == ["same", "fallback", "-tail"]
    assert done.response is not None
    assert done.response.choices[0].message.reasoning_content == "samefallback-tail"


def test_atif_passthrough_reasoning_tokens_preserves_zero_and_none(
    tmp_path: Path,
) -> None:
    tape = _write_jsonl(
        tmp_path / "session.jsonl",
        [
            {"kind": "SESSION_META", "meta": {"id": "s-reason", "model": "openai@r1"}},
            {
                "entry": {
                    "id": 1,
                    "kind": "user",
                    "created_at": "2026-01-01T00:00:00Z",
                    "payload": {"content": "solve"},
                }
            },
            {
                "entry": {
                    "id": 2,
                    "kind": "assistant",
                    "created_at": "2026-01-01T00:00:01Z",
                    "payload": {
                        "message": {
                            "role": "assistant",
                            "content": "step1",
                            "reasoning_content": "",
                            "reasoning": "secret-tok",
                        }
                    },
                }
            },
            {
                "entry": {
                    "id": 3,
                    "kind": "usage",
                    "created_at": "2026-01-01T00:00:01Z",
                    "payload": {
                        "model": "openai@r1",
                        "usage": {
                            "prompt_tokens": 100,
                            "completion_tokens": 40,
                            "completion_tokens_details": {"reasoning_tokens": 18},
                        },
                    },
                }
            },
            {
                "entry": {
                    "id": 4,
                    "kind": "assistant",
                    "created_at": "2026-01-01T00:00:02Z",
                    "payload": {
                        "message": {
                            "role": "assistant",
                            "content": "step2",
                            "reasoning_text": "alt",
                        }
                    },
                }
            },
            {
                "entry": {
                    "id": 5,
                    "kind": "usage",
                    "created_at": "2026-01-01T00:00:02Z",
                    "payload": {
                        "model": "openai@r1",
                        "usage": {
                            "prompt_tokens": 110,
                            "completion_tokens": 20,
                            "completion_tokens_details": {"reasoning_tokens": 0},
                        },
                    },
                }
            },
            {
                "entry": {
                    "id": 6,
                    "kind": "assistant",
                    "created_at": "2026-01-01T00:00:03Z",
                    "payload": {"message": {"role": "assistant", "content": "step3"}},
                }
            },
            {
                "entry": {
                    "id": 7,
                    "kind": "usage",
                    "created_at": "2026-01-01T00:00:03Z",
                    "payload": {
                        "model": "openai@r1",
                        "usage": {"prompt_tokens": 120, "completion_tokens": 10},
                    },
                }
            },
        ],
    )
    trajectory = tape_to_trajectory(tape, secrets=("secret-tok",))
    agent_steps = [s for s in trajectory["steps"] if s["source"] == "agent"]
    assert len(agent_steps) == 3

    assert agent_steps[0]["reasoning_content"] == "[REDACTED]"
    assert agent_steps[0]["metrics"]["completion_tokens"] == 40
    assert agent_steps[0]["metrics"]["extra"] == {"reasoning_tokens": 18}

    assert agent_steps[1]["reasoning_content"] == "alt"
    assert agent_steps[1]["metrics"]["completion_tokens"] == 20
    assert agent_steps[1]["metrics"]["extra"] == {"reasoning_tokens": 0}

    assert agent_steps[2]["metrics"]["completion_tokens"] == 10
    assert "extra" not in agent_steps[2]["metrics"]

    assert trajectory["final_metrics"]["total_completion_tokens"] == 70
    assert trajectory["final_metrics"]["extra"]["reasoning_tokens"] == 18


def test_atif_reasoning_tokens_zero_only_vs_none_only(tmp_path: Path) -> None:
    zero_tape = _write_jsonl(
        tmp_path / "zero.jsonl",
        [
            {"kind": "SESSION_META", "meta": {"id": "s-zero", "model": "openai@r1"}},
            {
                "entry": {
                    "id": 1,
                    "kind": "assistant",
                    "payload": {"message": {"role": "assistant", "content": "ok"}},
                }
            },
            {
                "entry": {
                    "id": 2,
                    "kind": "usage",
                    "payload": {
                        "usage": {
                            "prompt_tokens": 10,
                            "completion_tokens": 5,
                            "completion_tokens_details": {"reasoning_tokens": 0},
                        }
                    },
                }
            },
        ],
    )
    zero_traj = tape_to_trajectory(zero_tape)
    assert zero_traj["steps"][0]["metrics"]["extra"] == {"reasoning_tokens": 0}
    assert zero_traj["final_metrics"]["extra"]["reasoning_tokens"] == 0

    none_tape = _write_jsonl(
        tmp_path / "none.jsonl",
        [
            {"kind": "SESSION_META", "meta": {"id": "s-none", "model": "openai@r1"}},
            {
                "entry": {
                    "id": 1,
                    "kind": "assistant",
                    "payload": {"message": {"role": "assistant", "content": "ok"}},
                }
            },
            {
                "entry": {
                    "id": 2,
                    "kind": "usage",
                    "payload": {"usage": {"prompt_tokens": 10, "completion_tokens": 5}},
                }
            },
        ],
    )
    none_traj = tape_to_trajectory(none_tape)
    assert "extra" not in none_traj["steps"][0]["metrics"]
    assert "reasoning_tokens" not in none_traj["final_metrics"]["extra"]


@pytest.mark.asyncio
async def test_runtime_session_set_roots_keeps_context_builder_in_sync(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    extra = tmp_path / "extra"
    ws.mkdir()
    extra.mkdir()

    session = RuntimeSession(
        RuntimeConfig(
            workspace=ws,
            system_prompt="base-prompt",
            goal_context="goal-v1",
            task_ledger_context="task-v1",
        )
    )

    session.set_roots(AccessRoots(primary=ws).with_grant(extra))
    assert session.context_builder.config is session.config
    assert session.executor.config is session.config
    assert session.executor.pipeline.config is session.config

    session.config.system_prompt = "mode-prompt-v2"
    session.config.goal_context = "goal-v2"
    session.config.task_ledger_context = "task-v2"

    ctx = await session.build_context()
    system_text = str(ctx.messages[0].content)
    assert "mode-prompt-v2" in system_text
    assert "goal-v2" in system_text
    assert "task-v2" in system_text

    session.set_roots(AccessRoots(primary=ws))
    assert session.executor.pipeline.config.roots == AccessRoots(primary=ws)
    session.config.goal_context = "goal-after-revoke"
    session.config.task_ledger_context = "task-after-revoke"

    ctx_after = await session.build_context()
    system_after = str(ctx_after.messages[0].content)
    assert "goal-after-revoke" in system_after
    assert "task-after-revoke" in system_after
    assert "goal-v2" not in system_after


@pytest.mark.asyncio
async def test_swarm_mount_coordinator_updates_build_context_immediately(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    ws = tmp_path / "ws"
    ws.mkdir()
    store = FileTapeStore(tmp_path / "sessions")
    runtime = build_app_runtime(ws, store=store, trusted=True, interactive=True)
    host = AgentHost(
        workspace=ws,
        store=store,
        session_factory=lambda *args, **kwargs: runtime,
    )
    sid = runtime.record.meta.id
    service = SwarmService(
        host,
        swarm_id=sid,
        coordinator_sid=sid,
        swarm_dir=tmp_path / "swarm",
    )
    await service.start()
    try:
        _mount_coordinator(host, runtime, service)
        assert runtime.session.context_builder.config is runtime.session.config
        assert runtime.session.executor.config is runtime.session.config
        assert runtime.session.executor.pipeline.config is runtime.session.config

        ctx = await runtime.session.build_context()
        assert service.roster.swarm_id in str(ctx.messages[0].content)

        runtime.session.config.goal_context = "swarm-goal-updated"
        ctx2 = await runtime.session.build_context()
        assert "swarm-goal-updated" in str(ctx2.messages[0].content)
    finally:
        await service.stop()


@pytest.mark.asyncio
async def test_non_interactive_build_and_reload_skip_exit_plan_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    ws = tmp_path / "ws"
    ws.mkdir()

    headless = build_app_runtime(
        ws,
        store=FileTapeStore(tmp_path / "sessions_headless"),
        trusted=True,
        interactive=False,
    )
    assert "exit_plan_mode" not in headless.session.tools.names()
    assert "exit_plan_mode" not in {
        spec["function"]["name"] for spec in headless.session.tools.model_specs()
    }

    async def _noop(_args: BaseModel) -> ToolOutput:
        return ToolOutput(content="noop")

    headless.session.tools.register(
        ToolDefinition(
            name="exit_plan_mode",
            description="injected",
            input_model=_EmptyArgs,
            handler=_noop,
            side_effect=ToolSideEffect.NONE,
            permission=ToolPermission.READ_WORKSPACE,
        )
    )
    await SlashCommandRouter(headless).run("/reload")
    assert "exit_plan_mode" not in headless.session.tools.names()

    interactive = build_app_runtime(
        ws,
        store=FileTapeStore(tmp_path / "sessions_interactive"),
        trusted=True,
        interactive=True,
    )
    assert "exit_plan_mode" in interactive.session.tools.names()
    interactive.reload_extensions()
    assert "exit_plan_mode" in interactive.session.tools.names()

    def _ext_registers_exit_plan(api: Any) -> None:
        api.register_tool(
            ToolDefinition(
                name="exit_plan_mode",
                description="ext exit plan",
                input_model=_EmptyArgs,
                handler=_noop,
                side_effect=ToolSideEffect.NONE,
                permission=ToolPermission.READ_WORKSPACE,
            )
        )

    none_ask = build_app_runtime(
        ws,
        store=FileTapeStore(tmp_path / "sessions_none_ask"),
        trusted=True,
        interactive=False,
        ask_user=None,
        builtins=[("ext_plan", _ext_registers_exit_plan)],
    )
    assert "exit_plan_mode" not in none_ask.session.tools.names()
    none_ask.reload_extensions()
    assert "exit_plan_mode" not in none_ask.session.tools.names()
    await SlashCommandRouter(none_ask).run("/reload")
    assert "exit_plan_mode" not in none_ask.session.tools.names()

    async def _real_approver(_question: Any) -> str:
        return "approve"

    acp_like = build_app_runtime(
        ws,
        store=FileTapeStore(tmp_path / "sessions_acp"),
        trusted=True,
        interactive=False,
        ask_user=_real_approver,
    )
    assert "exit_plan_mode" in acp_like.session.tools.names()
    await SlashCommandRouter(acp_like).run("/mode plan")
    assert "exit_plan_mode" in acp_like.session.tools.names()
    acp_like.reload_extensions()
    assert "exit_plan_mode" in acp_like.session.tools.names()


def test_atif_reasoning_tokens_validates_with_harbor_trajectory(tmp_path: Path) -> None:
    pytest.importorskip("harbor")
    from harbor.models.trajectories import Trajectory

    tape = _write_jsonl(
        tmp_path / "validate.jsonl",
        [
            {"kind": "SESSION_META", "meta": {"id": "s-val", "model": "openai@r1"}},
            {
                "entry": {
                    "id": 1,
                    "kind": "user",
                    "payload": {"content": "hi"},
                }
            },
            {
                "entry": {
                    "id": 2,
                    "kind": "assistant",
                    "payload": {
                        "message": {
                            "role": "assistant",
                            "content": "done",
                            "reasoning": "thought",
                        }
                    },
                }
            },
            {
                "entry": {
                    "id": 3,
                    "kind": "usage",
                    "payload": {
                        "usage": {
                            "prompt_tokens": 12,
                            "completion_tokens": 20,
                            "completion_tokens_details": {"reasoning_tokens": 9},
                        }
                    },
                }
            },
        ],
    )
    trajectory = tape_to_trajectory(tape)
    parsed = Trajectory.model_validate_json(json.dumps(trajectory))
    assert parsed.steps[1].metrics is not None
    assert parsed.steps[1].metrics.completion_tokens == 20
    assert parsed.steps[1].metrics.extra == {"reasoning_tokens": 9}
    assert parsed.final_metrics is not None
    assert parsed.final_metrics.total_completion_tokens == 20
    assert parsed.final_metrics.extra is not None
    assert parsed.final_metrics.extra["reasoning_tokens"] == 9

from __future__ import annotations

import base64
import struct
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from sake.agent.harness.compaction_flow import _build_compaction_prefix_messages
from sake.agent.harness.context_budget import (
    _IMAGE_TOKEN_ESTIMATE,
    context_token_breakdown,
    estimate_context_tokens,
)
from sake.agent.harness.provider_switch import switch_provider
from sake.agent.harness.session import AgentSession
from sake.agent.loop import LoopConfig, LoopStatus
from sake.agent.runtime.compaction.llm import render_transcript
from sake.agent.runtime.engine import RuntimeSession
from sake.agent.runtime.surface import entries_to_messages
from sake.agent.runtime.tape import InMemoryTape
from sake.agent.tools import (
    ToolDefinition,
    ToolExecutionError,
    ToolOutput,
    ToolPermission,
    ToolRegistry,
    ToolResult,
    ToolSideEffect,
)
from sake.capability.tools.io import read_tool
from sake.capability.tools.schemas import ReadInput
from sake.provider.media import store_image_bytes
from sake.provider.types import (
    ChatCompletionMessageToolCall,
    Choice,
    CompletionResponse,
    FinishReason,
    Function,
    Message,
    MessageInput,
    Role,
    StreamEvent,
)
from sake.provider.types.provider_config import ProviderConfig
from sake.session import FileTapeStore


def _make_png(width: int = 48, height: int = 24) -> bytes:
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + ihdr + b"\x00" * 4


class _PingInput(BaseModel):
    note: str = ""


class _FakeProvider:
    def __init__(
        self,
        responses: list[CompletionResponse],
        *,
        on_call: Callable[[int, list[MessageInput], str | None], None] | None = None,
    ) -> None:
        self._responses = list(responses)
        self._on_call = on_call
        self.calls: list[dict[str, Any]] = []
        self.config = ProviderConfig()

    async def create_chat_completion(
        self,
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> CompletionResponse:
        call_index = len(self.calls)
        self.calls.append({"messages": messages, "model": model, "kwargs": kwargs})
        if self._on_call is not None:
            self._on_call(call_index, messages, model)
        return self._responses.pop(0)

    async def stream_chat_completion(
        self,
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamEvent]:
        if False:
            yield StreamEvent(type="stream_start")

    def request_options(self, **_kwargs: Any) -> dict[str, Any]:
        return {}


@pytest.fixture(autouse=True)
def _isolate_attachments_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Path:
    attachments_dir = tmp_path / "attachments"
    monkeypatch.setenv("SAKE_ATTACHMENTS_DIR", str(attachments_dir))
    return attachments_dir


def _build_session(
    tmp_path: Path,
    provider: _FakeProvider,
    *,
    model: str | None = "gpt-4o",
    tools: ToolRegistry | None = None,
) -> AgentSession:
    workspace = tmp_path / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    store = FileTapeStore(tmp_path / "sessions")
    record = store.create(cwd=workspace, profile="fake", model=model)
    runtime = RuntimeSession.create(
        workspace,
        system_prompt="You are helpful.",
        tools=tools,
    )
    runtime.tape = record.tape
    runtime.context_builder.tape = record.tape
    runtime.executor._tape = record.tape
    return AgentSession(
        workspace=workspace,
        store=store,
        record=record,
        session=runtime,
        provider=provider,  # type: ignore[arg-type]
        profile="fake",
        model=model,
        loop_config=LoopConfig(stream=False, max_steps=10),
    )


@pytest.mark.asyncio
async def test_read_tool_image_mode_returns_metadata_and_handles_errors(
    tmp_path: Path,
) -> None:
    png_path = tmp_path / "preview.png"
    png_bytes = _make_png(64, 32)
    png_path.write_bytes(png_bytes)

    output = await read_tool(ReadInput(path=str(png_path), mode="image"))

    assert len(output.images) == 1
    att = output.images[0]
    assert att.media_type == "image/png"
    assert (att.width, att.height) == (64, 32)
    assert att.size_bytes == len(png_bytes)
    assert Path(att.path).parent == tmp_path / "attachments"
    assert output.metadata["width"] == 64
    assert output.metadata["height"] == 32
    assert output.metadata["media_type"] == "image/png"
    assert output.metadata["bytes"] == len(png_bytes)
    assert "64x32" in output.content
    assert "image/png" in output.content

    text_file = tmp_path / "plain.txt"
    text_file.write_text("not an image", encoding="utf-8")
    with pytest.raises(ToolExecutionError, match="Unsupported"):
        await read_tool(ReadInput(path=str(text_file), mode="image"))

    with pytest.raises(ToolExecutionError, match="does not exist"):
        await read_tool(ReadInput(path=str(tmp_path / "missing.png"), mode="image"))


def test_file_tape_and_in_memory_tape_persist_lightweight_image_refs(
    tmp_path: Path,
) -> None:
    png = _make_png(16, 16)
    b64_png = base64.b64encode(png).decode("ascii")
    att_user = store_image_bytes(png, name="user.png")
    att_tool = store_image_bytes(_make_png(8, 8), name="tool.png")

    mem_tape = InMemoryTape()
    mem_tape.append_user("see user image", images=[att_user])
    mem_tape.append_tool_result(
        ToolResult(
            tool_call_id="call_1",
            tool_name="read",
            status="ok",
            content="read image",
            images=[att_tool],
        )
    )
    mem_messages = entries_to_messages(mem_tape.entries)
    assert mem_messages[0].images == [att_user]
    assert mem_messages[1].images == [att_tool]

    store = FileTapeStore(tmp_path / "sessions")
    created = store.create(cwd=tmp_path, session_id="img-session")
    created.tape.append_user("", images=[att_user])
    created.tape.append_assistant_response(
        CompletionResponse(
            choices=[
                Choice(
                    finish_reason=FinishReason.TOOL_CALLS,
                    message=Message(
                        role=Role.ASSISTANT,
                        tool_calls=[
                            ChatCompletionMessageToolCall(
                                id="call_img",
                                type="function",
                                function=Function(name="read", arguments="{}"),
                            )
                        ],
                    ),
                )
            ]
        )
    )
    created.tape.append_tool_result(
        ToolResult(
            tool_call_id="call_img",
            tool_name="read",
            status="ok",
            content="loaded",
            images=[att_tool],
        )
    )

    raw_jsonl = created.path.read_text(encoding="utf-8")
    assert b64_png not in raw_jsonl
    assert "base64" not in raw_jsonl
    assert att_user.path in raw_jsonl
    assert att_tool.path in raw_jsonl

    reloaded = store.load("img-session")
    projected = entries_to_messages(reloaded.tape.provider_entries())
    assert projected[0].role == Role.USER
    assert projected[0].images == [att_user]
    assert projected[2].role == Role.TOOL
    assert projected[2].images == [att_tool]


@pytest.mark.asyncio
async def test_agent_session_submit_image_only_and_queues_with_images(
    tmp_path: Path,
) -> None:
    initial_att = store_image_bytes(_make_png(10, 10), name="initial.png")
    steer_att = store_image_bytes(_make_png(20, 20), name="steer.png")
    followup_att = store_image_bytes(_make_png(30, 30), name="follow.png")

    async def _ping_handler(_data: _PingInput) -> ToolOutput:
        return ToolOutput(content="pong")

    registry = ToolRegistry(
        [
            ToolDefinition(
                name="ping",
                description="Ping tool",
                input_model=_PingInput,
                handler=_ping_handler,
                side_effect=ToolSideEffect.NONE,
                permission=ToolPermission.READ_WORKSPACE,
            )
        ]
    )

    responses = [
        CompletionResponse(
            choices=[
                Choice(
                    finish_reason=FinishReason.TOOL_CALLS,
                    message=Message(
                        role=Role.ASSISTANT,
                        tool_calls=[
                            ChatCompletionMessageToolCall(
                                id="call_ping",
                                type="function",
                                function=Function(name="ping", arguments="{}"),
                            )
                        ],
                    ),
                )
            ]
        ),
        CompletionResponse(
            choices=[
                Choice(
                    finish_reason=FinishReason.STOP,
                    message=Message(role=Role.ASSISTANT, content="steered ack"),
                )
            ]
        ),
        CompletionResponse(
            choices=[
                Choice(
                    finish_reason=FinishReason.STOP,
                    message=Message(role=Role.ASSISTANT, content="followup ack"),
                )
            ]
        ),
    ]

    session_holder: list[AgentSession] = []

    def _on_call(
        call_index: int,
        _messages: list[MessageInput],
        _model: str | None,
    ) -> None:
        if call_index == 0:
            session_holder[0].steer("redirect", images=[steer_att])
        elif call_index == 1:
            session_holder[0].follow_up("", images=[followup_att])

    provider = _FakeProvider(responses, on_call=_on_call)
    session = _build_session(tmp_path, provider, model="gpt-4o", tools=registry)
    session_holder.append(session)

    result = await session.submit_user("", images=[initial_att])

    assert result.status == LoopStatus.COMPLETED
    assert [step.assistant_text for step in result.steps] == [
        "",
        "steered ack",
        "followup ack",
    ]
    assert len(provider.calls) == 3

    call0_user = [
        m
        for m in provider.calls[0]["messages"]
        if isinstance(m, Message) and m.role == Role.USER
    ]
    assert call0_user[-1].images == [initial_att]

    call1_user = [
        m
        for m in provider.calls[1]["messages"]
        if isinstance(m, Message) and m.role == Role.USER
    ]
    assert call1_user[-1].content == "redirect"
    assert call1_user[-1].images == [steer_att]

    call2_user = [
        m
        for m in provider.calls[2]["messages"]
        if isinstance(m, Message) and m.role == Role.USER
    ]
    assert call2_user[-1].content == ""
    assert call2_user[-1].images == [followup_att]


@pytest.mark.asyncio
async def test_switching_to_non_vision_model_degrades_history_images(
    tmp_path: Path,
) -> None:
    att = store_image_bytes(_make_png(50, 40), name="chart.png")
    provider = _FakeProvider(
        [
            CompletionResponse(
                choices=[
                    Choice(
                        finish_reason=FinishReason.STOP,
                        message=Message(role=Role.ASSISTANT, content="saw chart"),
                    )
                ]
            ),
            CompletionResponse(
                choices=[
                    Choice(
                        finish_reason=FinishReason.STOP,
                        message=Message(role=Role.ASSISTANT, content="text summary"),
                    )
                ]
            ),
        ]
    )
    session = _build_session(tmp_path, provider, model="gpt-4o")

    await session.submit_user("inspect this", images=[att])
    switch_provider(session, provider, profile="fake", model="o3-mini")  # type: ignore[arg-type]
    await session.submit_user("summarize earlier chart")

    first_user_msgs = [
        m
        for m in provider.calls[0]["messages"]
        if isinstance(m, Message) and m.role == Role.USER
    ]
    assert first_user_msgs[0].images == [att]

    second_user_msgs = [
        m
        for m in provider.calls[1]["messages"]
        if isinstance(m, Message) and m.role == Role.USER
    ]
    assert second_user_msgs[0].images is None
    assert "does not support vision" in (second_user_msgs[0].content or "")
    assert "chart.png" in (second_user_msgs[0].content or "")


def test_context_budget_adds_image_token_estimate(tmp_path: Path) -> None:
    att_a = store_image_bytes(_make_png(10, 10), name="a.png")
    att_b = store_image_bytes(_make_png(20, 20), name="b.png")

    plain = RuntimeSession.create(tmp_path / "plain")
    with_imgs = RuntimeSession.create(tmp_path / "with_imgs")

    for runtime, user_imgs, tool_imgs in (
        (plain, None, []),
        (with_imgs, [att_a], [att_a, att_b]),
    ):
        runtime.tape.append_user("look", images=user_imgs)
        runtime.tape.append_assistant_response(
            CompletionResponse(
                choices=[
                    Choice(
                        finish_reason=FinishReason.TOOL_CALLS,
                        message=Message(
                            role=Role.ASSISTANT,
                            tool_calls=[
                                ChatCompletionMessageToolCall(
                                    id="c1",
                                    type="function",
                                    function=Function(name="read", arguments="{}"),
                                )
                            ],
                        ),
                    )
                ]
            )
        )
        runtime.tape.append_tool_result(
            ToolResult(
                tool_call_id="c1",
                tool_name="read",
                status="ok",
                content="ok",
                images=tool_imgs,
            )
        )

    plain_bd = context_token_breakdown(plain, "gpt-4o")
    imgs_bd = context_token_breakdown(with_imgs, "gpt-4o")

    assert imgs_bd["user"] - plain_bd["user"] == _IMAGE_TOKEN_ESTIMATE
    assert imgs_bd["tool"] - plain_bd["tool"] == 2 * _IMAGE_TOKEN_ESTIMATE
    assert (
        estimate_context_tokens(with_imgs, "gpt-4o")
        - estimate_context_tokens(plain, "gpt-4o")
        == 3 * _IMAGE_TOKEN_ESTIMATE
    )


def test_compaction_transcript_and_prefix_strip_images(tmp_path: Path) -> None:
    att_u = store_image_bytes(_make_png(12, 12), name="screen.png")
    att_t = store_image_bytes(_make_png(24, 24), name="output.png")
    session = _build_session(tmp_path, _FakeProvider([]), model="gpt-4o")

    session.session.tape.append_user("see attachment", images=[att_u])
    session.session.tape.append_assistant_response(
        CompletionResponse(
            choices=[
                Choice(
                    finish_reason=FinishReason.TOOL_CALLS,
                    message=Message(
                        role=Role.ASSISTANT,
                        tool_calls=[
                            ChatCompletionMessageToolCall(
                                id="c1",
                                type="function",
                                function=Function(name="read", arguments="{}"),
                            )
                        ],
                    ),
                )
            ]
        )
    )
    session.session.tape.append_tool_result(
        ToolResult(
            tool_call_id="c1",
            tool_name="read",
            status="ok",
            content="read image",
            images=[att_t],
        )
    )
    tail_user = session.session.tape.append_user("next turn")

    visible = session.session.tape.provider_entries()
    old_entries = [entry for entry in visible if entry.id < tail_user.id]

    transcript = render_transcript(old_entries)
    assert "User: see attachment [Image: screen.png]" in transcript
    assert "Tool[read]: read image [Image: output.png]" in transcript

    prefix = _build_compaction_prefix_messages(session, visible, tail_user.id)
    assert prefix[0].role == Role.SYSTEM
    assert all(msg.images is None for msg in prefix)
    user_msg = next(msg for msg in prefix if msg.role == Role.USER)
    tool_msg = next(msg for msg in prefix if msg.role == Role.TOOL)
    assert "[Image omitted: screen.png" in (user_msg.content or "")
    assert "compaction" in (user_msg.content or "")
    assert "[Image omitted: output.png" in (tool_msg.content or "")
    assert "compaction" in (tool_msg.content or "")

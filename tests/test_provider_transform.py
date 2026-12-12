"""Cross-provider transform_messages and protocol-hardening tests."""

from __future__ import annotations

import copy
import re
from types import SimpleNamespace
from typing import Any

import pytest

from sake.provider.clients.anthropic import AnthropicProvider
from sake.provider.clients.converter.anthropic_converter import AnthropicConverter
from sake.provider.clients.converter.google_converter import GoogleConverter
from sake.provider.clients.converter.openai_converter import (
    OpenAICompliantMessageConverter,
)
from sake.provider.clients.converter.openai_responses_converter import (
    OpenAIResponsesConverter,
)
from sake.provider.clients.converter.transform import (
    EMPTY_USER_FALLBACK_CONTENT,
    SYNTHETIC_TOOL_RESULT_CONTENT,
    TransformPolicy,
    extract_system_prompt,
    transform_messages,
)
from sake.provider.clients.openai_responses import OpenAIResponsesProvider
from sake.provider.types.enums import Role
from sake.provider.types.message import (
    ChatCompletionMessageToolCall,
    Function,
    Message,
    ReasoningBlock,
)
from sake.provider.types.provider_config import ProviderConfig

ANTHROPIC_TOOL_ID_RE = re.compile(r"[a-zA-Z0-9_-]{1,64}")


def _tool_call(
    call_id: str, name: str = "read_file", arguments: str = "{}"
) -> ChatCompletionMessageToolCall:
    return ChatCompletionMessageToolCall(
        id=call_id,
        type="function",
        function=Function(name=name, arguments=arguments),
    )


def _assert_valid_anthropic_wire(converted: list[dict[str, Any]]) -> None:
    prev_role: str | None = None
    for msg in converted:
        role = msg["role"]
        content = msg["content"]
        assert role in (Role.USER, Role.ASSISTANT)
        assert role != prev_role, f"consecutive {role} messages were not merged"
        prev_role = role

        assert content is not None
        assert content != ""
        assert content != []
        if isinstance(content, str):
            assert content.strip()
        if isinstance(content, list):
            seen_non_thinking = False
            for block in content:
                block_type = block["type"]
                if block_type in ("thinking", "redacted_thinking"):
                    assert not seen_non_thinking, (
                        "thinking block must precede non-thinking blocks"
                    )
                else:
                    seen_non_thinking = True
                if block_type == "text":
                    assert block["text"].strip()
                elif block_type == "tool_use":
                    assert ANTHROPIC_TOOL_ID_RE.fullmatch(block["id"])
                elif block_type == "tool_result":
                    assert ANTHROPIC_TOOL_ID_RE.fullmatch(block["tool_use_id"])
                    assert isinstance(block["content"], str)


@pytest.mark.parametrize("include_thinking", [False, True])
def test_anthropic_production_crash_empty_and_unsigned_assistant_never_emits_none(
    include_thinking: bool,
) -> None:
    converter = AnthropicConverter()
    messages = [
        Message(role=Role.USER, content="Start"),
        Message(
            role=Role.ASSISTANT,
            content=None,
            reasoning_content="Local Qwen unsigned thinking only",
        ),
        Message(role=Role.ASSISTANT, content=None),
        Message(role=Role.ASSISTANT, content=""),
        Message(
            role=Role.ASSISTANT,
            content=None,
            reasoning_blocks=[ReasoningBlock(thinking="unsigned", signature=None)],
        ),
        Message(role=Role.USER, content="Continue please"),
    ]

    _, converted = converter.convert_request(
        messages, include_thinking=include_thinking
    )

    _assert_valid_anthropic_wire(converted)
    assert len(converted) == 1
    assert converted[0]["role"] == Role.USER
    assert converted[0]["content"] == [
        {"type": "text", "text": "Start"},
        {"type": "text", "text": "Continue please"},
    ]


def test_anthropic_assistant_with_refusal_degrades_to_refusal_text() -> None:
    converter = AnthropicConverter()
    messages = [
        Message(role=Role.USER, content="Do something disallowed"),
        Message(role=Role.ASSISTANT, content=None, refusal="I cannot comply."),
    ]

    _, converted = converter.convert_request(messages)

    _assert_valid_anthropic_wire(converted)
    assert converted == [
        {"role": Role.USER, "content": "Do something disallowed"},
        {"role": Role.ASSISTANT, "content": "I cannot comply."},
    ]


def test_empty_user_messages_are_skipped_or_replaced_with_safe_fallback() -> None:
    converter = AnthropicConverter()

    _, with_real = converter.convert_request(
        [
            Message(role=Role.USER, content=""),
            Message(role=Role.USER, content=None),
            Message(role=Role.USER, content="Real prompt"),
        ]
    )
    _assert_valid_anthropic_wire(with_real)
    assert with_real == [{"role": Role.USER, "content": "Real prompt"}]

    _, sole_empty = converter.convert_request([Message(role=Role.USER, content="")])
    _assert_valid_anthropic_wire(sole_empty)
    assert sole_empty == [{"role": Role.USER, "content": EMPTY_USER_FALLBACK_CONTENT}]


def test_parallel_tool_results_and_system_reminder_merge_for_anthropic_and_google() -> (
    None
):
    messages = [
        Message(role=Role.USER, content="Inspect three files"),
        Message(
            role=Role.ASSISTANT,
            content="Checking all three.",
            tool_calls=[
                _tool_call("call_1", "read_file", '{"path": "a.py"}'),
                _tool_call("call_2", "read_file", '{"path": "b.py"}'),
                _tool_call("call_3", "read_file", '{"path": "c.py"}'),
            ],
        ),
        Message(role=Role.TOOL, tool_call_id="call_1", content="alpha"),
        Message(role=Role.TOOL, tool_call_id="call_2", content="beta"),
        Message(role=Role.TOOL, tool_call_id="call_3", content="gamma"),
        Message(
            role=Role.USER, content="<system-reminder>Stay concise.</system-reminder>"
        ),
    ]

    _, anthropic_msgs = AnthropicConverter().convert_request(messages)
    _assert_valid_anthropic_wire(anthropic_msgs)
    assert len(anthropic_msgs) == 3
    assert anthropic_msgs[2]["role"] == Role.USER
    assert anthropic_msgs[2]["content"] == [
        {"type": "tool_result", "tool_use_id": "call_1", "content": "alpha"},
        {"type": "tool_result", "tool_use_id": "call_2", "content": "beta"},
        {"type": "tool_result", "tool_use_id": "call_3", "content": "gamma"},
        {"type": "text", "text": "<system-reminder>Stay concise.</system-reminder>"},
    ]

    _, google_contents = GoogleConverter().convert_request(messages)
    assert len(google_contents) == 3
    assert google_contents[0].role == "user"
    assert google_contents[1].role == "model"
    assert google_contents[2].role == "user"
    parts = google_contents[2].parts
    assert parts is not None
    assert len(parts) == 4
    assert [p.function_response.name for p in parts[:3]] == [
        "read_file",
        "read_file",
        "read_file",
    ]
    assert [dict(p.function_response.response) for p in parts[:3]] == [
        {"result": "alpha"},
        {"result": "beta"},
        {"result": "gamma"},
    ]
    assert parts[3].text == "<system-reminder>Stay concise.</system-reminder>"


def test_openai_responses_tool_ids_normalized_deterministically_for_anthropic() -> None:
    long_id = "fc_" + "x" * 70 + "|call:123.long/id"
    weird_id = "fc_abc|call:123.long/id"
    empty_id = ""
    messages = [
        Message(role=Role.USER, content="Run tools"),
        Message(
            role=Role.ASSISTANT,
            content=None,
            tool_calls=[
                _tool_call(weird_id, "search", '{"q": "1"}'),
                _tool_call(long_id, "search", '{"q": "2"}'),
                _tool_call(empty_id, "search", '{"q": "3"}'),
            ],
        ),
        Message(role=Role.TOOL, tool_call_id=weird_id, content="r1"),
        Message(role=Role.TOOL, tool_call_id=long_id, content="r2"),
        Message(role=Role.TOOL, tool_call_id=empty_id, content="r3"),
    ]

    converter = AnthropicConverter()
    _, first = converter.convert_request(messages)
    _, second = converter.convert_request(messages)

    assert first == second
    _assert_valid_anthropic_wire(first)

    tool_use_ids = [b["id"] for b in first[1]["content"] if b["type"] == "tool_use"]
    tool_result_ids = [
        b["tool_use_id"] for b in first[2]["content"] if b["type"] == "tool_result"
    ]
    assert tool_use_ids == tool_result_ids
    assert len(set(tool_use_ids)) == 3
    for tid in tool_use_ids:
        assert ANTHROPIC_TOOL_ID_RE.fullmatch(tid)


def test_tool_id_normalizer_avoids_collision_with_existing_valid_id() -> None:
    raw_invalid = "call:1"
    policy = TransformPolicy(
        protocol="anthropic",
        normalize_tool_ids=True,
        repair_tool_pairing=False,
    )
    first_pass = transform_messages(
        [
            Message(role=Role.ASSISTANT, tool_calls=[_tool_call(raw_invalid)]),
            Message(role=Role.TOOL, tool_call_id=raw_invalid, content="ok"),
        ],
        policy,
    )
    predicted_id = first_pass[0].tool_calls[0].id
    assert ANTHROPIC_TOOL_ID_RE.fullmatch(predicted_id)

    with_collision = transform_messages(
        [
            Message(
                role=Role.ASSISTANT,
                tool_calls=[_tool_call(predicted_id), _tool_call(raw_invalid)],
            ),
            Message(role=Role.TOOL, tool_call_id=predicted_id, content="existing"),
            Message(role=Role.TOOL, tool_call_id=raw_invalid, content="sanitized"),
        ],
        policy,
    )
    ids = [tc.id for tc in with_collision[0].tool_calls]
    assert ids[0] == predicted_id
    assert ids[1] != predicted_id
    assert ANTHROPIC_TOOL_ID_RE.fullmatch(ids[1])
    assert with_collision[1].tool_call_id == ids[0]
    assert with_collision[2].tool_call_id == ids[1]


def test_anthropic_signed_thinking_stripped_when_switching_to_openai_chat() -> None:
    msg = Message(
        role=Role.ASSISTANT,
        content="Here is the answer.",
        reasoning_content="Deep chain of thought.",
        reasoning_signature="sig_anthropic_123",
        redacted_reasoning="opaque_blob",
        reasoning_blocks=[
            ReasoningBlock(
                thinking="Deep chain of thought.", signature="sig_anthropic_123"
            ),
            ReasoningBlock(redacted_data="opaque_blob"),
        ],
    )

    converted = OpenAICompliantMessageConverter().convert_request([msg])

    assert len(converted) == 1
    wire = converted[0]
    assert wire["role"] == "assistant"
    assert wire["content"] == "Here is the answer."
    assert wire["reasoning_content"] == "Deep chain of thought."
    assert "reasoning_signature" not in wire
    assert "redacted_reasoning" not in wire
    assert "reasoning_blocks" not in wire


def test_transform_can_drop_reasoning_content_when_policy_disables_it() -> None:
    msg = Message(
        role=Role.ASSISTANT,
        content="Answer",
        reasoning_content="Scratchpad",
    )
    transformed = transform_messages(
        [msg],
        TransformPolicy(
            protocol="openai_chat",
            preserve_reasoning_content=False,
        ),
    )
    assert transformed[0].reasoning_content is None


def test_orphan_tool_calls_synthesize_results_across_all_four_protocols() -> None:
    messages = [
        Message(role=Role.USER, content="Run command"),
        Message(
            role=Role.ASSISTANT,
            content=None,
            tool_calls=[
                _tool_call("call_1", "shell", '{"cmd": "ls"}'),
                _tool_call("call_2", "shell", '{"cmd": "pwd"}'),
            ],
        ),
        Message(role=Role.USER, content="Actually stop and summarize"),
    ]

    _, anthropic_msgs = AnthropicConverter().convert_request(messages)
    _assert_valid_anthropic_wire(anthropic_msgs)
    assert len(anthropic_msgs) == 3
    assert anthropic_msgs[2]["role"] == Role.USER
    assert anthropic_msgs[2]["content"] == [
        {
            "type": "tool_result",
            "tool_use_id": "call_1",
            "content": SYNTHETIC_TOOL_RESULT_CONTENT,
        },
        {
            "type": "tool_result",
            "tool_use_id": "call_2",
            "content": SYNTHETIC_TOOL_RESULT_CONTENT,
        },
        {"type": "text", "text": "Actually stop and summarize"},
    ]

    openai_msgs = OpenAICompliantMessageConverter().convert_request(messages)
    assert [m["role"] for m in openai_msgs] == [
        "user",
        "assistant",
        "tool",
        "tool",
        "user",
    ]
    assert openai_msgs[2] == {
        "role": "tool",
        "tool_call_id": "call_1",
        "content": SYNTHETIC_TOOL_RESULT_CONTENT,
    }
    assert openai_msgs[3] == {
        "role": "tool",
        "tool_call_id": "call_2",
        "content": SYNTHETIC_TOOL_RESULT_CONTENT,
    }

    _, responses_items = OpenAIResponsesConverter().convert_request(messages)
    assert [item.get("type", item.get("role")) for item in responses_items] == [
        "user",
        "function_call",
        "function_call",
        "function_call_output",
        "function_call_output",
        "user",
    ]
    assert responses_items[3]["call_id"] == "call_1"
    assert responses_items[3]["output"] == SYNTHETIC_TOOL_RESULT_CONTENT
    assert responses_items[4]["call_id"] == "call_2"

    _, google_contents = GoogleConverter().convert_request(messages)
    assert len(google_contents) == 3
    assert google_contents[2].role == "user"
    parts = google_contents[2].parts
    assert parts is not None
    assert len(parts) == 3
    assert parts[0].function_response.name == "shell"
    assert parts[1].function_response.name == "shell"
    assert parts[2].text == "Actually stop and summarize"


def test_orphan_duplicate_and_partial_tool_results_are_repaired() -> None:
    messages = [
        Message(role=Role.TOOL, tool_call_id="stale_0", content="leading orphan"),
        Message(role=Role.USER, content="Hello"),
        Message(role=Role.TOOL, tool_call_id="stale_1", content="after user orphan"),
        Message(
            role=Role.ASSISTANT,
            content=None,
            tool_calls=[
                _tool_call("call_1", "read_file", "{}"),
                _tool_call("call_2", "read_file", "{}"),
            ],
        ),
        Message(role=Role.TOOL, tool_call_id=None, content="missing id"),
        Message(role=Role.TOOL, tool_call_id="call_1", content="first result"),
        Message(role=Role.TOOL, tool_call_id="call_1", content="duplicate result"),
        Message(role=Role.TOOL, tool_call_id="unknown_99", content="mismatched"),
    ]

    transformed = transform_messages(
        messages,
        TransformPolicy(protocol="openai_chat", repair_tool_pairing=True),
    )

    assert [(m.role, m.tool_call_id, m.content) for m in transformed] == [
        (Role.USER, None, "Hello"),
        (Role.ASSISTANT, None, None),
        (Role.TOOL, "call_1", "first result"),
        (Role.TOOL, "call_2", SYNTHETIC_TOOL_RESULT_CONTENT),
    ]


def test_tool_result_with_none_content_serializes_as_empty_string() -> None:
    messages = [
        Message(role=Role.USER, content="Run"),
        Message(
            role=Role.ASSISTANT,
            content=None,
            tool_calls=[_tool_call("call_1", "noop", "{}")],
        ),
        Message(role=Role.TOOL, tool_call_id="call_1", content=None),
    ]

    _, anthropic_msgs = AnthropicConverter().convert_request(messages)
    _assert_valid_anthropic_wire(anthropic_msgs)
    assert anthropic_msgs[2]["content"] == [
        {"type": "tool_result", "tool_use_id": "call_1", "content": ""}
    ]

    openai_msgs = OpenAICompliantMessageConverter().convert_request(messages)
    assert openai_msgs[2] == {
        "role": "tool",
        "tool_call_id": "call_1",
        "content": "",
    }

    _, responses_items = OpenAIResponsesConverter().convert_request(messages)
    assert responses_items[2] == {
        "type": "function_call_output",
        "call_id": "call_1",
        "output": "",
    }

    _, google_contents = GoogleConverter().convert_request(messages)
    assert dict(google_contents[2].parts[0].function_response.response) == {}


def test_multiple_system_messages_concatenated_across_providers() -> None:
    messages = [
        Message(role=Role.SYSTEM, content="Rule 1"),
        Message(role=Role.SYSTEM, content=""),
        Message(role=Role.SYSTEM, content=None),
        Message(role=Role.SYSTEM, content="Rule 2"),
        Message(role=Role.USER, content="Hi"),
    ]

    assert extract_system_prompt(messages) == "Rule 1\n\nRule 2"

    anthropic_sys, _ = AnthropicConverter().convert_request(messages)
    google_sys, _ = GoogleConverter().convert_request(messages)
    responses_sys, _ = OpenAIResponsesConverter().convert_request(messages)

    assert anthropic_sys == "Rule 1\n\nRule 2"
    assert google_sys == "Rule 1\n\nRule 2"
    assert responses_sys == "Rule 1\n\nRule 2"


def test_anthropic_cache_breakpoint_never_wraps_empty_text_or_thinking_blocks() -> None:
    provider = AnthropicProvider(
        ProviderConfig(
            provider="anthropic", api_key="test-key", model="claude-sonnet-4-6"
        )
    )

    empty_str = [{"role": "user", "content": ""}]
    assert provider._mark_message_cache_breakpoint(empty_str) == empty_str

    trailing_thinking = [
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "step 1", "signature": "sig_1"},
                {"type": "text", "text": "visible answer"},
                {"type": "redacted_thinking", "data": "opaque"},
            ],
        }
    ]
    marked = provider._mark_message_cache_breakpoint(trailing_thinking)
    assert "cache_control" not in marked[0]["content"][0]
    assert marked[0]["content"][1]["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in marked[0]["content"][2]
    assert "cache_control" not in trailing_thinking[0]["content"][1]

    trailing_empty_text = [
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": "ok"},
                {"type": "text", "text": ""},
            ],
        }
    ]
    marked_tool = provider._mark_message_cache_breakpoint(trailing_empty_text)
    assert marked_tool[0]["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in marked_tool[0]["content"][1]

    only_thinking = [
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "step 1", "signature": "sig_1"},
                {"type": "redacted_thinking", "data": "opaque"},
            ],
        }
    ]
    assert provider._mark_message_cache_breakpoint(only_thinking) == only_thinking
    assert provider._mark_message_cache_breakpoint([]) == []


def test_transform_and_converters_never_mutate_input_messages() -> None:
    original = [
        Message(role=Role.SYSTEM, content="Sys"),
        Message(role=Role.USER, content="Go"),
        Message(
            role=Role.ASSISTANT,
            content="Running",
            reasoning_content="Thinking",
            reasoning_signature="sig_1",
            redacted_reasoning="opaque",
            reasoning_blocks=[
                ReasoningBlock(thinking="Thinking", signature="sig_1"),
                ReasoningBlock(redacted_data="opaque"),
            ],
            tool_calls=[_tool_call("fc_1|bad:id", "search", '{"q": "hi"}')],
        ),
        Message(role=Role.TOOL, tool_call_id="fc_1|bad:id", content=None),
        Message(role=Role.ASSISTANT, content=None, reasoning_content="unsigned"),
        Message(role=Role.USER, content="Done"),
    ]
    snapshot = copy.deepcopy(original)

    AnthropicConverter().convert_request(original, include_thinking=True)
    AnthropicConverter().convert_request(original, include_thinking=False)
    OpenAICompliantMessageConverter().convert_request(original)
    OpenAIResponsesConverter().convert_request(original)
    GoogleConverter().convert_request(original)

    assert original == snapshot


def test_parallel_tool_results_preserve_declared_order_on_partial_and_reordered() -> (
    None
):
    partial_messages = [
        Message(role=Role.USER, content="Read both files"),
        Message(
            role=Role.ASSISTANT,
            content=None,
            tool_calls=[
                _tool_call("a", "read", '{"path": "a.py"}'),
                _tool_call("b", "read", '{"path": "b.py"}'),
            ],
        ),
        Message(role=Role.TOOL, tool_call_id="b", content="B"),
    ]

    _, google_partial = GoogleConverter().convert_request(partial_messages)
    partial_parts = google_partial[2].parts
    assert partial_parts is not None
    assert [p.function_response.name for p in partial_parts] == ["read", "read"]
    assert [dict(p.function_response.response) for p in partial_parts] == [
        {"result": SYNTHETIC_TOOL_RESULT_CONTENT},
        {"result": "B"},
    ]

    reordered_messages = [
        Message(role=Role.USER, content="Read both files"),
        Message(
            role=Role.ASSISTANT,
            content=None,
            tool_calls=[
                _tool_call("a", "read", '{"path": "a.py"}'),
                _tool_call("b", "read", '{"path": "b.py"}'),
            ],
        ),
        Message(role=Role.TOOL, tool_call_id="b", content="B"),
        Message(role=Role.TOOL, tool_call_id="a", content="A"),
    ]

    _, anthropic_reordered = AnthropicConverter().convert_request(reordered_messages)
    _assert_valid_anthropic_wire(anthropic_reordered)
    assert anthropic_reordered[2]["content"] == [
        {"type": "tool_result", "tool_use_id": "a", "content": "A"},
        {"type": "tool_result", "tool_use_id": "b", "content": "B"},
    ]

    _, google_reordered = GoogleConverter().convert_request(reordered_messages)
    reordered_parts = google_reordered[2].parts
    assert reordered_parts is not None
    assert [dict(p.function_response.response) for p in reordered_parts] == [
        {"result": "A"},
        {"result": "B"},
    ]


def test_interleaved_system_and_user_reminders_do_not_drop_real_tool_results() -> None:
    with_system = [
        Message(role=Role.USER, content="go"),
        Message(
            role=Role.ASSISTANT,
            content=None,
            tool_calls=[_tool_call("a", "lookup", "{}")],
        ),
        Message(role=Role.SYSTEM, content="rule"),
        Message(role=Role.TOOL, tool_call_id="a", content="actual"),
    ]

    anthropic_sys, anthropic_msgs = AnthropicConverter().convert_request(with_system)
    _assert_valid_anthropic_wire(anthropic_msgs)
    assert anthropic_sys == "rule"
    assert anthropic_msgs[2]["content"] == [
        {"type": "tool_result", "tool_use_id": "a", "content": "actual"}
    ]

    google_sys, google_contents = GoogleConverter().convert_request(with_system)
    assert google_sys == "rule"
    assert dict(google_contents[2].parts[0].function_response.response) == {
        "result": "actual"
    }

    openai_msgs = OpenAICompliantMessageConverter().convert_request(with_system)
    assert [m["role"] for m in openai_msgs] == ["user", "assistant", "tool", "system"]
    assert openai_msgs[2]["content"] == "actual"

    with_reminder = [
        Message(role=Role.USER, content="go"),
        Message(
            role=Role.ASSISTANT,
            content=None,
            tool_calls=[_tool_call("a", "lookup", "{}")],
        ),
        Message(role=Role.USER, content="<system-reminder>note</system-reminder>"),
        Message(role=Role.TOOL, tool_call_id="a", content="actual"),
    ]

    _, anthropic_rem = AnthropicConverter().convert_request(with_reminder)
    _assert_valid_anthropic_wire(anthropic_rem)
    assert anthropic_rem[2]["content"] == [
        {"type": "tool_result", "tool_use_id": "a", "content": "actual"},
        {"type": "text", "text": "<system-reminder>note</system-reminder>"},
    ]


@pytest.mark.asyncio
async def test_openai_responses_previous_response_id_preserves_leading_tool_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = OpenAIResponsesProvider(
        ProviderConfig(
            provider="openai_responses",
            api_key="test-key",
            model="gpt-5.4",
        )
    )
    captured_calls: list[dict[str, Any]] = []

    class _FakeResponses:
        async def create(self, **kwargs: Any) -> Any:
            captured_calls.append(kwargs)
            if kwargs.get("stream"):

                async def _stream() -> Any:
                    yield SimpleNamespace(
                        type="response.completed",
                        response={
                            "status": "completed",
                            "output": [
                                {
                                    "type": "message",
                                    "content": [
                                        {"type": "output_text", "text": "streamed"}
                                    ],
                                }
                            ],
                        },
                    )

                return _stream()
            return {
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "content": [{"type": "output_text", "text": "done"}],
                    }
                ],
            }

    monkeypatch.setattr(provider, "client", SimpleNamespace(responses=_FakeResponses()))
    tool_only = [{"role": "tool", "tool_call_id": "a", "content": "actual"}]

    response = await provider.create_chat_completion(
        tool_only,
        previous_response_id="resp_1",
    )
    assert response.choices[0].message.content == "done"
    assert captured_calls[0]["input"] == [
        {"type": "function_call_output", "call_id": "a", "output": "actual"}
    ]

    events = [
        event
        async for event in provider.stream_chat_completion(
            tool_only,
            previous_response_id="resp_1",
        )
    ]
    assert events[-1].type == "done"
    assert captured_calls[1]["input"] == [
        {"type": "function_call_output", "call_id": "a", "output": "actual"}
    ]

    _, stateless_items = OpenAIResponsesConverter().convert_request(tool_only)
    assert stateless_items == []


def test_trailing_dangling_tool_call_in_conversation_is_closed() -> None:
    conversation = [
        Message(role=Role.USER, content="go"),
        Message(
            role=Role.ASSISTANT,
            content=None,
            tool_calls=[_tool_call("a", "search", "{}")],
        ),
    ]

    _, anthropic_msgs = AnthropicConverter().convert_request(conversation)
    _assert_valid_anthropic_wire(anthropic_msgs)
    assert len(anthropic_msgs) == 3
    assert anthropic_msgs[2]["content"] == [
        {
            "type": "tool_result",
            "tool_use_id": "a",
            "content": SYNTHETIC_TOOL_RESULT_CONTENT,
        }
    ]

    _, responses_items = OpenAIResponsesConverter().convert_request(conversation)
    assert responses_items[-1] == {
        "type": "function_call_output",
        "call_id": "a",
        "output": SYNTHETIC_TOOL_RESULT_CONTENT,
    }

    mismatched_tail = [
        Message(
            role=Role.ASSISTANT,
            content=None,
            tool_calls=[_tool_call("a", "search", "{}")],
        ),
        Message(role=Role.TOOL, tool_call_id="other", content="stale"),
    ]
    _, anthropic_mismatched = AnthropicConverter().convert_request(mismatched_tail)
    _assert_valid_anthropic_wire(anthropic_mismatched)
    assert anthropic_mismatched[1]["content"] == [
        {
            "type": "tool_result",
            "tool_use_id": "a",
            "content": SYNTHETIC_TOOL_RESULT_CONTENT,
        }
    ]

    _, isolated = AnthropicConverter().convert_request(
        [
            Message(
                role=Role.ASSISTANT,
                content=None,
                tool_calls=[_tool_call("a", "search", "{}")],
            )
        ]
    )
    assert len(isolated) == 1


def test_duplicate_raw_tool_call_ids_in_same_group_pair_uniquely_and_in_order() -> None:
    messages = [
        Message(role=Role.USER, content="run both"),
        Message(
            role=Role.ASSISTANT,
            content=None,
            tool_calls=[
                _tool_call("a", "read", '{"p": "1"}'),
                _tool_call("a", "read", '{"p": "2"}'),
            ],
        ),
        Message(role=Role.TOOL, tool_call_id="a", content="first"),
        Message(role=Role.TOOL, tool_call_id="a", content="second"),
    ]

    _, anthropic_msgs = AnthropicConverter().convert_request(messages)
    _assert_valid_anthropic_wire(anthropic_msgs)
    use_ids = [b["id"] for b in anthropic_msgs[1]["content"]]
    result_pairs = [
        (b["tool_use_id"], b["content"]) for b in anthropic_msgs[2]["content"]
    ]
    assert use_ids == ["a", "a__2"]
    assert result_pairs == [("a", "first"), ("a__2", "second")]

    collision_messages = [
        Message(role=Role.USER, content="run three"),
        Message(
            role=Role.ASSISTANT,
            content=None,
            tool_calls=[
                _tool_call("a", "read", '{"p": "1"}'),
                _tool_call("a", "read", '{"p": "2"}'),
                _tool_call("a__2", "read", '{"p": "3"}'),
            ],
        ),
        Message(role=Role.TOOL, tool_call_id="a", content="first"),
        Message(role=Role.TOOL, tool_call_id="a", content="second"),
        Message(role=Role.TOOL, tool_call_id="a__2", content="third"),
    ]
    openai_msgs = OpenAICompliantMessageConverter().convert_request(collision_messages)
    call_ids = [tc["id"] for tc in openai_msgs[1]["tool_calls"]]
    assert call_ids == ["a", "a__3", "a__2"]
    assert [(m["tool_call_id"], m["content"]) for m in openai_msgs[2:]] == [
        ("a", "first"),
        ("a__3", "second"),
        ("a__2", "third"),
    ]


def test_anthropic_consecutive_assistants_preserve_thinking_first_constraint() -> None:
    messages = [
        Message(role=Role.USER, content="go"),
        Message(role=Role.ASSISTANT, content="prior"),
        Message(
            role=Role.ASSISTANT,
            content=None,
            reasoning_content="step 1",
            reasoning_signature="sig_1",
            tool_calls=[_tool_call("a", "lookup", "{}")],
        ),
        Message(role=Role.TOOL, tool_call_id="a", content="ok"),
    ]

    _, converted = AnthropicConverter().convert_request(messages, include_thinking=True)

    _assert_valid_anthropic_wire(converted)
    assert [m["role"] for m in converted] == [
        Role.USER,
        Role.ASSISTANT,
        Role.USER,
        Role.ASSISTANT,
        Role.USER,
    ]
    assert converted[2] == {
        "role": Role.USER,
        "content": [{"type": "text", "text": "(continue)"}],
    }
    assert converted[3]["content"][0] == {
        "type": "thinking",
        "thinking": "step 1",
        "signature": "sig_1",
    }
    assert converted[3]["content"][1]["type"] == "tool_use"


def test_anthropic_post_repair_invariants_prevent_empty_or_assistant_first() -> None:
    converter = AnthropicConverter()

    _, emptied = converter.convert_request(
        [
            Message(role=Role.USER, content=""),
            Message(role=Role.TOOL, tool_call_id="orphan", content="data"),
        ]
    )
    _assert_valid_anthropic_wire(emptied)
    assert emptied == [{"role": Role.USER, "content": EMPTY_USER_FALLBACK_CONTENT}]

    _, assistant_promoted = converter.convert_request(
        [
            Message(role=Role.USER, content=""),
            Message(role=Role.ASSISTANT, content="reply"),
            Message(role=Role.USER, content="next"),
        ]
    )
    _assert_valid_anthropic_wire(assistant_promoted)
    assert assistant_promoted == [
        {"role": Role.USER, "content": EMPTY_USER_FALLBACK_CONTENT},
        {"role": Role.ASSISTANT, "content": "reply"},
        {"role": Role.USER, "content": "next"},
    ]


def test_whitespace_only_text_rejected_while_preserving_meaningful_padding() -> None:
    messages = [
        Message(role=Role.SYSTEM, content=" \t\n "),
        Message(role=Role.SYSTEM, content="  Keep indentation  "),
        Message(role=Role.USER, content="  \t "),
        Message(role=Role.USER, content="  Hello world  "),
    ]

    system_msg, anthropic_msgs = AnthropicConverter().convert_request(messages)
    _assert_valid_anthropic_wire(anthropic_msgs)
    assert system_msg == "  Keep indentation  "
    assert anthropic_msgs == [{"role": Role.USER, "content": "  Hello world  "}]

    provider = AnthropicProvider(
        ProviderConfig(
            provider="anthropic",
            api_key="test-key",
            model="claude-sonnet-4-6",
        )
    )
    blank_str = [{"role": "user", "content": " \t\n"}]
    assert provider._mark_message_cache_breakpoint(blank_str) == blank_str

    trailing_blank_block = [
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": "ok"},
                {"type": "text", "text": "  \t "},
            ],
        }
    ]
    marked = provider._mark_message_cache_breakpoint(trailing_blank_block)
    assert marked[0]["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in marked[0]["content"][1]


def test_tool_id_with_trailing_newline_is_sanitized_by_fullmatch() -> None:
    newline_id = "a\n"
    messages = [
        Message(role=Role.USER, content="run"),
        Message(
            role=Role.ASSISTANT,
            content=None,
            tool_calls=[_tool_call(newline_id, "read", "{}")],
        ),
        Message(role=Role.TOOL, tool_call_id=newline_id, content="ok"),
    ]

    _, converted = AnthropicConverter().convert_request(messages)
    _assert_valid_anthropic_wire(converted)
    tool_use_id = converted[1]["content"][0]["id"]
    tool_result_id = converted[2]["content"][0]["tool_use_id"]
    assert "\n" not in tool_use_id
    assert tool_use_id == tool_result_id
    assert ANTHROPIC_TOOL_ID_RE.fullmatch(tool_use_id)


def test_openai_chat_enforces_per_role_field_whitelist_and_drops_blank_system() -> None:
    messages = [
        Message(role=Role.SYSTEM, content=None),
        Message(role=Role.SYSTEM, content=" \t "),
        Message(
            role=Role.SYSTEM,
            content="Valid system",
            reasoning_signature="sig_sys",
            redacted_reasoning="red_sys",
            reasoning_blocks=[ReasoningBlock(thinking="t", signature="s")],
            reasoning_content="bad",
        ),
        Message(
            role=Role.USER,
            content="Hi",
            reasoning_signature="sig_user",
            redacted_reasoning="red_user",
            reasoning_blocks=[ReasoningBlock(thinking="t", signature="s")],
            reasoning_content="bad",
            refusal="bad",
        ),
        Message(
            role=Role.ASSISTANT,
            content=None,
            reasoning_content="thinking",
            reasoning_signature="sig_asst",
            redacted_reasoning="red_asst",
            reasoning_blocks=[ReasoningBlock(thinking="t", signature="s")],
            tool_calls=[_tool_call("c1", "lookup", "{}")],
        ),
        Message(
            role=Role.TOOL,
            tool_call_id="c1",
            content="result",
            reasoning_signature="sig_tool",
            redacted_reasoning="red_tool",
            reasoning_blocks=[ReasoningBlock(thinking="t", signature="s")],
            reasoning_content="bad",
        ),
    ]

    converted = OpenAICompliantMessageConverter().convert_request(messages)

    assert len(converted) == 4
    assert converted[0] == {"role": "system", "content": "Valid system"}
    assert converted[1] == {"role": "user", "content": "Hi"}
    assert set(converted[2].keys()) == {"role", "reasoning_content", "tool_calls"}
    assert converted[3] == {
        "role": "tool",
        "tool_call_id": "c1",
        "content": "result",
    }


def test_stateful_responses_leading_tool_results_span_interleaved_reminders() -> None:
    messages = [
        Message(role=Role.TOOL, tool_call_id="a", content="A"),
        Message(role=Role.USER, content="<system-reminder>keep</system-reminder>"),
        Message(role=Role.TOOL, tool_call_id="b", content="B"),
        Message(role=Role.ASSISTANT, content="Done"),
        Message(role=Role.TOOL, tool_call_id="late_orphan", content="drop me"),
    ]

    _, items = OpenAIResponsesConverter().convert_request(
        messages,
        preserve_leading_tool_results=True,
    )

    assert items == [
        {"type": "function_call_output", "call_id": "a", "output": "A"},
        {"type": "function_call_output", "call_id": "b", "output": "B"},
        {"role": "user", "content": "<system-reminder>keep</system-reminder>"},
        {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "Done"}],
        },
    ]


def test_system_plus_trailing_assistant_tool_call_is_closed_all_protocols() -> None:
    messages = [
        Message(role=Role.SYSTEM, content="rules"),
        Message(
            role=Role.ASSISTANT,
            content=None,
            tool_calls=[_tool_call("a", "lookup", "{}")],
        ),
    ]

    _, anthropic_msgs = AnthropicConverter().convert_request(messages)
    _assert_valid_anthropic_wire(anthropic_msgs)
    assert len(anthropic_msgs) == 2
    assert anthropic_msgs[1]["content"] == [
        {
            "type": "tool_result",
            "tool_use_id": "a",
            "content": SYNTHETIC_TOOL_RESULT_CONTENT,
        }
    ]

    openai_msgs = OpenAICompliantMessageConverter().convert_request(messages)
    assert [m["role"] for m in openai_msgs] == ["system", "assistant", "tool"]
    assert openai_msgs[2]["content"] == SYNTHETIC_TOOL_RESULT_CONTENT

    _, responses_items = OpenAIResponsesConverter().convert_request(messages)
    assert responses_items[-1] == {
        "type": "function_call_output",
        "call_id": "a",
        "output": SYNTHETIC_TOOL_RESULT_CONTENT,
    }

    _, google_contents = GoogleConverter().convert_request(messages)
    assert len(google_contents) == 2
    assert dict(google_contents[1].parts[0].function_response.response) == {
        "result": SYNTHETIC_TOOL_RESULT_CONTENT
    }


@pytest.mark.asyncio
async def test_anthropic_provider_never_sends_empty_messages_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = AnthropicProvider(
        ProviderConfig(
            provider="anthropic",
            api_key="test-key",
            model="claude-sonnet-4-6",
        )
    )
    captured: list[dict[str, Any]] = []

    class _FakeMessages:
        async def create(self, **kwargs: Any) -> Any:
            captured.append(kwargs)
            return SimpleNamespace(
                stop_reason="end_turn",
                usage=SimpleNamespace(
                    input_tokens=5,
                    output_tokens=2,
                    cache_read_input_tokens=None,
                ),
                content=[SimpleNamespace(type="text", text="ok")],
            )

    monkeypatch.setattr(provider, "client", SimpleNamespace(messages=_FakeMessages()))

    await provider.create_chat_completion([])
    await provider.create_chat_completion([{"role": "system", "content": "rules"}])

    for call_kwargs in captured:
        wire_messages = call_kwargs["messages"]
        assert len(wire_messages) == 1
        assert wire_messages[0]["role"] == Role.USER
        assert wire_messages[0]["content"] == [
            {
                "type": "text",
                "text": EMPTY_USER_FALLBACK_CONTENT,
                "cache_control": {"type": "ephemeral"},
            }
        ]


@pytest.mark.asyncio
async def test_openai_responses_conversation_kwarg_preserves_leading_tools(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = OpenAIResponsesProvider(
        ProviderConfig(
            provider="openai_responses",
            api_key="test-key",
            model="gpt-5.4",
        )
    )
    captured: list[dict[str, Any]] = []

    class _FakeResponses:
        async def create(self, **kwargs: Any) -> Any:
            captured.append(kwargs)
            if kwargs.get("stream"):

                async def _stream() -> Any:
                    yield SimpleNamespace(
                        type="response.completed",
                        response={
                            "status": "completed",
                            "output": [
                                {
                                    "type": "message",
                                    "content": [
                                        {"type": "output_text", "text": "streamed"}
                                    ],
                                }
                            ],
                        },
                    )

                return _stream()
            return {
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "content": [{"type": "output_text", "text": "done"}],
                    }
                ],
            }

    monkeypatch.setattr(provider, "client", SimpleNamespace(responses=_FakeResponses()))
    tool_only = [{"role": "tool", "tool_call_id": "call_conv", "content": "actual"}]

    await provider.create_chat_completion(tool_only, conversation="conv_1")
    events = [
        event
        async for event in provider.stream_chat_completion(
            tool_only,
            conversation="conv_1",
        )
    ]
    assert events[-1].type == "done"
    assert captured[0]["input"] == [
        {"type": "function_call_output", "call_id": "call_conv", "output": "actual"}
    ]
    assert captured[1]["input"] == [
        {"type": "function_call_output", "call_id": "call_conv", "output": "actual"}
    ]


def test_cross_turn_duplicate_tool_call_ids_are_uniquely_disambiguated() -> None:
    messages = [
        Message(role=Role.USER, content="step 1"),
        Message(
            role=Role.ASSISTANT,
            content=None,
            tool_calls=[_tool_call("call_lookup_0", "lookup", '{"q": "1"}')],
        ),
        Message(role=Role.TOOL, tool_call_id="call_lookup_0", content="res1"),
        Message(role=Role.USER, content="step 2"),
        Message(
            role=Role.ASSISTANT,
            content=None,
            tool_calls=[_tool_call("call_lookup_0", "lookup", '{"q": "2"}')],
        ),
        Message(role=Role.TOOL, tool_call_id="call_lookup_0", content="res2"),
    ]

    _, anthropic_msgs = AnthropicConverter().convert_request(messages)
    _assert_valid_anthropic_wire(anthropic_msgs)
    assert anthropic_msgs[1]["content"][0]["id"] == "call_lookup_0"
    assert anthropic_msgs[2]["content"][0]["tool_use_id"] == "call_lookup_0"
    assert anthropic_msgs[2]["content"][0]["content"] == "res1"
    assert anthropic_msgs[3]["content"][0]["id"] == "call_lookup_0__2"
    assert anthropic_msgs[4]["content"][0]["tool_use_id"] == "call_lookup_0__2"
    assert anthropic_msgs[4]["content"][0]["content"] == "res2"

    _, responses_items = OpenAIResponsesConverter().convert_request(messages)
    call_ids = [
        item["call_id"]
        for item in responses_items
        if item.get("type") == "function_call"
    ]
    output_pairs = [
        (item["call_id"], item["output"])
        for item in responses_items
        if item.get("type") == "function_call_output"
    ]
    assert call_ids == ["call_lookup_0", "call_lookup_0__2"]
    assert output_pairs == [("call_lookup_0", "res1"), ("call_lookup_0__2", "res2")]

    openai_msgs = OpenAICompliantMessageConverter().convert_request(messages)
    openai_call_ids = [
        m["tool_calls"][0]["id"] for m in openai_msgs if m.get("tool_calls")
    ]
    openai_tool_pairs = [
        (m["tool_call_id"], m["content"]) for m in openai_msgs if m["role"] == "tool"
    ]
    assert openai_call_ids == ["call_lookup_0", "call_lookup_0__2"]
    assert openai_tool_pairs == [
        ("call_lookup_0", "res1"),
        ("call_lookup_0__2", "res2"),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "continuation_kwargs",
    [
        {"previous_response_id": "resp_1"},
        {"conversation": "conv_1"},
    ],
)
async def test_stateful_responses_deduplicates_leading_tool_results_across_paths(
    monkeypatch: pytest.MonkeyPatch,
    continuation_kwargs: dict[str, str],
) -> None:
    provider = OpenAIResponsesProvider(
        ProviderConfig(
            provider="openai_responses",
            api_key="test-key",
            model="gpt-5.4",
        )
    )
    captured: list[dict[str, Any]] = []

    class _FakeResponses:
        async def create(self, **kwargs: Any) -> Any:
            captured.append(kwargs)
            if kwargs.get("stream"):

                async def _stream() -> Any:
                    yield SimpleNamespace(
                        type="response.completed",
                        response={
                            "status": "completed",
                            "output": [
                                {
                                    "type": "message",
                                    "content": [
                                        {"type": "output_text", "text": "streamed"}
                                    ],
                                }
                            ],
                        },
                    )

                return _stream()
            return {
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "content": [{"type": "output_text", "text": "done"}],
                    }
                ],
            }

    monkeypatch.setattr(provider, "client", SimpleNamespace(responses=_FakeResponses()))
    messages = [
        {"role": "tool", "tool_call_id": "a", "content": "A"},
        {"role": "user", "content": "<system-reminder>keep</system-reminder>"},
        {"role": "tool", "tool_call_id": "a", "content": "stale"},
        {"role": "tool", "tool_call_id": "b", "content": "B"},
    ]
    expected_input = [
        {"type": "function_call_output", "call_id": "a", "output": "A"},
        {"type": "function_call_output", "call_id": "b", "output": "B"},
        {"role": "user", "content": "<system-reminder>keep</system-reminder>"},
    ]

    await provider.create_chat_completion(messages, **continuation_kwargs)
    events = [
        event
        async for event in provider.stream_chat_completion(
            messages,
            **continuation_kwargs,
        )
    ]
    assert events[-1].type == "done"
    assert captured[0]["input"] == expected_input
    assert captured[1]["input"] == expected_input

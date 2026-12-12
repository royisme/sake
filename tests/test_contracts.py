"""Frozen cross-track contract shapes (roadmap prep PR).

These lock the boundary types the parallel Phase-A tracks share, so enriching
them later (items 1/2/6) stays additive and the tracks don't re-collide here.
Placeholder assertions only — the fields are *filled* by their owning tracks
(item 1 fills ``partial``; item 2 wires ``terminate``). See
``docs/design/roadmap-tracks.md``.
"""

from collections.abc import AsyncIterator

from sake.agent.tools.types import ToolOutput, ToolResult
from sake.provider.exceptions import RateLimitError
from sake.provider.types import Message, Role, StreamError, StreamEvent, StreamFunction


def test_stream_event_carries_optional_partial_snapshot() -> None:
    # L↔P: additive — partial defaults None (item 1 fills it per converter)...
    assert StreamEvent(type="text", delta="hi").partial is None
    # ...and accepts a Message snapshot when present.
    event = StreamEvent(
        type="text",
        delta="hi",
        partial=Message(role=Role.ASSISTANT, content="hi"),
    )
    assert event.partial is not None


def test_stream_event_accepts_fine_grained_and_typed_error_events() -> None:
    partial = Message(role=Role.ASSISTANT, content="hi")
    assert (
        StreamEvent(type="text_delta", delta="hi", partial=partial).partial == partial
    )
    assert (
        StreamEvent(
            type="text_delta",
            delta="hi",
            partial=partial,
            content_index=0,
        ).content_index
        == 0
    )

    error = StreamError.from_exception(RateLimitError("slow down", status_code=429))
    event = StreamEvent(type="error", error=error)

    assert event.error is not None
    assert event.error.error_type == "RateLimitError"
    assert event.error.retryable is True
    assert isinstance(event.error.to_exception(), RateLimitError)


def test_stream_function_is_the_injectable_streaming_seam() -> None:
    # L↔P: the loop (item 2) is injected with a StreamFunction; provider clients
    # supply one. Frozen contract: it returns an AsyncIterator[StreamEvent].
    async def fake_stream(*_a: object, **_k: object) -> AsyncIterator[StreamEvent]:
        yield StreamEvent(type="done")

    fn: StreamFunction = fake_stream
    assert fn is fake_stream


def test_tool_output_and_result_carry_terminate() -> None:
    # L↔T: additive — terminate defaults False (item 2 wires graceful stop).
    assert ToolOutput(content="x").terminate is False
    assert (
        ToolResult(tool_call_id="1", tool_name="t", status="ok", content="x").terminate
        is False
    )
    assert ToolOutput(content="x", terminate=True).terminate is True

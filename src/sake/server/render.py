"""Pure outbound rendering helpers for server channels."""

from sake.agent.loop import LoopResult, LoopStatus
from sake.server.types import Envelope


def render_text(
    inbound: Envelope,
    content: str,
    *,
    kind: str = "message",
) -> list[Envelope]:
    """Render plain text back to the same channel/chat/session."""
    if not content:
        return []
    return [
        Envelope(
            channel=inbound.channel,
            chat_id=inbound.chat_id,
            session_id=inbound.session_id,
            content=content,
            metadata={"kind": kind},
        )
    ]


def render_loop_result(inbound: Envelope, result: LoopResult) -> list[Envelope]:
    """Render a completed runtime turn into outbound envelopes."""
    if result.status == LoopStatus.COMPLETED:
        return render_text(inbound, result.assistant_text, kind="assistant")
    message = result.error or result.stop_reason or result.status.value
    return render_text(inbound, f"error: {message}", kind="error")

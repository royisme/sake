"""Tool-event observation seam.

The fan-out itself now lives on the runtime ``EventBus`` (see ``events.py``);
this module keeps the ``ToolEvent`` payload and the ``ToolEventSink`` callable
type that the bus drives.
"""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Literal

from sake.agent.tools import ToolResult

ToolEventSink = Callable[["ToolEvent"], "Awaitable[None] | None"]


@dataclass(frozen=True)
class ToolUpdate:
    """Incremental tool output sent before the final ToolResult."""

    content: str
    metadata: dict[str, Any] | None = None


@dataclass(frozen=True)
class ToolEvent:
    """Emitted by ToolExecutor during each tool call."""

    phase: Literal["start", "update", "finish"]
    tool_call_id: str
    tool_name: str
    arguments: dict | None = None
    update: ToolUpdate | None = None
    result: ToolResult | None = None

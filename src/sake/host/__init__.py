"""Host layer — the shared process-lifetime session/run owner.

``AgentHost`` is the one process-local registry of ``AgentSession`` and
``TurnManager`` instances shared by the TUI and server channels. It sits above
the harness (``sake.agent.harness``) and below the front-ends (``app/tui``,
``server``), and imports neither — keeping the host application-neutral. See
``docs/design/agent-host.md``.

Phase C-H1 ships the contract (config, status, snapshot, submission) plus the
session registry and turn admission (composing the harness ``TurnManager``).
The server adapter (``sake.server.SessionManager``) is its first consumer.
Continuation, durable run state, TUI adoption, and server lifecycle land in
H2-H6.
"""

from sake.host.runtime import AgentHost, HostStoppingError, SessionFactory
from sake.host.types import (
    HostConfig,
    HostRunSnapshot,
    HostRunStatus,
    HostSubmission,
    HostTurnContext,
    HostTurnResult,
)

__all__ = [
    "AgentHost",
    "HostConfig",
    "HostRunSnapshot",
    "HostRunStatus",
    "HostStoppingError",
    "HostSubmission",
    "HostTurnContext",
    "HostTurnResult",
    "SessionFactory",
]

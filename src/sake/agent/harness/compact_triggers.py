"""Pure compaction threshold and budget calculations."""

from __future__ import annotations

from typing import TYPE_CHECKING

from sake.agent.harness.context_budget import ContextWindow
from sake.agent.runtime.compaction.user_messages import USER_MESSAGES_MAX_TOKENS

if TYPE_CHECKING:
    from sake.agent.harness.compaction_flow import CompactionFlowHost

TRIGGER_FRACTION = 0.9
CLAUDE_WINDOW_CAP = 400_000
RESTORE_FILES_MAX_TOKENS = 25_000


def _triggers_disabled(owner: CompactionFlowHost) -> bool:
    config = owner.session.config
    return (
        config.idle_compact_at_tokens <= 0
        and config.compact_policy.compact_at_context_fraction is None
    )


def _effective_window(owner: CompactionFlowHost) -> int:
    window = owner._context_window()
    if owner.session.config.compact_policy.mode == "claude":
        return min(window, CLAUDE_WINDOW_CAP)
    return window


def _window_threshold(owner: CompactionFlowHost) -> int:
    fraction = owner.session.config.compact_policy.compact_at_context_fraction
    return int(_effective_window(owner) * (fraction or TRIGGER_FRACTION))


def raw_compact_threshold(owner: CompactionFlowHost) -> int:
    """Effective compaction threshold in tokens before the reserve margin."""
    if _triggers_disabled(owner):
        return 0
    policy = owner.session.config.compact_policy
    if policy.mode == "sake" and policy.compact_at_context_fraction is None:
        return owner.session.config.idle_compact_at_tokens
    return _window_threshold(owner)


def should_compact(
    owner: CompactionFlowHost,
    window: ContextWindow,
    *,
    force: bool = False,
) -> bool:
    """Return whether policy says a compaction attempt should run."""
    if force:
        return True
    threshold = owner._raw_compact_threshold()
    if threshold <= 0:
        return False
    reserve = owner.session.config.compact_policy.reserve_tokens
    return window.total + reserve >= threshold


def mid_turn_threshold(owner: CompactionFlowHost) -> int:
    """Token estimate at which a turn compacts between steps; 0 when switched off."""
    if _triggers_disabled(owner):
        return 0
    return _window_threshold(owner)


def user_messages_budget(owner: CompactionFlowHost) -> int:
    """Tokens of verbatim user messages a within-turn summary may carry."""
    return min(USER_MESSAGES_MAX_TOKENS, _window_threshold(owner) // 4)


def restored_files_budget(owner: CompactionFlowHost) -> int:
    """Tokens of modified-file content a post-compaction restore may carry."""
    return min(RESTORE_FILES_MAX_TOKENS, _window_threshold(owner) // 4)

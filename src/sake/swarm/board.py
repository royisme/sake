"""Append-only swarm message board with bounded reads and mention routing."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from datetime import UTC, datetime

from pydantic import BaseModel

from sake.swarm.types import MemberState, RosterView, SwarmBoardError

log = logging.getLogger(__name__)

# The right boundary is load-bearing: an overlong name must never be
# truncated into a different valid member name (swarm.md §4.3).
MENTION_RE = re.compile(
    r"(?<![A-Za-z0-9_.-])@([a-z0-9][a-z0-9_-]{0,23})(?![A-Za-z0-9_-])", re.IGNORECASE
)

ALL_MENTION = "all"
MAX_POST_BYTES = 32 * 1024
DEFAULT_READ_LIMIT = 20
MAX_READ_LIMIT = 100


class BoardMessage(BaseModel):
    """One appended board entry; ``sender`` is bound by the caller, not text."""

    seq: int
    sender: str
    text: str
    mentions: list[str]
    timestamp: datetime


def parse_mentions(text: str) -> list[str]:
    """Mention targets in ``text``, lowercased and deduplicated."""
    ordered: dict[str, None] = {}
    for match in MENTION_RE.finditer(text):
        ordered.setdefault(match.group(1).lower(), None)
    return list(ordered)


class SwarmBoard:
    """Append-only board; routing eligibility resolves against a roster."""

    def __init__(
        self, roster: RosterView, *, max_post_bytes: int = MAX_POST_BYTES
    ) -> None:
        self._roster = roster
        self._max_post_bytes = max_post_bytes
        self._messages: list[BoardMessage] = []

    @property
    def messages(self) -> list[BoardMessage]:
        """All messages in append order."""
        return list(self._messages)

    def load(self, messages: list[BoardMessage]) -> None:
        """Replace board contents from a persisted load."""
        self._messages = list(messages)

    def post(self, sender: str, text: str) -> BoardMessage:
        """Append one message; raises ``SwarmBoardError`` past the byte cap."""
        if len(text.encode("utf-8")) > self._max_post_bytes:
            raise SwarmBoardError(f"post exceeds the {self._max_post_bytes} byte cap")
        message = BoardMessage(
            seq=len(self._messages) + 1,
            sender=sender,
            text=text,
            mentions=parse_mentions(text),
            timestamp=datetime.now(UTC),
        )
        self._messages.append(message)
        return message

    def get(self, seq: int) -> BoardMessage | None:
        """The message with ``seq``, or None."""
        return next((m for m in self._messages if m.seq == seq), None)

    def read(
        self,
        since: int | None = None,
        seqs: Sequence[int] | None = None,
        limit: int = DEFAULT_READ_LIMIT,
    ) -> list[BoardMessage]:
        """Bounded read: the latest ``limit`` messages, past ``since``, or
        an explicit ``seqs`` set.

        ``since=None`` returns the newest window; ``limit`` clamps to
        ``1..100`` (raising below 1); ``seqs`` is deduplicated, sorted, and
        truncated to 100, with missing seqs silently ignored. Sparse reads
        never touch sequential cursors.
        """
        if limit < 1:
            raise SwarmBoardError("read limit must be >= 1")
        limit = min(limit, MAX_READ_LIMIT)
        if seqs is not None:
            by_seq = {message.seq: message for message in self._messages}
            wanted = sorted(set(seqs))[:MAX_READ_LIMIT]
            return [by_seq[seq] for seq in wanted if seq in by_seq][:limit]
        if since is None:
            last = self._messages[-1].seq if self._messages else 0
            since = max(0, last - limit)
        sequential = [message for message in self._messages if message.seq > since]
        return sequential[:limit]

    def recipients(self, message: BoardMessage) -> list[str]:
        """Eligible wake targets: live members, sender excluded, ``@all`` expanded."""
        names = self._roster.member_names()
        targets: set[str] = set()
        for mention in message.mentions:
            if mention == ALL_MENTION:
                targets.update(
                    name
                    for name in names
                    if self._roster.member_state(name) is not MemberState.KILLED
                )
            elif any(name == mention for name in names):
                targets.add(mention)
            else:
                log.warning(
                    "board #%d: ignoring unknown mention @%s", message.seq, mention
                )
        targets.discard(message.sender)
        return sorted(
            name
            for name in targets
            if self._roster.member_state(name) is not MemberState.KILLED
        )

    def unread(self, name: str, cursor: int, mentions_only: bool) -> list[BoardMessage]:
        """Messages past ``cursor`` addressed to ``name``, sender excluded."""
        return [
            message
            for message in self._messages
            if message.seq > cursor
            and message.sender != name
            and (
                not mentions_only
                or ALL_MENTION in message.mentions
                or name in message.mentions
            )
        ]

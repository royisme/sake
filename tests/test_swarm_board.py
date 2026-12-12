"""Swarm board contracts: mention routing, byte cap, and bounded reads."""

from __future__ import annotations

import pytest

from sake.swarm import ALL_MENTION, SwarmBoard, SwarmBoardError, SwarmRoster
from sake.swarm.board import MAX_POST_BYTES, MAX_READ_LIMIT, parse_mentions


def _roster(*names: str) -> SwarmRoster:
    roster = SwarmRoster("swarm-1", "coordinator-sid")
    roster.add("coordinator", "coordinator-sid", role="coordinator")
    for name in names:
        roster.add(name, f"sid-{name}")
    return roster


def _board(*names: str) -> SwarmBoard:
    return SwarmBoard(_roster(*names))


def _fill(board: SwarmBoard, count: int) -> None:
    for index in range(count):
        board.post("coordinator", f"message {index}")


def test_mention_regex_keeps_the_right_boundary() -> None:
    assert parse_mentions(f"@{'a' * 25} ping") == []
    assert parse_mentions(f"@{'a' * 24} ping") == ["a" * 24]
    assert parse_mentions(f"@{'a' * 25} @qa ping") == ["qa"]


def test_mention_requires_the_left_boundary() -> None:
    assert parse_mentions("a@backend b.@backend c_@backend d-@backend") == []
    assert parse_mentions("(@backend) @qa.") == ["backend", "qa"]


def test_mention_names_are_lowercase_normalized() -> None:
    assert parse_mentions("@Backend @ALL @Backend") == ["backend", ALL_MENTION]


def test_at_all_and_explicit_name_dedupe_on_the_message() -> None:
    board = _board("backend", "qa")
    message = board.post("coordinator", "@all @backend ship")
    assert message.mentions == [ALL_MENTION, "backend"]
    assert board.recipients(message) == ["backend", "qa"]


def test_sender_never_self_wakes() -> None:
    board = _board("backend", "qa")
    broadcast = board.post("backend", "@all ping")
    assert board.recipients(broadcast) == ["coordinator", "qa"]
    assert board.unread("backend", 0, mentions_only=True) == []
    assert board.unread("backend", 0, mentions_only=False) == []


def test_killed_members_are_skipped() -> None:
    roster = _roster("backend", "qa")
    board = SwarmBoard(roster)
    roster.kill("backend")
    assert board.recipients(board.post("coordinator", "@all ping")) == ["qa"]
    assert board.recipients(board.post("coordinator", "@backend ping")) == []


def test_unknown_mention_is_recorded_but_not_routed() -> None:
    board = _board("backend")
    message = board.post("coordinator", "@ghost ping")
    assert message.mentions == ["ghost"]
    assert board.recipients(message) == []


def test_post_byte_cap_counts_utf8_bytes() -> None:
    board = _board("backend")
    assert board.post("coordinator", "x" * MAX_POST_BYTES).text == "x" * MAX_POST_BYTES
    with pytest.raises(SwarmBoardError):
        board.post("coordinator", "x" * (MAX_POST_BYTES + 1))
    with pytest.raises(SwarmBoardError):
        board.post("coordinator", "汉" * 12000)
    assert len(board.messages) == 1


def test_read_sequential_window_and_limit() -> None:
    board = _board("backend")
    _fill(board, 5)
    assert [m.seq for m in board.read(since=0, limit=2)] == [1, 2]
    assert [m.seq for m in board.read(since=2, limit=100)] == [3, 4, 5]
    assert board.read(since=5) == []


def test_read_limit_bounds() -> None:
    board = _board("backend")
    _fill(board, 120)
    with pytest.raises(SwarmBoardError):
        board.read(limit=0)
    assert len(board.read(since=0, limit=MAX_READ_LIMIT + 50)) == MAX_READ_LIMIT
    requested = list(range(1, 151))
    seqs = [m.seq for m in board.read(seqs=requested, limit=MAX_READ_LIMIT)]
    assert seqs == list(range(1, MAX_READ_LIMIT + 1))


def test_read_sparse_seqs_is_sorted_and_skips_missing() -> None:
    board = _board("backend")
    _fill(board, 4)
    assert [m.seq for m in board.read(seqs=[3, 1, 999, 2])] == [1, 2, 3]
    assert [m.seq for m in board.read(seqs=[2, 2])] == [2]
    assert board.read(seqs=[]) == []


def test_unread_filters_by_cursor_sender_and_mentions() -> None:
    board = _board("backend", "qa")
    board.post("coordinator", "broadcast-less")
    board.post("coordinator", "@backend ping")
    board.post("qa", "@backend pong")

    assert [m.seq for m in board.unread("backend", 0, mentions_only=True)] == [2, 3]
    assert [m.seq for m in board.unread("backend", 2, mentions_only=True)] == [3]
    assert [m.seq for m in board.unread("backend", 0, mentions_only=False)] == [1, 2, 3]
    assert [m.seq for m in board.unread("qa", 0, mentions_only=False)] == [1, 2]

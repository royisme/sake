"""Durable swarm state: ``board.jsonl`` append/load and versioned ``roster.json``.

Crash contract (swarm.md §3.1): the board is append-only ground truth and
loading tolerates only a truncated trailing line; the roster is a versioned
snapshot written via temp file + ``os.replace``. A leftover ``roster.json.tmp``
is ignored on load. ``SwarmStore`` owns the write lease and the startup
reconciliation for one swarm directory.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from sake.swarm.board import BoardMessage, SwarmBoard
from sake.swarm.lock import LOCK_FILE_NAME, SwarmFileLock
from sake.swarm.roster import SwarmRoster
from sake.swarm.types import (
    MemberState,
    SwarmBoardError,
    SwarmMember,
    SwarmRosterError,
)

BOARD_FILE = "board.jsonl"
ROSTER_FILE = "roster.json"
ROSTER_VERSION = 1


class SwarmSnapshot(BaseModel):
    """Read-only view of a persisted swarm, for lock-free inspection."""

    swarm_id: str = ""
    members: list[SwarmMember] = []
    messages: list[BoardMessage] = []


class SwarmStore:
    """Write lease plus load/save/reconcile for one ``<swarm_dir>``."""

    def __init__(
        self,
        swarm_dir: Path,
        *,
        tape_exists: Callable[[str], bool],
        on_restore: Callable[[], None] | None = None,
    ) -> None:
        self._tape_exists = tape_exists
        self._on_restore = on_restore
        self.lock = SwarmFileLock(swarm_dir / LOCK_FILE_NAME)
        self.board_path = swarm_dir / BOARD_FILE
        self.roster_path = swarm_dir / ROSTER_FILE
        self.locked = False
        self.loaded = False

    def ensure_writable(self, roster: SwarmRoster, board: SwarmBoard) -> None:
        """Take the exclusive lease once and reconcile persisted state.

        A failed recovery releases the lease so a rebuilt instance can retry.
        """
        if self.locked:
            return
        self.lock.acquire()
        try:
            if self.roster_path.exists() or self.board_path.exists():
                self._recover(roster, board)
                if self._on_restore is not None:
                    self._on_restore()
        except BaseException:
            self.lock.release()
            raise
        self.locked = True
        self.loaded = True
        self.save(roster)

    def ensure_readable(self, roster: SwarmRoster, board: SwarmBoard) -> None:
        """Load persisted state for lock-free read-only inspection."""
        if self.loaded:
            return
        self._load(roster, board)
        self.loaded = True

    def save(self, roster: SwarmRoster) -> None:
        save_roster(self.roster_path, roster.swarm_id, roster.members())

    def append(self, message: BoardMessage) -> None:
        append_board_message(self.board_path, message)

    def release(self) -> None:
        self.lock.release()

    def _load(
        self, roster: SwarmRoster, board: SwarmBoard, *, rewrite_truncated: bool = False
    ) -> None:
        if self.roster_path.exists():
            roster.restore(load_roster(self.roster_path))
        messages, truncated = load_board(self.board_path)
        board.load(messages)
        if truncated and rewrite_truncated:
            rewrite_board(self.board_path, messages)

    def _recover(self, roster: SwarmRoster, board: SwarmBoard) -> None:
        """Rebuild undelivered backlog and mark survivors as restarted."""
        self._load(roster, board, rewrite_truncated=True)
        for member in roster.members():
            if member.state is MemberState.KILLED:
                continue
            if not self._tape_exists(member.session_id):
                member.state = MemberState.STOPPED
                member.stop_reason = "missing_tape"
                member.pending_seqs = []
                continue
            matches = board.unread(
                member.name, member.delivered_seq, member.mentions_only
            )
            member.pending_seqs = [message.seq for message in matches]
            member.state = MemberState.STOPPED
            member.stop_reason = "restarted"


def append_board_message(path: Path, message: BoardMessage) -> None:
    """Atomically append one JSON line to ``board.jsonl``."""
    line = message.model_dump_json()
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def load_board(path: Path) -> tuple[list[BoardMessage], bool]:
    """Load board messages; returns ``(messages, truncated_tail)``.

    Only the trailing line may be incomplete (a crash mid-append). A corrupt
    mid-file record or a non-contiguous ``seq`` raises ``SwarmBoardError``
    naming the file and line.
    """
    if not path.exists():
        return [], False
    lines = path.read_text(encoding="utf-8").split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    messages: list[BoardMessage] = []
    for number, line in enumerate(lines, 1):
        try:
            message = BoardMessage.model_validate(json.loads(line))
        except (json.JSONDecodeError, ValidationError) as exc:
            if number == len(lines):
                return messages, True
            raise SwarmBoardError(f"{path}:{number}: corrupt board record") from exc
        if message.seq != len(messages) + 1:
            raise SwarmBoardError(
                f"{path}:{number}: expected seq {len(messages) + 1}, got {message.seq}"
            )
        messages.append(message)
    return messages, False


def rewrite_board(path: Path, messages: list[BoardMessage]) -> None:
    """Rewrite the board file from validated messages, dropping a truncated tail."""
    lines = [message.model_dump_json() for message in messages]
    _atomic_write(path, "\n".join(lines) + ("\n" if lines else ""))


def save_roster(path: Path, swarm_id: str, members: list[SwarmMember]) -> None:
    """Atomically write the versioned roster snapshot."""
    payload: dict[str, Any] = {
        "version": ROSTER_VERSION,
        "swarm_id": swarm_id,
        "members": [member.model_dump(mode="json") for member in members],
    }
    _atomic_write(path, json.dumps(payload) + "\n")


def load_roster(path: Path) -> list[SwarmMember]:
    """Load member records from ``roster.json``; validates the schema version."""
    return _read_roster(path)[1]


def load_snapshot(swarm_dir: Path) -> SwarmSnapshot:
    """Read board and roster without taking the write lease."""
    swarm_id, members = _read_roster(swarm_dir / ROSTER_FILE)
    messages, _ = load_board(swarm_dir / BOARD_FILE)
    return SwarmSnapshot(swarm_id=swarm_id, members=members, messages=messages)


def _read_roster(path: Path) -> tuple[str, list[SwarmMember]]:
    if not path.exists():
        return "", []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SwarmRosterError(f"corrupt roster: {path}") from exc
    if not isinstance(data, dict) or data.get("version") != ROSTER_VERSION:
        version = data.get("version") if isinstance(data, dict) else None
        raise SwarmRosterError(f"unsupported roster version {version!r}: {path}")
    try:
        members = [SwarmMember.model_validate(item) for item in data.get("members", [])]
    except (ValidationError, TypeError) as exc:
        raise SwarmRosterError(f"corrupt roster member record: {path}") from exc
    return str(data.get("swarm_id", "")), members


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)

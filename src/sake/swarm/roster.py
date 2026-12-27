"""Name-keyed swarm roster; KILLED members persist as tombstones."""

from __future__ import annotations

import time
from typing import Literal

from sake.swarm.types import (
    NAME_PATTERN,
    MemberState,
    SwarmMember,
    SwarmMemberError,
)


class SwarmRoster:
    """Registry of swarm members with name validation and kill tombstones."""

    def __init__(self, swarm_id: str, owner_session_id: str) -> None:
        self._swarm_id = swarm_id
        self._owner_session_id = owner_session_id
        self._members: dict[str, SwarmMember] = {}

    @property
    def swarm_id(self) -> str:
        """The swarm this roster belongs to."""
        return self._swarm_id

    def add(
        self,
        name: str,
        session_id: str,
        *,
        role: Literal["coordinator", "worker"] = "worker",
        requested_model: str | None = None,
    ) -> SwarmMember:
        """Register a member; a name is permanent (KILLED never revives)."""
        if not NAME_PATTERN.match(name):
            raise SwarmMemberError(f"invalid member name: {name!r}")
        if name in self._members:
            raise SwarmMemberError(f"duplicate member name: {name!r}")
        member = SwarmMember(
            name=name,
            swarm_id=self._swarm_id,
            owner_session_id=self._owner_session_id,
            session_id=session_id,
            role=role,
            requested_model=requested_model,
        )
        self._members[name] = member
        return member

    def get(self, name: str) -> SwarmMember | None:
        """The member record, or None when unknown."""
        return self._members.get(name)

    def require(self, name: str) -> SwarmMember:
        """The member record, or ``SwarmMemberError`` when unknown."""
        member = self._members.get(name)
        if member is None:
            raise SwarmMemberError(f"unknown member: {name!r}")
        return member

    def members(self) -> list[SwarmMember]:
        """All member records, including KILLED tombstones."""
        return list(self._members.values())

    def restore(self, members: list[SwarmMember]) -> None:
        """Replace roster contents from a persisted load."""
        self._members = {member.name: member for member in members}

    def live_worker_count(self) -> int:
        """Non-KILLED worker count (capacity guard input)."""
        return sum(
            1
            for member in self._members.values()
            if member.role == "worker" and member.state is not MemberState.KILLED
        )

    def member_names(self) -> list[str]:
        """All registered names, including KILLED tombstones."""
        return list(self._members)

    def member_state(self, name: str) -> MemberState | None:
        """The member's state, or None when unknown (``RosterView`` protocol)."""
        member = self._members.get(name)
        return member.state if member is not None else None

    def kill(self, name: str) -> SwarmMember:
        """Permanently tombstone a member."""
        member = self.require(name)
        member.state = MemberState.KILLED
        member.state_changed_at = time.time()
        return member

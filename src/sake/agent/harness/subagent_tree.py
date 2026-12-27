"""Monotonic structured-output sealing and sub-agent tree convergence."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal, TypeVar

from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)

DEFAULT_MAX_DEPTH = 3
_JSON_ERROR: dict[str, Any] = {"loc": (), "msg": "invalid JSON", "type": "json_invalid"}


class SealState(StrEnum):
    OPEN = "open"
    COMMITTED = "committed"


@dataclass(frozen=True)
class SealCommitResult:
    state: SealState
    value: BaseModel | None = None
    already_sealed: bool = False
    errors: tuple[Mapping[str, Any], ...] = ()

    @property
    def committed(self) -> bool:
        return self.state is SealState.COMMITTED and not self.already_sealed

    @property
    def retry_prompt(self) -> str:
        """Field-level guidance for the model when validation failed."""
        lines = ["Your output was rejected. Reply with a corrected JSON object:"]
        for error in self.errors:
            loc = ".".join(str(part) for part in error.get("loc", ())) or "(root)"
            lines.append(f"  - {loc}: {error['msg']}")
        return "\n".join(lines)


class StructuredOutputSeal:
    """Two-phase monotonic commit gate for one structured output slot.

    The first payload that validates against the schema seals the slot
    (``OPEN -> COMMITTED``, never back); every later attempt is rejected with
    ``already_sealed`` and cannot overwrite the winner. A payload that fails
    validation leaves the slot open so the caller may retry.
    """

    def __init__(self) -> None:
        self._state = SealState.OPEN
        self._value: BaseModel | None = None

    @property
    def state(self) -> SealState:
        return self._state

    @property
    def value(self) -> BaseModel | None:
        return self._value

    async def try_commit(self, raw_payload: Any, schema: type[T]) -> SealCommitResult:
        """Validate ``raw_payload`` (JSON text/bytes, mapping, or instance); seal
        on first success. No ``await`` separates validation from the flip."""
        if self._state is SealState.COMMITTED:
            return SealCommitResult(SealState.COMMITTED, already_sealed=True)
        try:
            value = schema.model_validate(_decode(raw_payload))
        except ValidationError as exc:
            return SealCommitResult(SealState.OPEN, errors=tuple(exc.errors()))
        except ValueError:
            return SealCommitResult(SealState.OPEN, errors=(_JSON_ERROR,))
        self._value = value
        self._state = SealState.COMMITTED
        return SealCommitResult(SealState.COMMITTED, value=value)


def _decode(raw_payload: Any) -> Any:
    if isinstance(raw_payload, (str, bytes, bytearray)):
        return json.loads(raw_payload)
    return raw_payload


@dataclass(frozen=True)
class TreeWaitResult:
    complete: bool
    pending: tuple[str, ...] = ()
    timed_out: bool = False


SubagentStatus = Literal["running", "done", "failed", "cancelled"]


@dataclass(frozen=True)
class SubagentSnapshot:
    """Immutable observation of one registered sub-agent."""

    child_id: str
    parent_id: str | None
    name: str | None
    role: str | None
    task: str | None
    depth: int
    status: SubagentStatus
    started_at: float
    finished_at: float | None


@dataclass
class _TreeNode:
    child_id: str
    parent_id: str | None
    task: str | None
    depth: int
    order: int
    done: bool = False
    name: str | None = None
    role: str | None = None
    started_at: float = field(default_factory=time.monotonic)
    finished_at: float | None = None
    status: SubagentStatus = "running"


@dataclass(frozen=True)
class SubagentDepthExceeded(RuntimeError):
    """A delegation would nest deeper than the tracker's ``max_depth``."""

    child_id: str
    parent_id: str | None
    depth: int
    max_depth: int

    def __str__(self) -> str:
        return (
            f"depth {self.depth} exceeds max_depth {self.max_depth} "
            f"for {self.child_id!r} under {self.parent_id!r}"
        )


class UnknownSubagentParent(RuntimeError):
    """The ``parent_id`` passed to ``register`` was never registered."""


class SubagentTreeTracker:
    """Track the active sub-agent tree under one parent agent.

    ``register`` assigns ``depth`` (root children are depth 1) and rejects
    nesting past ``max_depth``; ``mark_done`` wakes every tree waiter.
    """

    def __init__(self, *, max_depth: int = DEFAULT_MAX_DEPTH) -> None:
        if max_depth < 1:
            msg = "max_depth must be >= 1"
            raise ValueError(msg)
        self.max_depth = max_depth
        self._nodes: dict[str, _TreeNode] = {}
        self._waiters: set[asyncio.Future[None]] = set()
        self._next_order = 0

    @property
    def children(self) -> dict[str | None, tuple[str, ...]]:
        """``parent_id -> child_ids`` for every registered parent."""
        grouped: dict[str | None, list[str]] = {}
        for node in sorted(self._nodes.values(), key=lambda n: n.order):
            grouped.setdefault(node.parent_id, []).append(node.child_id)
        return {parent: tuple(ids) for parent, ids in grouped.items()}

    def snapshots(self) -> tuple[SubagentSnapshot, ...]:
        """Return every registered sub-agent in registration order."""
        return tuple(
            SubagentSnapshot(
                child_id=node.child_id,
                parent_id=node.parent_id,
                name=node.name,
                role=node.role,
                task=node.task,
                depth=node.depth,
                status=node.status,
                started_at=node.started_at,
                finished_at=node.finished_at,
            )
            for node in sorted(self._nodes.values(), key=lambda n: n.order)
        )

    def register(
        self,
        child_id: str,
        *,
        parent_id: str | None = None,
        task: str | None = None,
        name: str | None = None,
        role: str | None = None,
    ) -> int:
        """Register a sub-agent and return its delegation depth."""
        if child_id in self._nodes:
            msg = f"sub-agent {child_id!r} already registered"
            raise ValueError(msg)
        if parent_id is None:
            depth = 1
        else:
            parent = self._nodes.get(parent_id)
            if parent is None:
                raise UnknownSubagentParent(f"unknown parent sub-agent {parent_id!r}")
            depth = parent.depth + 1
        if depth > self.max_depth:
            raise SubagentDepthExceeded(child_id, parent_id, depth, self.max_depth)
        self._next_order += 1
        self._nodes[child_id] = _TreeNode(
            child_id,
            parent_id,
            task,
            depth,
            self._next_order,
            name=name,
            role=role,
        )
        return depth

    def mark_done(
        self,
        child_id: str,
        *,
        status: Literal["done", "failed", "cancelled"] = "done",
    ) -> None:
        """Mark a sub-agent finished; idempotent, wakes tree waiters."""
        node = self._nodes.get(child_id)
        if node is None:
            raise KeyError(child_id)
        if node.done:
            return
        node.done = True
        node.status = status
        node.finished_at = time.monotonic()
        for waiter in self._waiters:
            waiter.set_result(None)
        self._waiters.clear()

    def active_descendants(self, root_id: str) -> tuple[str, ...]:
        """Not-yet-done sub-agents below ``root_id``, in registration order.

        An unregistered ``root_id`` names the tree root itself, so nodes
        registered with ``parent_id=None`` are its children.
        """
        frontier: set[str | None] = {root_id if root_id in self._nodes else None}
        pending = []
        for node in sorted(self._nodes.values(), key=lambda n: n.order):
            if node.parent_id in frontier:
                frontier.add(node.child_id)
                if not node.done:
                    pending.append(node.child_id)
        return tuple(pending)

    async def wait_for_tree_work(
        self, root_id: str, *, timeout: float | None = None
    ) -> TreeWaitResult:
        """Wait until no active sub-agent remains below ``root_id``; on
        ``timeout`` return the still-pending ids. Cancellation is propagated."""
        loop = asyncio.get_running_loop()
        deadline = None if timeout is None else loop.time() + timeout
        while True:
            pending = self.active_descendants(root_id)
            if not pending:
                return TreeWaitResult(complete=True)
            waiter: asyncio.Future[None] = loop.create_future()
            self._waiters.add(waiter)
            remaining = None if deadline is None else max(0.0, deadline - loop.time())
            try:
                await asyncio.wait_for(waiter, remaining)
            except TimeoutError:
                return TreeWaitResult(False, self.active_descendants(root_id), True)
            finally:
                self._waiters.discard(waiter)


@dataclass(frozen=True)
class SubagentOutput:
    """Result of a sub-agent run that carried an ``output_schema``."""

    text: str
    seal: StructuredOutputSeal
    child_id: str = ""
    depth: int = 0
    commit: SealCommitResult = field(
        default_factory=lambda: SealCommitResult(SealState.OPEN)
    )

    @property
    def value(self) -> BaseModel | None:
        return self.seal.value

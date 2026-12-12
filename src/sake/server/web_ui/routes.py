"""REST + SSE routes over injected control-plane dependencies."""

from __future__ import annotations

import asyncio
import json
import re
import secrets
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from http import HTTPStatus as H
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel

from sake.agent.harness import Question
from sake.server.web_ui.gateway import HttpError, HttpRequest, Response
from sake.server.web_ui.sse import SseBroker
from sake.server.web_ui.static import ROUTES as STATIC_ROUTES
from sake.server.web_ui.storage import (
    eval_summaries,
    json_files,
    jsonl_tail,
    loads_json,
    read_json,
    swarm_snapshot,
)
from sake.session.query import SessionQuery
from sake.swarm.service import SwarmService


class EvolveActionHandler(Protocol):
    async def approve(self, proposal_id: str) -> object: ...
    async def reject(self, proposal_id: str, reason: str) -> object: ...
    async def rollback(self, revision_id: str) -> object: ...
    async def check_drift(self) -> list[dict[str, Any]]: ...


@runtime_checkable
class ApprovalResolver(Protocol):
    async def __call__(self, request_id: str, decision: str) -> bool: ...
    def pending(self) -> list[dict[str, Any]]: ...


@dataclass
class ControlPlaneDeps:
    session_query: SessionQuery
    eval_runs_dir: Path
    evolution_root: Path
    swarm_service: SwarmService | None = None
    evolve_handler: EvolveActionHandler | None = None
    approval_resolver: (
        ApprovalResolver | Callable[[str, str], Awaitable[bool]] | None
    ) = None
    event_broker: SseBroker | None = None
    swarm_dir: Path | None = None
    workspace: Path | None = None


class PendingApprovals:
    """Approval gate usable both as ``AgentHost.ask_user`` and ``approval_resolver``."""

    def __init__(self, broker: SseBroker) -> None:
        self._broker = broker
        self._pending: dict[str, tuple[dict[str, Any], asyncio.Future[str]]] = {}

    def pending(self) -> list[dict[str, Any]]:
        return [info for info, _ in self._pending.values()]

    async def ask(self, question: Question) -> str:
        request_id = secrets.token_urlsafe(8)
        info: dict[str, Any] = {
            "request_id": request_id,
            "prompt": question.prompt,
            "options": [option.model_dump() for option in question.options],
        }
        future: asyncio.Future[str] = asyncio.get_running_loop().create_future()
        self._pending[request_id] = (info, future)
        self._broker.publish({"type": "approval.pending", **info})
        try:
            return await asyncio.shield(future)
        except asyncio.CancelledError:
            self._broker.publish(
                {"type": "approval.cancelled", "request_id": request_id}
            )
            raise
        finally:
            self._pending.pop(request_id, None)

    async def __call__(self, request_id: str, decision: str) -> bool:
        entry = self._pending.get(request_id)
        if entry is None or entry[1].done():
            return False
        allowed = sorted(option["value"] for option in entry[0]["options"])
        if decision not in allowed:
            raise HttpError(H.BAD_REQUEST, f"decision must be one of {allowed}")
        entry[1].set_result(decision)
        self._broker.publish(
            {
                "type": "approval.resolved",
                "request_id": request_id,
                "decision": decision,
            }
        )
        return True


class Router:
    """Dispatches ``HttpRequest`` to handlers; owns no transport."""

    bound = "127.0.0.1:0"

    def __init__(self, deps: ControlPlaneDeps) -> None:
        self.deps = deps
        self.broker = deps.event_broker or SseBroker()
        self.approvals = PendingApprovals(self.broker)
        self._unsubscribe: Any = None
        ident = r"(?P<value>[A-Za-z0-9_.-]+)"
        trace = r"(?P<session_id>[A-Za-z0-9_.-]+)/trace/(?P<entry_id>[0-9]+)"
        self._table = [
            ("POST", "/api/sessions/rebuild", self.sessions_rebuild),
            ("GET", "/api/sessions/stats", self.sessions_stats),
            ("GET", "/api/sessions/search", self.sessions_search),
            ("GET", f"/api/sessions/{trace}", self.session_trace),
            ("GET", "/api/eval/runs", self.eval_runs),
            ("GET", f"/api/eval/runs/{ident}", self.eval_run),
            ("GET", "/api/evolve/proposals", self.evolve_proposals),
            ("GET", "/api/evolve/ledger", self.evolve_ledger),
            ("GET", "/api/evolve/drift", self.evolve_drift),
            (
                "POST",
                f"/api/evolve/proposals/{ident}/(?P<action>approve|reject)",
                self.evolve_action,
            ),
            ("POST", f"/api/evolve/rollback/{ident}", self.evolve_action),
            ("GET", "/api/swarm/status", self.swarm_status),
            ("GET", "/api/swarm/board", self.swarm_board),
            ("GET", "/api/approvals", self.approvals_list),
            ("POST", f"/api/approvals/{ident}", self.approval_resolve),
            ("GET", "/api/health", self.health),
            ("GET", "/api/events", self.events),
            *STATIC_ROUTES,
        ]

    async def start(self) -> None:
        if (service := self.deps.swarm_service) is not None:
            self._unsubscribe = service.notifier.subscribe(self._on_swarm_event)

    async def _on_swarm_event(self, notification: Any) -> None:
        self.broker.publish({"type": "swarm", **notification.model_dump()})

    async def stop(self) -> None:
        if self._unsubscribe is not None:
            self._unsubscribe()

    async def dispatch(self, request: HttpRequest) -> Response:
        for method, pattern, handler in self._table:
            match = re.fullmatch(pattern, request.path)
            if match is None:
                continue
            if request.method != method:
                raise HttpError(
                    H.METHOD_NOT_ALLOWED, f"{request.method} {request.path}"
                )
            return await handler(request, **match.groupdict())
        raise HttpError(H.NOT_FOUND, f"no route: {request.path}")

    async def health(self, request: HttpRequest, **_) -> Response:
        return _json(
            {"status": "ok", "bound": self.bound, "workspace": self.deps.workspace}
        )

    async def sessions_rebuild(self, request: HttpRequest, **_) -> Response:
        return _json({"indexed": await self.deps.session_query.rebuild()})

    async def sessions_stats(self, request: HttpRequest, **_) -> Response:
        session_id = request.query.get("session_id")
        stats = await self.deps.session_query.stats(session_id=session_id)
        if session_id is not None and stats.session_count == 0:
            raise HttpError(H.NOT_FOUND, f"unknown session: {session_id}")
        return _json(stats)

    async def sessions_search(self, request: HttpRequest, **_) -> Response:
        result = await self.deps.session_query.search(
            request.query.get("q", ""),
            session_id=request.query.get("session_id") or None,
            limit=_int(request, "limit", 20),
        )
        return _json(result)

    async def session_trace(self, request: HttpRequest, **ids: str) -> Response:
        try:
            node = await self.deps.session_query.trace_event(
                ids["session_id"], int(ids["entry_id"])
            )
        except (FileNotFoundError, KeyError) as exc:
            raise HttpError(H.NOT_FOUND, str(exc)) from None
        return _json(node)

    async def eval_runs(self, request: HttpRequest, **_) -> Response:
        return _json(await asyncio.to_thread(eval_summaries, self.deps.eval_runs_dir))

    async def eval_run(self, request: HttpRequest, value: str, **_) -> Response:
        run_dir = self.deps.eval_runs_dir / value
        report = await read_json(run_dir / "report.json")
        if report is None:
            raise HttpError(H.NOT_FOUND, f"unknown eval run: {value}")
        return _json({"report": report, "diff": await read_json(run_dir / "diff.json")})

    async def _artifact(self, loader: Any, name: str) -> Response:
        return _json(await asyncio.to_thread(loader, self.deps.evolution_root / name))

    async def evolve_proposals(self, request: HttpRequest, **_) -> Response:
        return await self._artifact(json_files, "proposals")

    async def evolve_ledger(self, request: HttpRequest, **_) -> Response:
        return await self._artifact(jsonl_tail, "ledger.jsonl")

    async def evolve_drift(self, request: HttpRequest, **_) -> Response:
        handler = self.deps.evolve_handler
        drift = await handler.check_drift() if handler is not None else None
        return _json({"available": handler is not None, "drift": drift})

    async def evolve_action(
        self, request: HttpRequest, value: str, **parts: str
    ) -> Response:
        action = parts.get("action", "rollback")
        reason = [_body_json(request).get("reason", "")] if action == "reject" else []
        return await self._evolve_action(action, value, *reason)

    async def _evolve_action(self, action: str, value: str, *extra: str) -> Response:
        handler = self.deps.evolve_handler
        if handler is None:
            raise HttpError(H.CONFLICT, "no evolve handler is attached")
        result = await getattr(handler, action)(value, *extra)
        self.broker.publish({"type": f"evolve.{action}", "id": value})
        return _json({"ok": True, "result": result})

    async def swarm_status(self, request: HttpRequest, **_) -> Response:
        view = await self._swarm_view()
        return _json({key: value for key, value in view.items() if key != "messages"})

    async def swarm_board(self, request: HttpRequest, **_) -> Response:
        since = _int(request, "since", 0)
        view = await self._swarm_view()
        newer = [m for m in view["messages"] if m["seq"] > since]
        return _json({"since": since, "messages": newer})

    async def _swarm_view(self) -> dict[str, Any]:
        service = self.deps.swarm_service
        if service is None:
            snapshot = await asyncio.to_thread(swarm_snapshot, self.deps.swarm_dir)
            return _view(False, 0, snapshot.members, snapshot.messages)
        return _view(
            True,
            service.roster.live_worker_count(),
            service.roster.members(),
            service.board.messages,
        )

    async def approvals_list(self, request: HttpRequest, **_) -> Response:
        resolver = self.deps.approval_resolver
        pending = resolver.pending() if isinstance(resolver, ApprovalResolver) else []
        return _json({"pending": pending})

    async def approval_resolve(self, request: HttpRequest, value: str, **_) -> Response:
        resolver = self.deps.approval_resolver
        decision = str(_body_json(request).get("decision", ""))
        if resolver is None or not await resolver(value, decision):
            raise HttpError(H.NOT_FOUND, f"no pending approval: {value}")
        return _json({"ok": True, "request_id": value})

    async def events(self, request: HttpRequest, **_) -> Response:
        return Response(stream=self.broker.stream(), content_type="text/event-stream")


def _view(
    active: bool, live: int, members: list[Any], board: list[Any]
) -> dict[str, Any]:
    return {
        "swarm_id": members[0].swarm_id if members else None,
        "active": active,
        "live_workers": live,
        "members": [member.model_dump(mode="json") for member in members],
        "messages": [message.model_dump(mode="json") for message in board],
    }


def _int(request: HttpRequest, name: str, default: int) -> int:
    raw = request.query.get(name, "")
    if raw and not raw.isdigit():
        raise HttpError(H.BAD_REQUEST, f"{name} must be a non-negative integer")
    return int(raw or default)


def _body_json(request: HttpRequest) -> dict[str, Any]:
    data = loads_json(request.body.decode("utf-8", "replace") or "{}")
    if not isinstance(data, dict):
        raise HttpError(H.BAD_REQUEST, "JSON body must be an object")
    return data


def _json(payload: object) -> Response:
    data = (
        payload.model_dump(mode="json") if isinstance(payload, BaseModel) else payload
    )
    return Response(body=json.dumps(data, ensure_ascii=False, default=str).encode())

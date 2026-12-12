"""Web Control Plane: real loopback TCP end-to-end HTTP/SSE/auth tests."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from sake.agent.harness import Choice, Question
from sake.cli import app
from sake.server.web_ui import serve_control_plane
from sake.server.web_ui.gateway import WebUiChannel
from sake.server.web_ui.routes import ControlPlaneDeps, Router
from sake.server.web_ui.sse import SseBroker
from sake.session import FileTapeStore
from sake.session.query import SessionQuery

runner = CliRunner()


@dataclass
class FakeEvolve:
    calls: list[tuple[str, ...]] = field(default_factory=list)

    async def approve(self, proposal_id: str) -> object:
        self.calls.append(("approve", proposal_id))
        return {"revision_id": "rev-1"}

    async def reject(self, proposal_id: str, reason: str) -> object:
        self.calls.append(("reject", proposal_id, reason))
        return {"rejected": proposal_id}

    async def rollback(self, revision_id: str) -> object:
        self.calls.append(("rollback", revision_id))
        return {"restored": revision_id}

    async def check_drift(self) -> list[dict[str, Any]]:
        return [{"kind": "pass_rate_drop", "delta": -0.2}]


@dataclass
class Rig:
    port: int
    token: str
    handler: FakeEvolve
    broker: SseBroker
    router: Router
    session_id: str


@asynccontextmanager
async def _serve(tmp_path: Path, *, evolve: bool = True) -> AsyncIterator[Rig]:
    sessions = tmp_path / "sessions"
    store = FileTapeStore(sessions)
    record = store.create(cwd=tmp_path, profile="openai", model="gpt-4o", title="T")
    record.tape.append_user("deploy the payment service")
    query = SessionQuery(sessions)
    await query.rebuild()
    _write_eval_artifacts(tmp_path)
    _write_evolution_artifacts(tmp_path)
    handler, broker = FakeEvolve(), SseBroker()
    router = Router(
        ControlPlaneDeps(
            session_query=query,
            eval_runs_dir=tmp_path / "eval" / "runs",
            evolution_root=tmp_path / "evolution",
            evolve_handler=handler if evolve else None,
            event_broker=broker,
            workspace=tmp_path,
        )
    )
    channel = WebUiChannel(
        router, port=0, on_bound=lambda bound: setattr(router, "bound", bound)
    )
    stop = asyncio.Event()
    task = asyncio.create_task(channel.start(stop))
    while channel.port == 0:
        await asyncio.sleep(0)
    try:
        yield Rig(channel.port, channel.token, handler, broker, router, record.meta.id)
    finally:
        stop.set()
        await task


def _write_eval_artifacts(root: Path) -> None:
    report = {
        "run_id": "run-b",
        "suite_name": "golden",
        "overall_pass_rate": 0.9,
        "tool_error_rate": 0.1,
        "case_summaries": [{"case_id": "c1", "group": "golden", "pass_rate": 1.0}],
    }
    for run_id in ("run-a", "run-b"):
        (root / "eval" / "runs" / run_id).mkdir(parents=True)
    (root / "eval" / "runs" / "run-a" / "report.json").write_text(
        json.dumps({"run_id": "run-a", "overall_pass_rate": 0.5})
    )
    (root / "eval" / "runs" / "run-b" / "report.json").write_text(json.dumps(report))
    (root / "eval" / "runs" / "run-b" / "diff.json").write_text(
        json.dumps({"baseline_run_id": "run-a", "golden_regressions": []})
    )
    (root / "eval" / "runs" / "run-c").mkdir()
    (root / "eval" / "runs" / "run-c" / "report.json").write_text("{broken")


def _write_evolution_artifacts(root: Path) -> None:
    (root / "evolution" / "proposals").mkdir(parents=True)
    (root / "evolution" / "proposals" / "p1.json").write_text(
        json.dumps({"proposal_id": "p1", "status": "pending", "tier": "Lesson"})
    )
    (root / "evolution" / "proposals" / "broken.json").write_text("nope")
    (root / "evolution" / "ledger.jsonl").write_text(
        '{"kind": "proposal", "proposal_id": "p1"}\nnot json\n'
        '{"kind": "promoted", "revision_id": "rev-1"}\n'
    )


async def _request(
    rig: Rig,
    method: str,
    path: str,
    *,
    token: str | None = None,
    host: str | None = None,
    body: dict[str, Any] | None = None,
) -> tuple[int, dict[str, str], Any]:
    reader, writer = await asyncio.open_connection("127.0.0.1", rig.port)
    headers = [f"Host: {host or f'127.0.0.1:{rig.port}'}"]
    if token is not None:
        headers.append(f"X-Sake-Token: {token}")
    payload = json.dumps(body).encode() if body is not None else b""
    if payload:
        headers.append("Content-Type: application/json")
    headers.append(f"Content-Length: {len(payload)}")
    writer.write(
        (f"{method} {path} HTTP/1.1\r\n" + "\r\n".join(headers) + "\r\n\r\n").encode()
        + payload
    )
    await writer.drain()
    raw = await asyncio.wait_for(reader.read(), timeout=5)
    writer.close()
    await writer.wait_closed()
    head, _, response_body = raw.partition(b"\r\n\r\n")
    lines = head.decode().split("\r\n")
    parsed: dict[str, str] = {}
    for line in lines[1:]:
        if ": " in line:
            key, value = line.split(": ", 1)
            parsed[key] = value
    content_type = parsed.get("Content-Type", "")
    data: Any = response_body
    if content_type.startswith("application/json"):
        data = json.loads(response_body)
    return int(lines[0].split(" ")[1]), parsed, data


async def test_server_binds_loopback_and_reports_health(tmp_path: Path) -> None:
    async with _serve(tmp_path) as rig:
        status, _, data = await _request(rig, "GET", "/api/health")
        assert status == 200
        assert data == {
            "status": "ok",
            "bound": f"127.0.0.1:{rig.port}",
            "workspace": str(tmp_path),
        }
        status, headers, _ = await _request(
            rig, "GET", "/api/health", host=f"localhost:{rig.port}"
        )
        assert (status, headers["Content-Type"].startswith("application/json")) == (
            200,
            True,
        )


@pytest.mark.parametrize(
    "host",
    [
        "evil.example.com",
        "127.0.0.1.evil.com",
        "192.168.1.10:80",
        "127.0.0.1:evil",
        "127.0.0.1:",
    ],
)
async def test_host_header_dns_rebinding_is_rejected(tmp_path: Path, host: str) -> None:
    async with _serve(tmp_path) as rig:
        status, _, data = await _request(rig, "GET", "/api/health", host=host)
        assert (status, data) == (403, {"error": "host rejected"})


async def test_post_without_or_with_wrong_token_is_forbidden(tmp_path: Path) -> None:
    async with _serve(tmp_path) as rig:
        for token in (None, "wrong-token", ""):
            status, _, data = await _request(
                rig, "POST", "/api/evolve/proposals/p1/approve", token=token, body={}
            )
            assert (status, data) == (403, {"error": "token rejected"})
        assert rig.handler.calls == []


async def test_token_in_query_param_authorizes_post(tmp_path: Path) -> None:
    async with _serve(tmp_path) as rig:
        status, _, data = await _request(
            rig, "POST", f"/api/evolve/rollback/rev-1?token={rig.token}", body={}
        )
        assert (status, data["ok"]) == (200, True)
        assert rig.handler.calls == [("rollback", "rev-1")]


async def test_evolve_actions_reach_handler_with_valid_token(tmp_path: Path) -> None:
    async with _serve(tmp_path) as rig:
        ok = {"ok": True}
        status, _, data = await _request(
            rig, "POST", "/api/evolve/proposals/p1/approve", token=rig.token, body={}
        )
        assert (status, data) == (200, {**ok, "result": {"revision_id": "rev-1"}})
        status, _, data = await _request(
            rig,
            "POST",
            "/api/evolve/proposals/p1/reject",
            token=rig.token,
            body={"reason": "flaky"},
        )
        assert (status, data["ok"]) == (200, True)
        status, _, data = await _request(
            rig, "POST", "/api/evolve/rollback/rev-1", token=rig.token, body={}
        )
        assert (status, data) == (200, {**ok, "result": {"restored": "rev-1"}})
        assert rig.handler.calls == [
            ("approve", "p1"),
            ("reject", "p1", "flaky"),
            ("rollback", "rev-1"),
        ]


async def test_evolve_actions_without_handler_conflict(tmp_path: Path) -> None:
    async with _serve(tmp_path, evolve=False) as rig:
        status, _, data = await _request(
            rig, "POST", "/api/evolve/proposals/p1/approve", token=rig.token, body={}
        )
        assert (status, data) == (409, {"error": "no evolve handler is attached"})
        status, _, data = await _request(rig, "GET", "/api/evolve/drift")
        assert data == {"available": False, "drift": None}


async def test_evolve_reads_proposals_ledger_and_drift(tmp_path: Path) -> None:
    async with _serve(tmp_path) as rig:
        _, _, proposals = await _request(rig, "GET", "/api/evolve/proposals")
        assert proposals == [
            {"proposal_id": "p1", "status": "pending", "tier": "Lesson"}
        ]
        _, _, ledger = await _request(rig, "GET", "/api/evolve/ledger")
        assert ledger == [
            {"kind": "promoted", "revision_id": "rev-1"},
            {"kind": "proposal", "proposal_id": "p1"},
        ]
        _, _, drift = await _request(rig, "GET", "/api/evolve/drift")
        assert drift == {
            "available": True,
            "drift": [{"kind": "pass_rate_drop", "delta": -0.2}],
        }


async def test_session_endpoints_return_query_dtos(tmp_path: Path) -> None:
    async with _serve(tmp_path) as rig:
        _, _, stats = await _request(rig, "GET", "/api/sessions/stats")
        assert (stats["session_count"], stats["session_id"]) == (1, None)
        _, _, stats = await _request(
            rig, "GET", f"/api/sessions/stats?session_id={rig.session_id}"
        )
        assert stats["session_id"] == rig.session_id
        status, _, _ = await _request(rig, "GET", "/api/sessions/stats?session_id=nope")
        assert status == 404

        _, _, result = await _request(rig, "GET", "/api/sessions/search?q=payment")
        assert result["total"] == 1
        hit = result["hits"][0]
        assert (hit["session_id"], hit["kind"]) == (rig.session_id, "user")
        _, _, result = await _request(
            rig, "GET", "/api/sessions/search?q=payment&session_id=zzz"
        )
        assert result["hits"] == []
        status, _, _ = await _request(rig, "GET", "/api/sessions/search?q=x&limit=abc")
        assert status == 400

        _, _, node = await _request(
            rig, "GET", f"/api/sessions/{rig.session_id}/trace/{hit['entry_id']}"
        )
        assert (node["entry_id"], node["source_entry_ids"]) == (hit["entry_id"], [])
        assert node["kind"] == "user"
        status, _, _ = await _request(
            rig, "GET", f"/api/sessions/{rig.session_id}/trace/99"
        )
        assert status == 404

        status, _, data = await _request(
            rig, "POST", "/api/sessions/rebuild", token=rig.token, body={}
        )
        assert (status, data) == (200, {"indexed": 1})
        status, _, _ = await _request(rig, "POST", "/api/sessions/rebuild")
        assert status == 403


async def test_eval_runs_list_and_detail(tmp_path: Path) -> None:
    async with _serve(tmp_path) as rig:
        _, _, runs = await _request(rig, "GET", "/api/eval/runs")
        assert [run["run_id"] for run in runs] == ["run-b", "run-a"]
        assert runs[0]["overall_pass_rate"] == 0.9
        _, _, detail = await _request(rig, "GET", "/api/eval/runs/run-b")
        assert detail["report"]["run_id"] == "run-b"
        assert detail["diff"]["baseline_run_id"] == "run-a"
        _, _, detail = await _request(rig, "GET", "/api/eval/runs/run-a")
        assert detail["diff"] is None
        status, _, _ = await _request(rig, "GET", "/api/eval/runs/missing")
        assert status == 404
        status, _, _ = await _request(rig, "GET", "/api/eval/runs/..%2F..%2Fetc")
        assert status == 404


async def test_swarm_endpoints_without_swarm(tmp_path: Path) -> None:
    async with _serve(tmp_path) as rig:
        _, _, status = await _request(rig, "GET", "/api/swarm/status")
        assert status == {
            "swarm_id": None,
            "active": False,
            "live_workers": 0,
            "members": [],
        }
        _, _, board = await _request(rig, "GET", "/api/swarm/board?since=0")
        assert board == {"since": 0, "messages": []}


async def test_index_and_static_assets_are_served(tmp_path: Path) -> None:
    async with _serve(tmp_path) as rig:
        status, headers, body = await _request(rig, "GET", f"/?token={rig.token}")
        assert status == 200
        assert headers["Content-Type"].startswith("text/html")
        assert f"sake_token={rig.token}" in headers["Set-Cookie"]
        assert b"<html" in body and b"/static/app.js" in body
        for path, kind in (
            ("/static/style.css", "text/css"),
            ("/static/app.js", "text/javascript"),
        ):
            status, headers, body = await _request(rig, "GET", path)
            assert (status, headers["Content-Type"].startswith(kind)) == (200, True)
            assert body
        _, headers, _ = await _request(rig, "GET", "/")
        assert "Set-Cookie" not in headers


async def test_unknown_route_and_method_mismatch(tmp_path: Path) -> None:
    async with _serve(tmp_path) as rig:
        status, _, data = await _request(rig, "GET", "/api/nope")
        assert (status, data) == (404, {"error": "no route: /api/nope"})
        status, _, data = await _request(
            rig, "DELETE", "/api/health", token=rig.token, body={}
        )
        assert (status, data["error"]) == (405, "DELETE /api/health")
        status, _, data = await _request(
            rig, "POST", "/api/approvals/abc", token=rig.token, body={"decision": 1}
        )
        assert status == 404


async def test_pending_approvals_round_trip(tmp_path: Path) -> None:
    async with _serve(tmp_path) as rig:
        gate = rig.router.approvals
        rig.router.deps.approval_resolver = gate
        question = Question(
            prompt="run rm -rf?",
            options=[
                Choice(label="Allow", value="allow"),
                Choice(label="Deny", value="deny"),
            ],
        )
        asking = asyncio.create_task(gate.ask(question))
        await asyncio.sleep(0)
        _, _, data = await _request(rig, "GET", "/api/approvals")
        request_id = data["pending"][0]["request_id"]
        assert data["pending"][0]["options"][0]["value"] == "allow"

        status, _, _ = await _request(
            rig,
            "POST",
            f"/api/approvals/{request_id}",
            token=rig.token,
            body={"decision": "maybe"},
        )
        assert status == 400
        status, _, data = await _request(
            rig,
            "POST",
            f"/api/approvals/{request_id}",
            token=rig.token,
            body={"decision": "allow"},
        )
        assert (status, data) == (200, {"ok": True, "request_id": request_id})
        assert await asyncio.wait_for(asking, timeout=5) == "allow"
        assert gate.pending() == []
        status, _, _ = await _request(
            rig,
            "POST",
            f"/api/approvals/{request_id}",
            token=rig.token,
            body={"decision": "allow"},
        )
        assert status == 404


async def test_sse_streams_events_and_cleans_up_on_disconnect(
    tmp_path: Path,
) -> None:
    async with _serve(tmp_path) as rig:
        reader, writer = await asyncio.open_connection("127.0.0.1", rig.port)
        writer.write(
            (f"GET /api/events HTTP/1.1\r\nHost: 127.0.0.1:{rig.port}\r\n\r\n").encode()
        )
        await writer.drain()
        head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=5)
        assert b"200" in head.split(b"\r\n")[0]
        assert b"text/event-stream" in head
        assert await asyncio.wait_for(reader.readline(), timeout=5) == b": connected\n"
        await asyncio.wait_for(reader.readline(), timeout=5)

        for _ in range(50):
            if rig.broker.subscriber_count == 1:
                break
            await asyncio.sleep(0.01)
        rig.broker.publish({"type": "probe", "n": 1})
        assert await asyncio.wait_for(reader.readline(), timeout=5) == b"event: probe\n"
        assert (
            await asyncio.wait_for(reader.readline(), timeout=5)
            == b'data: {"type": "probe", "n": 1}\n'
        )

        writer.close()
        await writer.wait_closed()
        for _ in range(200):
            if rig.broker.subscriber_count == 0:
                break
            await asyncio.sleep(0.01)
        assert rig.broker.subscriber_count == 0


async def test_shutdown_cancels_active_sse_stream_promptly(tmp_path: Path) -> None:
    async with _serve(tmp_path) as rig:
        reader, writer = await asyncio.open_connection("127.0.0.1", rig.port)
        writer.write(
            (f"GET /api/events HTTP/1.1\r\nHost: 127.0.0.1:{rig.port}\r\n\r\n").encode()
        )
        await writer.drain()
        await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=5)
        assert await asyncio.wait_for(reader.readline(), timeout=5) == b": connected\n"
        assert rig.broker.subscriber_count == 1
        broker = rig.broker
    writer.close()
    await writer.wait_closed()
    assert broker.subscriber_count == 0


def test_cli_ui_command_serves_control_plane(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: dict[str, Any] = {}

    async def fake_serve(workspace: Path, **kwargs: Any) -> None:
        calls.update(workspace=workspace, **kwargs)

    monkeypatch.setattr("sake.server.web_ui.serve_control_plane", fake_serve)
    result = runner.invoke(
        app,
        ["ui", "--port", "9123", "--workspace", str(tmp_path), "--no-open"],
    )
    assert result.exit_code == 0, result.output
    assert calls["workspace"] == tmp_path.resolve()
    assert calls["port"] == 9123
    assert calls["open_browser"] is False
    assert calls["swarm_dir"] is None


async def test_serve_control_plane_prints_tokenized_url_and_stops(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    lines: list[str] = []
    opened: list[str] = []
    monkeypatch.setattr("builtins.print", lambda text, **_: lines.append(text))
    monkeypatch.setattr("webbrowser.open", lambda url: opened.append(url) or True)
    original = WebUiChannel.start

    async def stopping_start(self: WebUiChannel, stop_event: asyncio.Event) -> None:
        task = asyncio.create_task(original(self, stop_event))
        await asyncio.sleep(0.05)
        stop_event.set()
        await task

    monkeypatch.setattr(WebUiChannel, "start", stopping_start)
    await serve_control_plane(tmp_path, port=0, open_browser=True)
    assert len(lines) == 1
    assert lines[0].startswith("sake ui listening on http://127.0.0.1:")
    assert ":0/" not in lines[0]
    assert "token=" in lines[0]
    assert opened == [lines[0].removeprefix("sake ui listening on ")]

"""Append-only harness run logging."""

import json
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from sake.capability.workflow import HarnessPhase


class RunLogger:
    """Write structured run artifacts under `.sake/runs`."""

    def __init__(self, repo_root: Path, run_id: str | None = None) -> None:
        self.run_id = run_id or _new_run_id()
        self.run_dir = repo_root / ".sake" / "runs" / self.run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.events_path = self.run_dir / "events.jsonl"

    def event(
        self,
        phase: HarnessPhase,
        action: str,
        status: str,
        summary: str,
        **data: object,
    ) -> None:
        """Append one structured event."""
        payload = {
            "time": datetime.now(UTC).isoformat(),
            "run_id": self.run_id,
            "phase": phase.value,
            "action": action,
            "status": status,
            "summary": summary,
            **data,
        }
        with self.events_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, sort_keys=True) + "\n")

    def write_text(self, name: str, content: str) -> Path:
        """Write a bounded named artifact for the run."""
        path = self.run_dir / name
        path.write_text(content, encoding="utf-8")
        return path


def _new_run_id() -> str:
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"{timestamp}-{uuid4().hex[:8]}"

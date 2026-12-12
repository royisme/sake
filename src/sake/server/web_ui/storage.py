"""Read-only loaders for eval runs, evolution artifacts, and persisted swarms."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator
from contextlib import suppress
from pathlib import Path
from typing import Any

from sake.swarm.persistence import SwarmSnapshot
from sake.swarm.service import SwarmService

LEDGER_TAIL = 500
REPORT_FIELDS = (
    "suite_name",
    "created_at",
    "model",
    "overall_pass_rate",
    "tool_error_rate",
    "total_cost_usd",
)


async def read_json(path: Path) -> Any:
    def read() -> Any:
        with suppress(OSError, json.JSONDecodeError):
            return json.loads(path.read_text(encoding="utf-8"))
        return None

    return await asyncio.to_thread(read)


def json_files(directory: Path) -> list[dict[str, Any]]:
    """Every JSON object file directly under ``directory``; malformed files skipped."""
    return [
        data
        for path in sorted(_glob(directory, "*.json"))
        if isinstance((data := _load(path)), dict)
    ]


def jsonl_tail(path: Path) -> list[dict[str, Any]]:
    """Newest-first object rows from the last ``LEDGER_TAIL`` lines."""
    rows = [
        loads_json(line) for line in reversed(_read(path).splitlines()[-LEDGER_TAIL:])
    ]
    return [row for row in rows if isinstance(row, dict)]


def eval_summaries(runs_dir: Path) -> list[dict[str, Any]]:
    """One summary per ``<run_id>/report.json``, newest run first."""
    runs = []
    for report_path in sorted(_glob(runs_dir, "*/report.json"), reverse=True):
        if isinstance(report := _load(report_path), dict):
            summary = {key: report.get(key) for key in REPORT_FIELDS}
            runs.append({"run_id": report_path.parent.name, **summary})
    return runs


def swarm_snapshot(swarm_dir: Path | None) -> SwarmSnapshot:
    if swarm_dir is None:
        return SwarmSnapshot()
    with suppress(OSError):
        return SwarmService.inspect_readonly(swarm_dir)
    return SwarmSnapshot()


def _glob(directory: Path, pattern: str) -> Iterator[Path]:
    return directory.glob(pattern) if directory.is_dir() else iter(())


def _load(path: Path) -> Any:
    return loads_json(_read(path))


def _read(path: Path) -> str:
    with suppress(OSError):
        return path.read_text(encoding="utf-8")
    return ""


def loads_json(text: str) -> Any:
    """``json.loads`` returning ``None`` for malformed input."""
    with suppress(json.JSONDecodeError):
        return json.loads(text)
    return None

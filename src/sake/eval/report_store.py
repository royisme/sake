"""Asynchronous filesystem persistence and trend queries for evaluation reports."""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ValidationError

from sake.eval.checks import resolve_within
from sake.eval.metrics import diff_reports
from sake.eval.models import BaselineDiff, EvalReport

_SAFE_RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_REPORT_FILENAME = "report.json"
_DIFF_FILENAME = "diff.json"


class EvalTrendPoint(BaseModel):
    """Lightweight JSON trend summary for one persisted evaluation run."""

    run_id: str
    suite_name: str
    created_at: datetime
    model: str | None = None
    profile: str | None = None
    overall_pass_rate: float
    avg_steps: float
    total_cost_usd: float
    tool_error_rate: float


def _validate_run_id(run_id: str) -> str:
    if not _SAFE_RUN_ID.fullmatch(run_id) or ".." in run_id:
        raise ValueError(f"Invalid run_id: {run_id!r}")
    return run_id


def _utc_timestamp(value: datetime) -> datetime:
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def _sanitize_json_value(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        if math.isnan(value):
            return "NaN"
        return "Infinity" if value > 0 else "-Infinity"
    if isinstance(value, dict):
        return {k: _sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_sanitize_json_value(item) for item in value]
    return value


def _serialize_model(model: BaseModel) -> str:
    payload = _sanitize_json_value(model.model_dump(mode="json"))
    text = json.dumps(
        payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False
    )
    return text + "\n"


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with tmp.open("w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _to_trend_point(report: EvalReport) -> EvalTrendPoint:
    return EvalTrendPoint(
        run_id=report.run_id,
        suite_name=report.suite_name,
        created_at=report.created_at,
        model=report.model,
        profile=report.profile,
        overall_pass_rate=report.overall_pass_rate,
        avg_steps=report.avg_steps,
        total_cost_usd=report.total_cost_usd,
        tool_error_rate=report.tool_error_rate,
    )


class FileEvalReportStore:
    """Async filesystem store for ``EvalReport`` and ``BaselineDiff`` artifacts."""

    def __init__(self, runs_dir: Path) -> None:
        self.runs_dir = Path(runs_dir)
        self._lock = asyncio.Lock()

    def _run_dir(self, run_id: str) -> Path:
        safe_id = _validate_run_id(run_id)
        return resolve_within(self.runs_dir, safe_id)

    async def save_report(
        self, report: EvalReport, *, diff: BaselineDiff | None = None
    ) -> Path:
        """Persist ``report`` and optional ``diff`` atomically under ``runs_dir``."""
        run_dir = self._run_dir(report.run_id)
        report_payload = _serialize_model(report)
        diff_payload = _serialize_model(diff) if diff is not None else None
        async with self._lock:
            return await asyncio.to_thread(
                self._save_sync, run_dir, report_payload, diff_payload
            )

    async def load_report(self, run_id: str) -> EvalReport:
        """Load a persisted ``EvalReport`` by ``run_id``."""
        report_path = self._run_dir(run_id) / _REPORT_FILENAME
        return await asyncio.to_thread(self._load_report_sync, report_path)

    async def load_diff(self, run_id: str) -> BaselineDiff | None:
        """Load the persisted ``BaselineDiff`` for ``run_id`` if present."""
        diff_path = self._run_dir(run_id) / _DIFF_FILENAME
        return await asyncio.to_thread(self._load_diff_sync, diff_path)

    async def list_runs(
        self, *, suite_name: str | None = None, limit: int = 50
    ) -> list[EvalTrendPoint]:
        """List persisted runs newest-first, optionally filtered by ``suite_name``."""
        if limit <= 0:
            return []
        reports = await asyncio.to_thread(self._scan_reports_sync, suite_name)
        reports.sort(
            key=lambda item: (_utc_timestamp(item.created_at), item.run_id),
            reverse=True,
        )
        return [_to_trend_point(item) for item in reports[:limit]]

    async def latest_baseline(
        self, suite_name: str, *, exclude_run_id: str | None = None
    ) -> EvalReport | None:
        """Return the most recent persisted report for ``suite_name``."""
        reports = await asyncio.to_thread(self._scan_reports_sync, suite_name)
        candidates = [
            item
            for item in reports
            if exclude_run_id is None or item.run_id != exclude_run_id
        ]
        if not candidates:
            return None
        return max(
            candidates,
            key=lambda item: (_utc_timestamp(item.created_at), item.run_id),
        )

    async def compare_with_latest(self, report: EvalReport) -> BaselineDiff | None:
        """Diff ``report`` against the latest prior run of the same suite."""
        baseline = await self.latest_baseline(
            report.suite_name, exclude_run_id=report.run_id
        )
        if baseline is None:
            return None
        return diff_reports(baseline, report)

    def _save_sync(
        self, run_dir: Path, report_payload: str, diff_payload: str | None
    ) -> Path:
        # Write diff.json before report.json so readers never see a report missing diff.
        if diff_payload is not None:
            _atomic_write_text(run_dir / _DIFF_FILENAME, diff_payload)
        report_path = run_dir / _REPORT_FILENAME
        _atomic_write_text(report_path, report_payload)
        return report_path

    def _load_report_sync(self, report_path: Path) -> EvalReport:
        return EvalReport.model_validate_json(report_path.read_text(encoding="utf-8"))

    def _load_diff_sync(self, diff_path: Path) -> BaselineDiff | None:
        if not diff_path.is_file():
            return None
        return BaselineDiff.model_validate_json(diff_path.read_text(encoding="utf-8"))

    def _scan_reports_sync(self, suite_name: str | None) -> list[EvalReport]:
        if not self.runs_dir.is_dir():
            return []
        reports: list[EvalReport] = []
        for entry in self.runs_dir.iterdir():
            if not entry.is_dir() or not _SAFE_RUN_ID.fullmatch(entry.name):
                continue
            if ".." in entry.name:
                continue
            report_path = entry / _REPORT_FILENAME
            if not report_path.is_file():
                continue
            try:
                report = EvalReport.model_validate_json(
                    report_path.read_text(encoding="utf-8")
                )
            except (OSError, ValidationError):
                continue
            if suite_name is not None and report.suite_name != suite_name:
                continue
            reports.append(report)
        return reports

"""Five-field cron parsing plus the bookkeeping the scheduler persists.

``CronExpression`` is pure UTC over ``minute hour day month weekday``
(``*``, ``*/n``, ``a-b``, ``a,b``, ``a-b/n``). ``SchedulerStateStore`` keeps
``last_fired_at`` / ``next_due_at`` per job, so a restart applies its misfire
policy instead of blindly replaying the backlog.
"""

from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

_HORIZON_DAYS = 366 * 8
_BOUNDS = ((0, 59), (0, 23), (1, 31), (1, 12), (0, 7))
_LABELS = ("minute", "hour", "day", "month", "weekday")


def _field(spec: str, low: int, high: int, label: str) -> frozenset[int]:
    """Every value one field matches, expanded from its ``/`` step and list."""
    values: set[int] = set()
    for part in spec.split(","):
        base, _, raw_step = part.partition("/")
        step = int(raw_step) if raw_step else 1
        if step < 1:
            raise ValueError(f"cron {label} step must be positive: {part!r}")
        if base == "*":
            start, end = low, high
        elif "-" in base:
            raw_start, _, raw_end = base.partition("-")
            start, end = int(raw_start), int(raw_end)
        else:
            start = int(base)
            end = high if step > 1 else start
        if not low <= start <= end <= high:
            raise ValueError(f"cron {label} out of range: {part!r}")
        values.update(range(start, end + 1, step))
    if not values:
        raise ValueError(f"cron {label} matches nothing: {spec!r}")
    return frozenset(values)


@dataclass(frozen=True)
class CronExpression:
    """A parsed expression; ``next_fire`` is pure and UTC-anchored.

    Classic cron day rule: when day-of-month and weekday are both restricted a
    day matches either field, otherwise only the restricted one applies.
    """

    expr: str
    minutes: frozenset[int]
    hours: frozenset[int]
    days: frozenset[int]
    months: frozenset[int]
    weekdays: frozenset[int]
    loose_days: bool

    @classmethod
    def parse(cls, expr: str) -> CronExpression:
        fields = expr.split()
        if len(fields) != 5:
            raise ValueError(f"cron needs 5 fields: {expr!r}")
        parsed = [
            _field(spec, low, high, label)
            for spec, (low, high), label in zip(fields, _BOUNDS, _LABELS, strict=True)
        ]
        minute, hour, day, month, weekday = parsed
        return cls(
            expr.strip(),
            minute,
            hour,
            day,
            month,
            frozenset(0 if value == 7 else value for value in weekday),
            fields[2] != "*" and fields[4] != "*",
        )

    def next_fire(self, after: datetime) -> datetime:
        """The first matching minute strictly after ``after``."""
        tz = after.tzinfo
        start = (after.astimezone(UTC) if tz is not None else after).replace(
            tzinfo=None, second=0, microsecond=0
        ) + timedelta(minutes=1)
        for offset in range(_HORIZON_DAYS):
            day = start.date() + timedelta(days=offset)
            if day.month in self.months and self._day_matches(day):
                fired = self._first_in_day(day, start)
                if fired is not None:
                    if tz is None:
                        return fired
                    return fired.replace(tzinfo=UTC).astimezone(tz)
        raise ValueError(f"cron never fires within {_HORIZON_DAYS} days: {self.expr!r}")

    def _day_matches(self, day: date) -> bool:
        month_day = day.day in self.days
        weekday = (day.weekday() + 1) % 7 in self.weekdays
        return (month_day or weekday) if self.loose_days else month_day and weekday

    def _first_in_day(self, day: date, start: datetime) -> datetime | None:
        for hour in sorted(self.hours):
            for minute in sorted(self.minutes):
                candidate = datetime(day.year, day.month, day.day, hour, minute)
                if candidate >= start:
                    return candidate
        return None


@dataclass(frozen=True)
class JobState:
    """Persisted firing bookkeeping for one job, both fields UTC."""

    last_fired_at: datetime | None = None
    next_due_at: datetime | None = None


class SchedulerStateStore:
    """Per-job cron bookkeeping in one atomically-replaced JSON file."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.states: dict[str, JobState] = {}

    async def load(self) -> dict[str, JobState]:
        """Read the file into ``states``; an absent or corrupt file reads empty."""
        raw = await asyncio.to_thread(self._read)
        self.states = {
            str(name): JobState(
                _parse(item.get("last_fired_at")), _parse(item.get("next_due_at"))
            )
            for name, item in raw.items()
            if isinstance(item, dict)
        }
        return self.states

    async def save(self) -> None:
        """Atomically replace the file with ``states``."""
        payload = {
            name: {
                "last_fired_at": _iso(state.last_fired_at),
                "next_due_at": _iso(state.next_due_at),
            }
            for name, state in self.states.items()
        }
        await asyncio.to_thread(self._write, payload)

    def _read(self) -> dict[str, Any]:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return raw if isinstance(raw, dict) else {}

    def _write(self, payload: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, self.path)


def _iso(moment: datetime | None) -> str | None:
    return moment.astimezone(UTC).isoformat() if moment is not None else None


def _parse(raw: object) -> datetime | None:
    if not isinstance(raw, str):
        return None
    try:
        return datetime.fromisoformat(raw)
    except ValueError:
        return None

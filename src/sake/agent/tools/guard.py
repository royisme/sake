"""Mechanism-only tool call guards: repeat reminders and file version checks."""

import hashlib
import json
import os
import stat
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from sake.agent.tools.policy import PolicyDecision
from sake.agent.tools.types import ToolResult

NOT_OBSERVED = "FS_NOT_OBSERVED"
VERSION_CONFLICT = "FS_VERSION_CONFLICT"

_REMINDERS = (
    "The `{tool}` call with these exact arguments has now returned {count} times.",
    "The `{tool}` call with these exact arguments has now returned {count} times. "
    "Retrying it unchanged will not change the outcome: change the arguments or "
    "switch approach.",
    "The `{tool}` call with these exact arguments has now returned {count} times. "
    "Final warning: one more identical call will trip the hard loop gate.",
)


def canonical_args_sha256(arguments: Any) -> str:
    canonical = json.dumps(
        arguments, sort_keys=True, default=str, separators=(",", ":")
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _reminder(tool_name: str, count: int, level: int) -> str:
    text = _REMINDERS[min(level, len(_REMINDERS) - 1)].format(
        tool=tool_name, count=count
    )
    return f"<system-reminder>{text}</system-reminder>"


class RepeatToolGuard:
    """Count identical ``(tool_name, arguments)`` calls and nag at thresholds."""

    def __init__(self, thresholds: Sequence[int] = (3, 5, 8)) -> None:
        self.thresholds = tuple(sorted(thresholds))
        self._counts: dict[str, int] = {}

    def observe(self, tool_name: str, arguments: Any) -> int:
        key = f"{tool_name}\x00{canonical_args_sha256(arguments)}"
        count = self._counts.get(key, 0) + 1
        self._counts[key] = count
        return count

    def apply(self, result: ToolResult, count: int) -> ToolResult:
        if count < 2:
            return result
        metadata = {**result.metadata, "repeat_count": count}
        content = result.content
        if count in self.thresholds:
            metadata["repeat_reminder"] = True
            content += "\n\n" + _reminder(
                result.tool_name, count, self.thresholds.index(count)
            )
        return result.model_copy(update={"content": content, "metadata": metadata})

    def reset(self) -> None:
        self._counts.clear()


def _version(path: str) -> tuple[int, int] | None:
    try:
        info = os.stat(path)
    except OSError:
        return None
    if not stat.S_ISREG(info.st_mode):
        return None
    return info.st_mtime_ns, info.st_size


def _normalize(path: str | Path) -> str:
    return str(Path(path).resolve())


def _denial(reason: str, error_code: str) -> PolicyDecision:
    return PolicyDecision(
        allowed=False, reason=reason, metadata={"error_code": error_code}
    )


class FileObservationGuard:
    """Track ``(mtime_ns, size)`` of files the agent read or wrote."""

    def __init__(self) -> None:
        self._versions: dict[str, tuple[int, int]] = {}

    def record_read(self, path: str | Path) -> None:
        self._refresh(path)

    def record_write(self, path: str | Path) -> None:
        self._refresh(path)

    def check_write(
        self, path: str | Path, *, allow_create: bool
    ) -> PolicyDecision | None:
        """Return the denial for writing an unobserved or stale-seen file."""
        key = _normalize(path)
        observed = self._versions.get(key)
        if observed is None:
            if allow_create and not os.path.exists(key):
                return None
            if os.path.isdir(key):
                return None
            return _denial("file was not read before being written", NOT_OBSERVED)
        current = _version(key)
        if current is not None and current != observed:
            return _denial("file changed since it was last read", VERSION_CONFLICT)
        return None

    def _refresh(self, path: str | Path) -> None:
        key = _normalize(path)
        version = _version(key)
        if version is None:
            self._versions.pop(key, None)
        else:
            self._versions[key] = version

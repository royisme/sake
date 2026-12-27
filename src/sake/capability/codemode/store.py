"""Branch-scoped ``store``/``load`` persistence folded from the tape."""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from typing import Any

from sake.capability.tools.ptc import PtcError

METADATA_KEY = "codemode_store"
MAX_KEY_BYTES = 256
MAX_VALUE_BYTES = 256 * 1024
MAX_TOTAL_BYTES = 1024 * 1024


def _json_copy(value: Any) -> Any:
    return json.loads(json.dumps(value, allow_nan=False))


def fold_store(tape: Any) -> dict[str, Any]:
    """Fold committed ``run_code`` store updates along the tape lineage."""
    state: dict[str, Any] = {}
    if tape is None:
        return state
    lineage = tape.lineage() if callable(getattr(tape, "lineage", None)) else []
    for entry in lineage:
        if (
            getattr(entry, "kind_value", str(getattr(entry, "kind", "")))
            != "tool_result"
        ):
            continue
        payload = entry.payload if isinstance(entry.payload, dict) else {}
        if payload.get("tool_name") != "run_code" or payload.get("status") != "ok":
            continue
        meta = payload.get("metadata")
        if not isinstance(meta, dict):
            continue
        updates = meta.get(METADATA_KEY)
        if not isinstance(updates, dict):
            continue
        for key in updates.get("del") or []:
            if isinstance(key, str):
                state.pop(key, None)
        sets = updates.get("set")
        if isinstance(sets, dict):
            for key, value in sets.items():
                state[str(key)] = copy.deepcopy(value)
    return state


def _encoded_size(value: Any) -> int:
    return len(json.dumps(value, allow_nan=False).encode("utf-8"))


def validate_store_updates(
    updates: dict[str, Any], current: dict[str, Any]
) -> dict[str, Any]:
    """Validate staged ``set``/``del`` against caps; return normalized form."""
    if not isinstance(updates, dict):
        raise PtcError("PTC_STORE_LIMIT", "store updates must be an object")
    sets = updates.get("set") or {}
    deletes = updates.get("del") or []
    if not isinstance(sets, dict) or not isinstance(deletes, list):
        raise PtcError("PTC_STORE_LIMIT", "store updates require 'set'/'del' shape")
    normalized_sets: dict[str, Any] = {}
    for key, value in sets.items():
        if not isinstance(key, str) or not key:
            raise PtcError("PTC_STORE_LIMIT", "store keys must be non-empty strings")
        if len(key.encode("utf-8")) > MAX_KEY_BYTES:
            raise PtcError(
                "PTC_STORE_LIMIT",
                f"store key exceeds {MAX_KEY_BYTES} bytes",
            )
        try:
            copied = _json_copy(value)
        except (TypeError, ValueError) as exc:
            raise PtcError(
                "PTC_STORE_LIMIT", f"store value for {key!r} is not JSON: {exc}"
            ) from exc
        size = _encoded_size(copied)
        if size > MAX_VALUE_BYTES:
            raise PtcError(
                "PTC_STORE_LIMIT",
                f"store value for {key!r} is {size} bytes (max {MAX_VALUE_BYTES})",
            )
        normalized_sets[key] = copied
    normalized_dels: list[str] = []
    for key in deletes:
        if (
            not isinstance(key, str)
            or not key
            or len(key.encode("utf-8")) > MAX_KEY_BYTES
        ):
            raise PtcError(
                "PTC_STORE_LIMIT",
                "store 'del' entries must be non-empty strings "
                f"<= {MAX_KEY_BYTES} bytes",
            )
        normalized_dels.append(key)
    merged = dict(current)
    for key in normalized_dels:
        merged.pop(key, None)
    merged.update(normalized_sets)
    total = _encoded_size(merged)
    if total > MAX_TOTAL_BYTES:
        raise PtcError(
            "PTC_STORE_LIMIT",
            f"store total is {total} bytes (max {MAX_TOTAL_BYTES})",
        )
    result: dict[str, Any] = {}
    if normalized_sets:
        result["set"] = normalized_sets
    if normalized_dels:
        result["del"] = normalized_dels
    delta_bytes = _encoded_size(result)
    if delta_bytes > MAX_TOTAL_BYTES:
        raise PtcError(
            "PTC_STORE_LIMIT",
            f"store update delta is {delta_bytes} bytes (max {MAX_TOTAL_BYTES})",
        )
    return result


class TapeStoreBridge:
    """``PtcStoreBridge`` backed by a live tape getter (never stale)."""

    def __init__(self, get_tape: Callable[[], Any]) -> None:
        self._get_tape = get_tape

    def snapshot(self) -> dict[str, Any]:
        """Return the current folded store from the live tape."""
        return fold_store(self._get_tape())

    def validate_updates(
        self, updates: dict[str, Any], current: dict[str, Any]
    ) -> dict[str, Any]:
        """Validate staged updates against the run-start snapshot."""
        return validate_store_updates(updates, current)

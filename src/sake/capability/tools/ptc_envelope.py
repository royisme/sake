"""Compact ``run_code`` result envelope and its channel metadata."""

from __future__ import annotations

import hashlib
import json
from typing import Any

CHANNELS_KEY = "codemode_channels"


def _dump(value: Any) -> str:
    text = json.dumps(value, ensure_ascii=False)
    return text.encode("utf-8", errors="replace").decode("utf-8")


def build_envelope(
    result: dict[str, Any], inspects: list[dict[str, Any]]
) -> tuple[str, dict[str, Any]]:
    """Return the envelope text and where its evidence channel (stdout) sits.

    ``raw_stdout_offset``/``raw_stdout_length`` count characters of the stdout JSON
    literal in the full, pre-spill envelope. They hold only for text whose SHA-256
    is ``envelope_sha256``: anything else was truncated or redacted on the way.
    """
    value, texts = result.get("value"), result.get("texts") or []
    stdout = result.get("stdout") or ""
    conclusion: dict[str, Any] = {"return": value}
    if texts:
        conclusion["texts"] = texts
    if inspects:
        conclusion["inspect"] = inspects
    text = head = _dump(conclusion)
    channels: dict[str, Any] = {
        "has_return": value is not None,
        "has_texts": bool(texts),
        "conclusion_bytes": len(head.encode("utf-8")),
        "stdout_bytes": len(stdout.encode("utf-8", errors="replace")),
        "stdout_truncated": result.get("stdout_truncated") is True,
    }
    if stdout:
        literal = _dump(stdout)
        prefix = f'{head[:-1]}, "stdout": '
        text = f"{prefix}{literal}}}"
        channels["raw_stdout_offset"] = len(prefix)
        channels["raw_stdout_length"] = len(literal)
    channels["envelope_sha256"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return text, channels

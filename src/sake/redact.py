"""Leaf secret redaction shared by logging, telemetry, evolution, and memory."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

REDACTED = "[REDACTED]"
SECRET_KEYS = frozenset(
    {
        "api_key",
        "apikey",
        "x-api-key",
        "authorization",
        "token",
        "access_token",
        "refresh_token",
        "secret",
        "password",
        "client_secret",
    }
)

_TEXT_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]+?"
            r"-----END [A-Z ]*PRIVATE KEY-----"
        ),
        REDACTED,
    ),
    (re.compile(r"(Authorization:\s*Bearer\s+)\S+", re.IGNORECASE), r"\1" + REDACTED),
    (re.compile(r"(Bearer\s+)\S+", re.IGNORECASE), r"\1" + REDACTED),
    (re.compile(r"(x-api-key:\s*)\S+", re.IGNORECASE), r"\1" + REDACTED),
    (
        re.compile(
            r"(api_key=|token=|secret=|password=)"
            r"(\"[^\"]+\"|'[^']+'|[^\s,&}\"']+)",
            re.IGNORECASE,
        ),
        r"\1" + REDACTED,
    ),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), REDACTED),
    (
        re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_\w{22,})\b"),
        REDACTED,
    ),
    (re.compile(r"\bxox[abposr]-[\w-]+"), REDACTED),
    (re.compile(r"\bAIza[\w-]{35}"), REDACTED),
    (re.compile(r"\beyJ[\w-]+\.[\w-]+\.[\w-]+"), REDACTED),
    (re.compile(r"\bsk-[A-Za-z0-9_-]{8,}"), REDACTED),
)


def redact_text(text: str) -> str:
    """Return ``text`` with known secret tokens and credential fields redacted."""
    for pattern, replacement in _TEXT_PATTERNS:
        text = pattern.sub(replacement, text)
    return text


def redact_secrets(value: Any) -> Any:
    """Return ``value`` with secret keys or tokens replaced by ``[REDACTED]``."""
    if isinstance(value, Mapping):
        return {
            (redact_text(k) if isinstance(k, str) else k): (
                REDACTED
                if isinstance(k, str)
                and k.lower() in SECRET_KEYS
                and isinstance(v, str)
                and v
                else redact_secrets(v)
            )
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [redact_secrets(item) for item in value]
    return redact_text(value) if isinstance(value, str) else value

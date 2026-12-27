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


_PEM_MARKER_RE = re.compile(r"-----(BEGIN|END) [^-]+-----")
_SECRET_KEY_ALT = "|".join(
    re.escape(key) for key in sorted(SECRET_KEYS, key=len, reverse=True)
)
_SECRET_QUOTED_START_RE = re.compile(
    rf"(?:(?P<kq>[\"'])(?:{_SECRET_KEY_ALT})(?P=kq)|(?:{_SECRET_KEY_ALT}))"
    r"\s*[=:]\s*(?P<vq>[\"'])",
    re.IGNORECASE,
)


def _find_closing_quote(text: str, start: int, quote: str) -> int | None:
    i = start
    length = len(text)
    while i < length:
        ch = text[i]
        if ch == "\\":
            i += 2
            continue
        if ch == quote:
            return i
        i += 1
    return None


def _unescaped_quote_positions(text: str, quote: str) -> list[int]:
    positions: list[int] = []
    i = 0
    length = len(text)
    while i < length:
        ch = text[i]
        if ch == "\\":
            i += 2
            continue
        if ch == quote:
            if (
                quote == "'"
                and 0 < i < length - 1
                and text[i - 1].isalpha()
                and text[i + 1].isalpha()
            ):
                i += 1
                continue
            positions.append(i)
        i += 1
    return positions


_SECRET_KEY_WINDOW = 64


class SecretQuoteTracker:
    """Incremental tracker for whether a stream offset is inside a quoted secret."""

    def __init__(
        self,
        *,
        active_quote: str | None = None,
        escaped: bool = False,
        carry: str = "",
    ) -> None:
        self.active_quote = active_quote
        self._escaped = escaped
        self._carry = carry

    def copy(self) -> SecretQuoteTracker:
        return SecretQuoteTracker(
            active_quote=self.active_quote,
            escaped=self._escaped,
            carry=self._carry,
        )

    def feed(self, text: str) -> None:
        if not text:
            return
        data = self._carry + text if self.active_quote is None else text
        self._carry = ""
        lowered = data.lower()
        has_key = any(key in lowered for key in SECRET_KEYS)
        pos = 0
        while pos < len(data):
            if self.active_quote is None:
                match = _SECRET_QUOTED_START_RE.search(data, pos) if has_key else None
                if match is None:
                    self._carry = data[max(pos, len(data) - _SECRET_KEY_WINDOW) :]
                    return
                self.active_quote = match.group("vq")
                pos = match.end()
            elif self._escaped:
                self._escaped = False
                pos += 1
            else:
                idx = data.find(self.active_quote, pos)
                if idx == -1:
                    self._escaped = _trailing_backslash_parity(data, pos)
                    return
                if not _trailing_backslash_parity(data, pos, idx):
                    self.active_quote = None
                pos = idx + 1


def _trailing_backslash_parity(text: str, start: int, end: int | None = None) -> bool:
    idx = (len(text) if end is None else end) - 1
    count = 0
    while idx >= start and text[idx] == "\\":
        count += 1
        idx -= 1
    return count % 2 == 1


def _unclosed_secret_quote_before(text: str) -> str | None:
    tracker = SecretQuoteTracker()
    tracker.feed(text)
    return tracker.active_quote


def _is_truncated_trailing_assignment(line: str, quote_pos: int) -> bool:
    if line.endswith("\n"):
        return False
    before = line[:quote_pos].rstrip()
    after = line[quote_pos + 1 :].strip()
    return bool(before) and before[-1] in ("=", ":") and bool(after)


def _trim_head_to_safe_boundary(head: str) -> str:
    if not head:
        return ""
    if not head.endswith("\n"):
        nl = head.rfind("\n")
        head = "" if nl == -1 else head[: nl + 1]
    open_begins: list[int] = []
    for match in _PEM_MARKER_RE.finditer(head):
        if match.group(1) == "BEGIN":
            open_begins.append(match.start())
        elif open_begins:
            open_begins.pop()
    if open_begins:
        line_start = head.rfind("\n", 0, open_begins[0])
        head = "" if line_start == -1 else head[: line_start + 1]
    pos = 0
    while True:
        match = _SECRET_QUOTED_START_RE.search(head, pos)
        if match is None:
            break
        close_idx = _find_closing_quote(head, match.end(), match.group("vq"))
        if close_idx is None:
            line_start = head.rfind("\n", 0, match.start())
            head = "" if line_start == -1 else head[: line_start + 1]
            break
        pos = close_idx + 1
    return head


def _trim_tail_to_safe_boundary(
    tail: str,
    *,
    tail_in_secret_quote: str | None = None,
    tail_quote_known: bool = False,
) -> str:
    if not tail:
        return ""
    nl = tail.find("\n")
    if nl == -1:
        return ""
    first_line = tail[:nl]
    tail = tail[nl + 1 :]
    if not tail:
        return ""
    active_quote = tail_in_secret_quote
    if active_quote is not None:
        close_in_first = _find_closing_quote(first_line, 0, active_quote)
        if close_in_first is not None:
            active_quote = _unclosed_secret_quote_before(
                first_line[close_in_first + 1 :]
            )
    else:
        active_quote = _unclosed_secret_quote_before(first_line)
    trimmed_known_quote = tail_quote_known or active_quote is not None
    while active_quote is not None:
        close_idx = _find_closing_quote(tail, 0, active_quote)
        if close_idx is None:
            return ""
        end_nl = tail.find("\n", close_idx)
        if end_nl == -1:
            return ""
        active_quote = _unclosed_secret_quote_before(tail[close_idx + 1 : end_nl])
        tail = tail[end_nl + 1 :]
        if not tail:
            return ""
    open_depth = 0
    orphan_end: int | None = None
    for match in _PEM_MARKER_RE.finditer(tail):
        if match.group(1) == "BEGIN":
            open_depth += 1
        elif open_depth > 0:
            open_depth -= 1
        else:
            orphan_end = match.end()
    if orphan_end is not None:
        end_nl = tail.find("\n", orphan_end)
        tail = "" if end_nl == -1 else tail[end_nl + 1 :]
    if not tail:
        return ""
    if tail_in_secret_quote is None and not trimmed_known_quote:
        first_open = _SECRET_QUOTED_START_RE.search(tail)
        prefix = tail[: first_open.start()] if first_open is not None else tail
        orphan_quote: int | None = None
        for quote in ('"', "'"):
            offset = 0
            for line in prefix.splitlines(keepends=True):
                positions = _unescaped_quote_positions(line, quote)
                if len(positions) % 2 == 1 and not _is_truncated_trailing_assignment(
                    line, positions[0]
                ):
                    pos = offset + positions[0]
                    if orphan_quote is None or pos > orphan_quote:
                        orphan_quote = pos
                    break
                offset += len(line)
        if orphan_quote is not None:
            end_nl = tail.find("\n", orphan_quote)
            tail = "" if end_nl == -1 else tail[end_nl + 1 :]
    return tail


def sanitize_head_tail_cut(
    head: str,
    tail: str,
    base_omitted: int = 0,
    *,
    tail_in_secret_quote: str | None = None,
    tail_quote_known: bool = False,
) -> tuple[str, str, int]:
    """Drop partial lines, unclosed PEM blocks, and split quoted secrets at a cut."""
    clean_head = _trim_head_to_safe_boundary(head)
    clean_tail = _trim_tail_to_safe_boundary(
        tail,
        tail_in_secret_quote=tail_in_secret_quote,
        tail_quote_known=tail_quote_known,
    )
    dropped = (len(head.encode("utf-8")) - len(clean_head.encode("utf-8"))) + (
        len(tail.encode("utf-8")) - len(clean_tail.encode("utf-8"))
    )
    return clean_head, clean_tail, base_omitted + dropped


def join_head_tail(head: str, tail: str, marker: str) -> str:
    """Join sanitized head and tail slices around an omission marker."""
    parts: list[str] = []
    if head:
        parts.append(head.rstrip("\n"))
    parts.append(marker)
    if tail:
        parts.append(tail.lstrip("\n"))
    return "\n".join(parts)


def safe_head_tail_trim(
    text: str,
    max_bytes: int,
    *,
    head_ratio: float = 0.6,
    marker_template: str = "[... {omitted} bytes omitted ...]",
) -> str:
    """Trim ``text`` to ``max_bytes`` without splitting lines or PEM blocks."""
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    head_budget = int(max_bytes * head_ratio)
    tail_budget = max_bytes - head_budget
    head_raw = encoded[:head_budget].decode("utf-8", errors="ignore")
    tail_bytes = encoded[-tail_budget:] if tail_budget else b""
    tail_raw = tail_bytes.decode("utf-8", errors="ignore")
    prefix_full = (
        encoded[: len(encoded) - len(tail_bytes)].decode("utf-8", errors="ignore")
        if tail_bytes
        else ""
    )
    tail_quote = _unclosed_secret_quote_before(prefix_full) if tail_bytes else None
    base_omitted = (
        len(encoded) - len(head_raw.encode("utf-8")) - len(tail_raw.encode("utf-8"))
    )
    clean_head, clean_tail, omitted = sanitize_head_tail_cut(
        head_raw,
        tail_raw,
        base_omitted,
        tail_in_secret_quote=tail_quote,
        tail_quote_known=True,
    )
    return join_head_tail(
        clean_head, clean_tail, marker_template.format(omitted=omitted)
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

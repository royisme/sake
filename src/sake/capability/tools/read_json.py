"""Pure-Python jq-subset evaluator and paginated JSON/JSONL reader for `read`."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, quote

from sake.agent.tools.types import ToolExecutionError, ToolOutput
from sake.capability.tools.utils import cap_text

DEFAULT_JSON_LIMIT = 20
MAX_JSON_LIMIT = 500
MAX_JSON_INPUT_BYTES = 16 * 1024 * 1024
_UTF8_BOM = b"\xef\xbb\xbf"
_JSON_QUERY_KEYS = frozenset({"q", "query", "limit", "offset", "raw", "compact"})
_TOKEN_RE = re.compile(
    r'\."([^"]+)"|\.([A-Za-z_][A-Za-z0-9_-]*)|\.?\[\s*\]|\.?\[(-?\d*):(-?\d*)\]|\.?\[(-?\d+)\]'
)
_CMP_RE = re.compile(r"^(.+?)\s*(==|!=|<=|>=|<|>)\s*(.+)$")


def is_json_query_params(query: str) -> bool:
    """Return True when ``query`` carries at least one recognized JSON selector key."""
    pairs = parse_qsl(query, keep_blank_values=True)
    if not pairs:
        return False
    return any(k in _JSON_QUERY_KEYS for k, _ in pairs)


def looks_like_json_file(path: Path) -> bool:
    """Return True for JSON-named files or files starting with { or [."""
    name = path.name.lower()
    if any(
        name.endswith(ext) or f"{ext}." in name
        for ext in (".json", ".jsonl", ".ndjson")
    ):
        return True
    try:
        with path.open("rb") as fh:
            head = fh.read(512)
    except OSError:
        return False
    if head.startswith(_UTF8_BOM):
        head = head[len(_UTF8_BOM) :]
    stripped = head.lstrip()
    return stripped.startswith((b"{", b"["))


def _parse_bool(raw: str | None) -> bool:
    if raw is None:
        return False
    return raw.strip().lower() in ("1", "true", "yes")


def _parse_int(raw: str | None, name: str, *, default: int, minimum: int) -> int:
    if raw is None or raw == "":
        return default
    try:
        val = int(raw)
    except ValueError as exc:
        raise ToolExecutionError(f"invalid integer for '{name}': {raw}") from exc
    if val < minimum:
        raise ToolExecutionError(f"'{name}' must be >= {minimum}, got {val}")
    return val


def _split_pipes(expr: str) -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    quote_ch: str | None = None
    escape = False
    for ch in expr:
        if escape:
            buf.append(ch)
            escape = False
            continue
        if quote_ch is not None:
            buf.append(ch)
            if ch == "\\":
                escape = True
            elif ch == quote_ch:
                quote_ch = None
            continue
        if ch in ('"', "'"):
            quote_ch = ch
            buf.append(ch)
        elif ch in "([":
            depth += 1
            buf.append(ch)
        elif ch in ")]":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch == "|" and depth == 0:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    parts.append("".join(buf).strip())
    return [p for p in parts if p]


def _eval_path_stage(value: Any, stage: str) -> list[Any]:
    if stage == ".":
        return [value]
    pos = 0
    items = [value]
    while pos < len(stage):
        match = _TOKEN_RE.match(stage, pos)
        if not match:
            raise ToolExecutionError(
                f"unsupported jq filter syntax near: {stage[pos:]}"
            )
        pos = match.end()
        qkey, key, s_start, s_end, idx = match.groups()
        next_items: list[Any] = []
        if qkey is not None or key is not None:
            field = qkey if qkey is not None else key
            for item in items:
                next_items.append(item.get(field) if isinstance(item, dict) else None)
        elif idx is not None:
            i = int(idx)
            for item in items:
                if isinstance(item, list) and -len(item) <= i < len(item):
                    next_items.append(item[i])
                else:
                    next_items.append(None)
        elif s_start is not None or s_end is not None:
            start = int(s_start) if s_start else None
            end = int(s_end) if s_end else None
            for item in items:
                if isinstance(item, (list, str)):
                    next_items.append(item[start:end])
                else:
                    next_items.append(None)
        else:
            for item in items:
                if isinstance(item, list):
                    next_items.extend(item)
                elif isinstance(item, dict):
                    next_items.extend(item.values())
                else:
                    raise ToolExecutionError(
                        f"cannot iterate over {type(item).__name__} in jq filter"
                    )
        items = next_items
    return items


def _eval_literal(raw: str, current: Any) -> Any:
    raw = raw.strip()
    if raw.startswith("."):
        vals = _eval_stage(current, raw)
        return vals[0] if vals else None
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ToolExecutionError(f"invalid literal in jq expression: {raw}") from exc


def _eval_condition(value: Any, cond: str) -> bool:
    cond = cond.strip()
    match = _CMP_RE.match(cond)
    if match:
        lhs_raw, op, rhs_raw = match.groups()
        lhs = _eval_literal(lhs_raw, value)
        rhs = _eval_literal(rhs_raw, value)
        if op == "==":
            return lhs == rhs
        if op == "!=":
            return lhs != rhs
        if lhs is None or rhs is None:
            return False
        if op == "<":
            return lhs < rhs
        if op == "<=":
            return lhs <= rhs
        if op == ">":
            return lhs > rhs
        return lhs >= rhs
    vals = _eval_expr(value, cond)
    return bool(vals and vals[0])


def _jq_type(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    return "object"


def _eval_stage(value: Any, stage: str) -> list[Any]:
    if stage == "keys":
        if isinstance(value, dict):
            return [sorted(value.keys())]
        if isinstance(value, list):
            return [list(range(len(value)))]
        raise ToolExecutionError("jq 'keys' requires an object or array")
    if stage == "values":
        if isinstance(value, dict):
            return [list(value.values())]
        if isinstance(value, list):
            return [value]
        return [value]
    if stage == "length":
        if value is None:
            return [0]
        if isinstance(value, (dict, list, str)):
            return [len(value)]
        raise ToolExecutionError("jq 'length' requires string, array, object, or null")
    if stage == "type":
        return [_jq_type(value)]
    if stage == "reverse" and isinstance(value, list):
        return [list(reversed(value))]
    if stage == "sort" and isinstance(value, list):
        return [sorted(value, key=lambda x: json.dumps(x, sort_keys=True))]
    if stage == "first" and isinstance(value, list):
        return [value[0] if value else None]
    if stage == "last" and isinstance(value, list):
        return [value[-1] if value else None]
    if stage.startswith("has(") and stage.endswith(")"):
        key = _eval_literal(stage[4:-1], value)
        return [isinstance(value, dict) and key in value]
    if stage.startswith("select(") and stage.endswith(")"):
        return [value] if _eval_condition(value, stage[7:-1]) else []
    if stage.startswith("map(") and stage.endswith(")"):
        if not isinstance(value, list):
            raise ToolExecutionError("jq 'map(...)' requires an array")
        inner = stage[4:-1].strip()
        out: list[Any] = []
        for elem in value:
            out.extend(_eval_expr(elem, inner))
        return [out]
    if stage.startswith("."):
        return _eval_path_stage(value, stage)
    raise ToolExecutionError(f"unsupported jq stage: {stage}")


def _eval_expr(value: Any, expr: str) -> list[Any]:
    stages = _split_pipes(expr or ".")
    items = [value]
    for stage in stages:
        next_items: list[Any] = []
        for item in items:
            next_items.extend(_eval_stage(item, stage))
        items = next_items
    return items


def _load_json_documents(path: Path) -> tuple[list[Any], bool]:
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise ToolExecutionError(f"cannot stat JSON file {path}: {exc}") from exc
    if size > MAX_JSON_INPUT_BYTES:
        limit_mib = MAX_JSON_INPUT_BYTES // (1024 * 1024)
        raise ToolExecutionError(f"JSON file exceeds {limit_mib} MiB query cap: {path}")
    raw = path.read_bytes()
    if raw.startswith(_UTF8_BOM):
        raw = raw[len(_UTF8_BOM) :]
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ToolExecutionError(f"file is not valid UTF-8: {path}") from exc
    stripped = text.strip()
    if not stripped:
        raise ToolExecutionError(f"JSON file is empty: {path}")
    try:
        return [json.loads(stripped)], False
    except json.JSONDecodeError as first_err:
        lines = [line for line in stripped.splitlines() if line.strip()]
        if len(lines) <= 1:
            raise ToolExecutionError(
                f"invalid JSON in {path}: {first_err}"
            ) from first_err
        docs: list[Any] = []
        for idx, line in enumerate(lines, 1):
            try:
                docs.append(json.loads(line))
            except json.JSONDecodeError as err:
                raise ToolExecutionError(
                    f"invalid JSONL on line {idx} of {path}: {err}"
                ) from err
        return docs, True


def _format_item(item: Any, *, raw: bool, compact: bool) -> str:
    if raw and isinstance(item, str):
        return item
    if compact:
        return json.dumps(item, ensure_ascii=False, separators=(",", ":"))
    return json.dumps(item, ensure_ascii=False, indent=2)


def read_json_query(path: Path, query: str, *, max_bytes: int) -> ToolOutput:
    """Execute a jq-subset filter with pagination against a JSON or JSONL file."""
    pairs = dict(parse_qsl(query, keep_blank_values=True))
    unknown = sorted(set(pairs) - _JSON_QUERY_KEYS)
    if unknown:
        raise ToolExecutionError(
            f"unknown JSON query parameter(s): {', '.join(unknown)}"
        )
    expr = pairs.get("q") or pairs.get("query") or "."
    has_page = "limit" in pairs or "offset" in pairs
    limit = min(
        MAX_JSON_LIMIT,
        _parse_int(pairs.get("limit"), "limit", default=DEFAULT_JSON_LIMIT, minimum=1),
    )
    offset = _parse_int(pairs.get("offset"), "offset", default=0, minimum=0)
    raw_mode = _parse_bool(pairs.get("raw"))
    compact = _parse_bool(pairs.get("compact"))

    docs, is_jsonl = _load_json_documents(path)
    results: list[Any] = []
    for doc in docs:
        results.extend(_eval_expr(doc, expr))

    footer = ""
    if (
        len(results) == 1
        and isinstance(results[0], list)
        and (has_page or len(results[0]) > limit)
    ):
        arr = results[0]
        total = len(arr)
        sliced = arr[offset : offset + limit]
        next_offset = offset + len(sliced)
        body = _format_item(sliced, raw=raw_mode, compact=compact)
        if next_offset < total:
            footer = _continuation(expr, limit, next_offset, total, raw_mode, compact)
    elif len(results) > 1 or is_jsonl or has_page:
        total = len(results)
        sliced = results[offset : offset + limit]
        next_offset = offset + len(sliced)
        body = "\n".join(
            _format_item(item, raw=raw_mode, compact=compact) for item in sliced
        )
        if next_offset < total:
            footer = _continuation(expr, limit, next_offset, total, raw_mode, compact)
    else:
        body = (
            _format_item(results[0], raw=raw_mode, compact=compact) if results else ""
        )

    text = f"{body}\n{footer}" if footer else body
    clipped, truncated = cap_text(text, max_bytes)
    return ToolOutput(
        content=clipped,
        metadata={
            "path": str(path),
            "query": expr,
            "truncated": truncated,
            "bytes": len(clipped.encode("utf-8")),
        },
    )


def _continuation(
    expr: str, limit: int, next_offset: int, total: int, raw: bool, compact: bool
) -> str:
    flags = ""
    if raw:
        flags += "&raw=true"
    if compact:
        flags += "&compact=true"
    encoded_q = quote(expr, safe=".[]|")
    return (
        f"[{next_offset}/{total} shown; append "
        f"?q={encoded_q}{flags}&limit={limit}&offset={next_offset} to continue]"
    )

"""Declarative JSON and YAML evaluation suite loader and validator."""

from __future__ import annotations

import asyncio
import importlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from sake.eval.models import EvalCase, EvalGroup, EvalSuite


def _parse_scalar(text: str) -> Any:
    s = text.strip()
    if s in ("null", "Null", "NULL", "~", ""):
        return None
    if s in ("true", "True", "TRUE"):
        return True
    if s in ("false", "False", "FALSE"):
        return False
    if (s.startswith('"') and s.endswith('"')) or (
        s.startswith("'") and s.endswith("'")
    ):
        if s.startswith('"'):
            return json.loads(s)
        return s[1:-1].replace("''", "'")
    if s.startswith("[") or s.startswith("{"):
        return json.loads(s)
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        return s


def _strip_yaml_comment(line: str) -> str:
    in_single = False
    in_double = False
    for idx, ch in enumerate(line):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif (
            ch == "#"
            and not in_single
            and not in_double
            and (idx == 0 or line[idx - 1].isspace())
        ):
            return line[:idx]
    return line


def _split_kv(text: str) -> tuple[str, str] | None:
    in_single = False
    in_double = False
    for idx, ch in enumerate(text):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif (
            ch == ":"
            and not in_single
            and not in_double
            and (idx + 1 == len(text) or text[idx + 1].isspace())
        ):
            return text[:idx].strip().strip("\"'"), text[idx + 1 :].strip()
    return None


def _tokenize_yaml(text: str) -> list[tuple[int, str]]:
    tokens: list[tuple[int, str]] = []
    for raw in text.splitlines():
        cleaned = _strip_yaml_comment(raw).rstrip()
        if not cleaned.strip() or cleaned.strip() in ("---", "..."):
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        tokens.append((indent, cleaned.strip()))
    return tokens


def _parse_yaml_block(
    lines: list[tuple[int, str]], pos: int, indent: int
) -> tuple[Any, int]:
    if pos >= len(lines):
        return None, pos
    if lines[pos][1].startswith("- ") or lines[pos][1] == "-":
        return _parse_yaml_list(lines, pos, indent)
    return _parse_yaml_dict(lines, pos, indent)


def _parse_yaml_list(
    lines: list[tuple[int, str]], pos: int, indent: int
) -> tuple[list[Any], int]:
    items: list[Any] = []
    while pos < len(lines) and lines[pos][0] == indent:
        cur_indent, content = lines[pos]
        if not (content == "-" or content.startswith("- ")):
            break
        rest = content[1:].strip()
        pos += 1
        if not rest:
            if pos < len(lines) and lines[pos][0] > cur_indent:
                val, pos = _parse_yaml_block(lines, pos, lines[pos][0])
                items.append(val)
            else:
                items.append(None)
            continue
        kv = _split_kv(rest)
        if kv is None:
            items.append(_parse_scalar(rest))
            continue
        item_dict: dict[str, Any] = {}
        key, val_text = kv
        if val_text in ("|", ">"):
            val, pos = _collect_block_scalar(
                lines, pos, cur_indent + 2, val_text == ">"
            )
            item_dict[key] = val
        elif val_text:
            item_dict[key] = _parse_scalar(val_text)
        elif pos < len(lines) and lines[pos][0] > cur_indent + 2:
            val, pos = _parse_yaml_block(lines, pos, lines[pos][0])
            item_dict[key] = val
        else:
            item_dict[key] = None
        if pos < len(lines) and lines[pos][0] > cur_indent:
            tail, pos = _parse_yaml_dict(lines, pos, lines[pos][0])
            item_dict.update(tail)
        items.append(item_dict)
    return items, pos


def _collect_block_scalar(
    lines: list[tuple[int, str]], pos: int, min_indent: int, folded: bool
) -> tuple[str, int]:
    collected: list[str] = []
    while pos < len(lines) and lines[pos][0] >= min_indent:
        collected.append(lines[pos][1])
        pos += 1
    return (" " if folded else "\n").join(collected), pos


def _parse_yaml_dict(
    lines: list[tuple[int, str]], pos: int, indent: int
) -> tuple[dict[str, Any], int]:
    mapping: dict[str, Any] = {}
    while pos < len(lines) and lines[pos][0] == indent:
        cur_indent, content = lines[pos]
        if content.startswith("- ") or content == "-":
            break
        kv = _split_kv(content)
        if kv is None:
            msg = f"Invalid YAML mapping line: {content!r}"
            raise ValueError(msg)
        key, val_text = kv
        pos += 1
        if val_text in ("|", ">"):
            val, pos = _collect_block_scalar(
                lines, pos, cur_indent + 1, val_text == ">"
            )
            mapping[key] = val
        elif val_text:
            mapping[key] = _parse_scalar(val_text)
        elif pos < len(lines) and lines[pos][0] > cur_indent:
            val, pos = _parse_yaml_block(lines, pos, lines[pos][0])
            mapping[key] = val
        else:
            mapping[key] = None
    return mapping, pos


def _load_yaml_text(text: str) -> Any:
    try:
        yaml_mod = importlib.import_module("yaml")
        return yaml_mod.safe_load(text)
    except ModuleNotFoundError:
        tokens = _tokenize_yaml(text)
        if not tokens:
            return {}
        data, _ = _parse_yaml_block(tokens, 0, tokens[0][0])
        return data


def parse_suite_text(
    text: str, *, fmt: str = "json", default_name: str = "suite"
) -> EvalSuite:
    """Parse and validate a declarative JSON or YAML evaluation suite."""
    raw = json.loads(text) if fmt == "json" else _load_yaml_text(text)
    if not isinstance(raw, dict):
        msg = "Eval suite root must be a mapping"
        raise ValueError(msg)
    if "name" not in raw and "suite" in raw:
        raw = {**raw, "name": raw["suite"]}
    raw.setdefault("name", default_name)
    suite = EvalSuite.model_validate(raw)
    seen: set[str] = set()
    for case in suite.cases:
        if not case.id.strip():
            msg = "EvalCase id must not be blank"
            raise ValueError(msg)
        if case.id in seen:
            msg = f"Duplicate EvalCase id: {case.id!r}"
            raise ValueError(msg)
        seen.add(case.id)
    return suite


def _load_suite_sync(path: Path) -> EvalSuite:
    suffix = path.suffix.lower()
    fmt = "yaml" if suffix in {".yaml", ".yml"} else "json"
    return parse_suite_text(
        path.read_text(encoding="utf-8"), fmt=fmt, default_name=path.stem
    )


async def load_eval_suite(path: Path) -> EvalSuite:
    """Load and validate an evaluation suite file asynchronously."""
    return await asyncio.to_thread(_load_suite_sync, Path(path))


def filter_eval_cases(
    suite: EvalSuite,
    *,
    groups: Iterable[EvalGroup] | None = None,
    case_ids: Iterable[str] | None = None,
    tags: Iterable[str] | None = None,
) -> list[EvalCase]:
    """Filter suite cases by group, case id, and/or tag."""
    group_set = set(groups) if groups is not None else None
    id_set = set(case_ids) if case_ids is not None else None
    tag_set = set(tags) if tags is not None else None
    selected: list[EvalCase] = []
    for case in suite.cases:
        if group_set is not None and case.group not in group_set:
            continue
        if id_set is not None and case.id not in id_set:
            continue
        if tag_set is not None and not tag_set.intersection(case.tags):
            continue
        selected.append(case)
    return selected

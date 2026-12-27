"""Line-ending-aware text matching and unified patch helpers for ``io`` tools."""

import re
from dataclasses import dataclass

from sake.agent.tools.types import ToolExecutionError
from sake.capability.tools.schemas import EditInput

_LINE_RE = re.compile(r"[^\n]*\n|[^\n]+")
_HUNK_HEADER = re.compile(
    r"^@@ -(?P<old_start>\d+)(?:,(?P<old_count>\d+))? "
    r"\+(?P<new_start>\d+)(?:,(?P<new_count>\d+))? @@"
)
_NO_NEWLINE_MARKER = r"\ No newline at end of file"


@dataclass(frozen=True)
class _MatchSpan:
    raw_start: int
    raw_end: int
    stripped_leading_bom: bool = False


@dataclass(frozen=True)
class _PatchOp:
    marker: str
    value: str
    no_newline: bool


def _split_lines_keepends(text: str) -> list[str]:
    return _LINE_RE.findall(text)


def _strip_eol(line: str) -> str:
    if line.endswith("\r\n"):
        return line[:-2]
    if line.endswith("\n"):
        return line[:-1]
    return line


def _detect_eol(text: str) -> str:
    crlf = text.count("\r\n")
    lf = text.count("\n") - crlf
    return "\r\n" if crlf > lf else "\n"


def _choose_eol(matched_raw: str, file_eol: str) -> str:
    crlf = matched_raw.count("\r\n")
    lf = matched_raw.count("\n") - crlf
    if crlf == lf:
        return file_eol
    return "\r\n" if crlf > lf else "\n"


def _encode_eol(text: str, eol: str) -> str:
    normalized = text.replace("\r\n", "\n")
    return normalized.replace("\n", "\r\n") if eol == "\r\n" else normalized


def _normalize_with_offsets(text: str) -> tuple[str, list[int]]:
    chars: list[str] = []
    offsets: list[int] = []
    index = 0
    length = len(text)
    while index < length:
        if text[index] == "\r" and index + 1 < length and text[index + 1] == "\n":
            chars.append("\n")
            offsets.append(index)
            index += 2
        else:
            chars.append(text[index])
            offsets.append(index)
            index += 1
    offsets.append(length)
    return "".join(chars), offsets


def _apply_exact_edit(
    original: str,
    data: EditInput,
    *,
    has_bom: bool = False,
) -> tuple[str, str]:
    file_eol = _detect_eol(original)
    segment, prefix, suffix = _select_edit_segment(original, data)
    at_file_start = prefix == ""
    if data.old is not None:
        replacement = data.new or ""
        updated = _replace_once(
            segment,
            data.old,
            replacement,
            data,
            file_eol=file_eol,
            has_bom=has_bom and at_file_start,
        )
        return prefix + updated + suffix, "replace"
    if data.insert_before is not None:
        updated = _insert_once(
            segment,
            data.insert_before,
            data.content or "",
            before=True,
            file_eol=file_eol,
            has_bom=has_bom and at_file_start,
        )
        return prefix + updated + suffix, "insert_before"
    if data.insert_after is not None:
        updated = _insert_once(
            segment,
            data.insert_after,
            data.content or "",
            before=False,
            file_eol=file_eol,
            has_bom=has_bom and at_file_start,
        )
        return prefix + updated + suffix, "insert_after"
    msg = "unsupported edit operation"
    raise ToolExecutionError(msg)


def _select_edit_segment(original: str, data: EditInput) -> tuple[str, str, str]:
    if data.start_line is None and data.end_line is None:
        return original, "", ""
    lines = _split_lines_keepends(original)
    start = 0 if data.start_line is None else data.start_line - 1
    end = len(lines) if data.end_line is None else data.end_line
    prefix = "".join(lines[:start])
    segment = "".join(lines[start:end])
    suffix = "".join(lines[end:])
    return segment, prefix, suffix


def _locate_unique_match(
    segment: str,
    target: str,
    *,
    has_bom: bool,
    not_found_msg: str,
    ambiguous_msg: str,
    base_metadata: dict[str, object],
) -> _MatchSpan:
    normalized, offsets = _normalize_with_offsets(segment)
    norm_target = target.replace("\r\n", "\n")
    count = normalized.count(norm_target)
    if (
        count == 0
        and has_bom
        and norm_target.startswith("\ufeff")
        and not normalized.startswith("\ufeff")
    ):
        stripped = norm_target[1:]
        if normalized.startswith(stripped):
            return _MatchSpan(
                raw_start=offsets[0],
                raw_end=offsets[len(stripped)],
                stripped_leading_bom=True,
            )
    if count == 0:
        raise ToolExecutionError(not_found_msg, metadata=dict(base_metadata))
    if count > 1:
        raise ToolExecutionError(
            ambiguous_msg,
            metadata={**base_metadata, "matches": count},
        )
    start = normalized.index(norm_target)
    end = start + len(norm_target)
    return _MatchSpan(raw_start=offsets[start], raw_end=offsets[end])


def _replace_once(
    segment: str,
    old: str,
    new: str,
    data: EditInput,
    *,
    file_eol: str,
    has_bom: bool,
) -> str:
    span = _locate_unique_match(
        segment,
        old,
        has_bom=has_bom,
        not_found_msg="replacement text not found",
        ambiguous_msg="replacement text is ambiguous",
        base_metadata={"path": data.path, "operation": "replace"},
    )
    matched_raw = segment[span.raw_start : span.raw_end]
    target_eol = _choose_eol(matched_raw, file_eol)
    replacement_text = (
        new[1:] if span.stripped_leading_bom and new.startswith("\ufeff") else new
    )
    replacement = _encode_eol(replacement_text, target_eol)
    return segment[: span.raw_start] + replacement + segment[span.raw_end :]


def _insert_once(
    segment: str,
    anchor: str,
    content: str,
    *,
    before: bool,
    file_eol: str,
    has_bom: bool,
) -> str:
    span = _locate_unique_match(
        segment,
        anchor,
        has_bom=has_bom,
        not_found_msg="insert anchor not found",
        ambiguous_msg="insert anchor is ambiguous",
        base_metadata={"matches": 0},
    )
    matched_raw = segment[span.raw_start : span.raw_end]
    target_eol = _choose_eol(matched_raw, file_eol)
    insert_text = (
        content[1:]
        if before and span.stripped_leading_bom and content.startswith("\ufeff")
        else content
    )
    insertion = _encode_eol(insert_text, target_eol)
    pos = span.raw_start if before else span.raw_end
    return segment[:pos] + insertion + segment[pos:]


def _apply_unified_patch(original: str, patch: str) -> str:
    eol = _detect_eol(original)
    original_lines = _split_lines_keepends(original)
    output: list[str] = []
    source_index = 0
    patch_lines = [_strip_eol(line) for line in _split_lines_keepends(patch)]
    line_index = 0
    saw_hunk = False

    while line_index < len(patch_lines):
        line = patch_lines[line_index]
        if line.startswith(("--- ", "+++ ")):
            line_index += 1
            continue
        match = _HUNK_HEADER.match(line)
        if not match:
            raise ToolExecutionError(
                "unsupported patch format",
                metadata={"line": line},
            )
        saw_hunk = True
        raw_old_start = int(match.group("old_start"))
        raw_old_count = match.group("old_count")
        old_count = 1 if raw_old_count is None else int(raw_old_count)
        if old_count == 0:
            old_start = raw_old_start
        else:
            old_start = 0 if raw_old_start == 0 else raw_old_start - 1
        if old_start < source_index:
            raise ToolExecutionError(
                "overlapping or out-of-order patch hunks",
                metadata={"line": line},
            )
        output.extend(original_lines[source_index:old_start])
        source_index = old_start
        line_index += 1

        ops, line_index = _parse_hunk_ops(patch_lines, line_index)
        for op in ops:
            if op.marker == " ":
                _assert_patch_line(original_lines, source_index, op.value)
                output.append(original_lines[source_index])
                source_index += 1
            elif op.marker == "-":
                _assert_patch_line(original_lines, source_index, op.value)
                source_index += 1
            else:
                if output and not output[-1].endswith("\n"):
                    output[-1] = output[-1] + eol
                output.append(op.value if op.no_newline else op.value + eol)

    if not saw_hunk:
        raise ToolExecutionError("patch contains no hunks")
    output.extend(original_lines[source_index:])
    return "".join(output)


def _parse_hunk_ops(
    patch_lines: list[str],
    start_index: int,
) -> tuple[list[_PatchOp], int]:
    ops: list[_PatchOp] = []
    line_index = start_index
    while line_index < len(patch_lines):
        patch_line = patch_lines[line_index]
        if _HUNK_HEADER.match(patch_line):
            break
        line_index += 1
        if patch_line == _NO_NEWLINE_MARKER:
            raise ToolExecutionError(
                "unsupported patch line",
                metadata={"line": patch_line},
            )
        if not patch_line:
            raise ToolExecutionError("empty patch line is invalid")
        marker = patch_line[0]
        if marker not in {" ", "-", "+"}:
            raise ToolExecutionError(
                "unsupported patch line",
                metadata={"line": patch_line},
            )
        no_newline = (
            line_index < len(patch_lines)
            and patch_lines[line_index] == _NO_NEWLINE_MARKER
        )
        if no_newline:
            line_index += 1
        ops.append(_PatchOp(marker=marker, value=patch_line[1:], no_newline=no_newline))
    return ops, line_index


def _assert_patch_line(lines: list[str], index: int, expected: str) -> None:
    actual = None if index >= len(lines) else _strip_eol(lines[index])
    if actual != expected:
        raise ToolExecutionError(
            "patch context did not match file",
            metadata={"expected": expected, "actual": actual, "line_index": index},
        )

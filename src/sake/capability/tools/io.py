"""Read, write, and edit core tool implementations."""

import re
from pathlib import Path

from pydantic import BaseModel

from sake.agent.tools.types import ToolExecutionError, ToolOutput
from sake.capability.tools.schemas import EditInput, ReadInput, WriteInput
from sake.capability.tools.utils import cap_text, coerce_input
from sake.provider.media import ImageAttachmentError, attach_image_file

_HUNK_HEADER = re.compile(
    r"^@@ -(?P<old_start>\d+)(?:,(?P<old_count>\d+))? "
    r"\+(?P<new_start>\d+)(?:,(?P<new_count>\d+))? @@"
)


async def read_tool(input_data: BaseModel) -> ToolOutput:
    """Read text, directory metadata, or image metadata from the workspace."""
    data = coerce_input(input_data, ReadInput)
    path = Path(data.path)
    if data.mode == "directory":
        return _read_directory(path, data.max_bytes)
    if data.mode == "image":
        return _read_image(path)
    return _read_text(path, data)


async def write_tool(input_data: BaseModel) -> ToolOutput:
    """Create a new file, refusing to overwrite existing files."""
    data = coerce_input(input_data, WriteInput)
    path = Path(data.path)
    if path.exists():
        raise ToolExecutionError(
            f"refusing to overwrite existing file: {path}",
            metadata={"path": str(path)},
        )
    if data.create_parent_dirs:
        path.parent.mkdir(parents=True, exist_ok=True)
    elif not path.parent.exists():
        raise ToolExecutionError(
            f"parent directory does not exist: {path.parent}",
            metadata={"path": str(path), "parent": str(path.parent)},
        )
    path.write_text(data.content, encoding="utf-8")
    return ToolOutput(
        content=f"wrote {path}",
        metadata={"path": str(path), "bytes": len(data.content.encode("utf-8"))},
    )


async def edit_tool(input_data: BaseModel) -> ToolOutput:
    """Apply one exact replacement, insertion, or unified patch hunk."""
    data = coerce_input(input_data, EditInput)
    path = Path(data.path)
    if not path.exists():
        raise ToolExecutionError(
            f"file does not exist: {path}",
            metadata={"path": str(path)},
        )
    original = path.read_text(encoding="utf-8")
    if data.patch is not None:
        updated = _apply_unified_patch(original, data.patch)
        operation = "patch"
    else:
        updated, operation = _apply_exact_edit(original, data)

    if updated == original:
        raise ToolExecutionError(
            "edit produced no changes",
            metadata={"path": str(path), "operation": operation},
        )
    path.write_text(updated, encoding="utf-8")
    return ToolOutput(
        content=f"edited {path}",
        metadata={
            "path": str(path),
            "operation": operation,
            "bytes": len(updated.encode("utf-8")),
        },
    )


def _read_text(path: Path, data: ReadInput) -> ToolOutput:
    if not path.exists():
        raise ToolExecutionError(
            f"file does not exist: {path}",
            metadata={"path": str(path)},
        )
    if not path.is_file():
        raise ToolExecutionError(
            f"path is not a file: {path}",
            metadata={"path": str(path)},
        )
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines(keepends=True)
    start = 0 if data.start_line is None else data.start_line - 1
    end = len(lines) if data.end_line is None else data.end_line
    selected = "".join(lines[start:end])
    capped, truncated = cap_text(selected, data.max_bytes)
    return ToolOutput(
        content=capped,
        metadata={
            "path": str(path),
            "start_line": data.start_line,
            "end_line": data.end_line,
            "truncated": truncated,
            "bytes": len(capped.encode("utf-8")),
        },
    )


def _read_directory(path: Path, max_bytes: int) -> ToolOutput:
    if not path.exists():
        raise ToolExecutionError(
            f"directory does not exist: {path}",
            metadata={"path": str(path)},
        )
    if not path.is_dir():
        raise ToolExecutionError(
            f"path is not a directory: {path}",
            metadata={"path": str(path)},
        )
    entries = []
    for child in sorted(path.iterdir(), key=lambda item: item.name):
        kind = "dir" if child.is_dir() else "file"
        size = "" if child.is_dir() else f" {child.stat().st_size}B"
        entries.append(f"{kind}\t{child.name}{size}")
    content, truncated = cap_text("\n".join(entries), max_bytes)
    return ToolOutput(
        content=content,
        metadata={"path": str(path), "entries": len(entries), "truncated": truncated},
    )


def _read_image(path: Path) -> ToolOutput:
    if not path.exists():
        raise ToolExecutionError(
            f"image does not exist: {path}",
            metadata={"path": str(path)},
        )
    try:
        attachment = attach_image_file(path)
    except ImageAttachmentError as exc:
        raise ToolExecutionError(
            str(exc),
            metadata={"path": str(path)},
        ) from exc
    details = attachment.summary_details()
    summary = (
        f"Read image {path} ({details}, {attachment.media_type})"
        if details
        else f"Read image {path} ({attachment.media_type})"
    )
    return ToolOutput(
        content=summary,
        metadata={
            "path": str(path),
            "bytes": attachment.size_bytes,
            "media_type": attachment.media_type,
            "width": attachment.width,
            "height": attachment.height,
        },
        images=[attachment],
    )


def _apply_exact_edit(original: str, data: EditInput) -> tuple[str, str]:
    segment, prefix, suffix = _select_edit_segment(original, data)
    if data.old is not None:
        replacement = data.new or ""
        updated = _replace_once(segment, data.old, replacement, data)
        return prefix + updated + suffix, "replace"
    if data.insert_before is not None:
        updated = _insert_once(
            segment,
            data.insert_before,
            data.content or "",
            before=True,
        )
        return prefix + updated + suffix, "insert_before"
    if data.insert_after is not None:
        updated = _insert_once(
            segment,
            data.insert_after,
            data.content or "",
            before=False,
        )
        return prefix + updated + suffix, "insert_after"
    msg = "unsupported edit operation"
    raise ToolExecutionError(msg)


def _select_edit_segment(original: str, data: EditInput) -> tuple[str, str, str]:
    if data.start_line is None and data.end_line is None:
        return original, "", ""
    lines = original.splitlines(keepends=True)
    start = 0 if data.start_line is None else data.start_line - 1
    end = len(lines) if data.end_line is None else data.end_line
    prefix = "".join(lines[:start])
    segment = "".join(lines[start:end])
    suffix = "".join(lines[end:])
    return segment, prefix, suffix


def _replace_once(
    segment: str,
    old: str,
    new: str,
    data: EditInput,
) -> str:
    count = segment.count(old)
    if count == 0:
        raise ToolExecutionError(
            "replacement text not found",
            metadata={"path": data.path, "operation": "replace"},
        )
    if count > 1:
        raise ToolExecutionError(
            "replacement text is ambiguous",
            metadata={"path": data.path, "operation": "replace", "matches": count},
        )
    return segment.replace(old, new, 1)


def _insert_once(segment: str, anchor: str, content: str, *, before: bool) -> str:
    count = segment.count(anchor)
    if count == 0:
        raise ToolExecutionError("insert anchor not found", metadata={"matches": 0})
    if count > 1:
        raise ToolExecutionError(
            "insert anchor is ambiguous",
            metadata={"matches": count},
        )
    index = segment.index(anchor)
    if before:
        return segment[:index] + content + segment[index:]
    end = index + len(anchor)
    return segment[:end] + content + segment[end:]


def _apply_unified_patch(original: str, patch: str) -> str:
    original_lines = original.splitlines()
    output: list[str] = []
    source_index = 0
    patch_lines = patch.splitlines()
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
        old_start = int(match.group("old_start")) - 1
        output.extend(original_lines[source_index:old_start])
        source_index = old_start
        line_index += 1

        while line_index < len(patch_lines):
            patch_line = patch_lines[line_index]
            if _HUNK_HEADER.match(patch_line):
                break
            line_index += 1
            if patch_line == r"\ No newline at end of file":
                continue
            if not patch_line:
                raise ToolExecutionError("empty patch line is invalid")
            marker = patch_line[0]
            value = patch_line[1:]
            if marker == " ":
                _assert_patch_line(original_lines, source_index, value)
                output.append(original_lines[source_index])
                source_index += 1
            elif marker == "-":
                _assert_patch_line(original_lines, source_index, value)
                source_index += 1
            elif marker == "+":
                output.append(value)
            else:
                raise ToolExecutionError(
                    "unsupported patch line",
                    metadata={"line": patch_line},
                )

    if not saw_hunk:
        raise ToolExecutionError("patch contains no hunks")
    output.extend(original_lines[source_index:])
    updated = "\n".join(output)
    if original.endswith("\n"):
        updated += "\n"
    return updated


def _assert_patch_line(lines: list[str], index: int, expected: str) -> None:
    if index >= len(lines) or lines[index] != expected:
        actual = None if index >= len(lines) else lines[index]
        raise ToolExecutionError(
            "patch context did not match file",
            metadata={"expected": expected, "actual": actual, "line_index": index},
        )

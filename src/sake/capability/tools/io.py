"""Read, write, and edit core tool implementations."""

import asyncio
import stat
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from sake.agent.tools.types import ToolExecutionError, ToolOutput
from sake.capability.tools.diff import build_file_diff
from sake.capability.tools.io_edit import (
    _apply_exact_edit,
    _apply_unified_patch,
    _split_lines_keepends,
)
from sake.capability.tools.read_image import (
    ActiveModelFn,
    ImageQuestionFn,
    answer_image_question,
    read_image_file,
)
from sake.capability.tools.read_query import (
    ImageQueryTarget,
    execute_structured_query,
    resolve_read_query,
)
from sake.capability.tools.schemas import (
    DEFAULT_MAX_OUTPUT_BYTES,
    EditInput,
    ReadInput,
    WriteInput,
)
from sake.capability.tools.utils import cap_text, coerce_input
from sake.provider.media import is_supported_image_path

_UTF8_BOM = b"\xef\xbb\xbf"
_HintStyle = Literal["full", "compact", "minimal"]

__all__ = [
    "_apply_exact_edit",
    "_apply_unified_patch",
    "edit_tool",
    "format_read_text",
    "read_tool",
    "write_tool",
]


def _special_file_kind(mode: int) -> str | None:
    if stat.S_ISCHR(mode):
        return "character device"
    if stat.S_ISBLK(mode):
        return "block device"
    if stat.S_ISFIFO(mode):
        return "FIFO (named pipe)"
    if stat.S_ISSOCK(mode):
        return "socket"
    return None


def _reject_special_file(path: Path) -> None:
    try:
        st = path.stat()
    except OSError:
        return
    kind = _special_file_kind(st.st_mode)
    if kind is not None:
        raise ToolExecutionError(
            f"cannot read {kind}: {path}",
            metadata={"path": str(path), "file_kind": kind},
        )


async def read_tool(
    input_data: BaseModel,
    *,
    image_question_fn: ImageQuestionFn | None = None,
    active_model_fn: ActiveModelFn | None = None,
) -> ToolOutput:
    """Read text, directory metadata, structured queries, or images."""
    data = coerce_input(input_data, ReadInput)
    if data.mode != "directory":
        query_target = resolve_read_query(data.path)
        if isinstance(query_target, ImageQueryTarget):
            _reject_special_file(query_target.path)
            return await answer_image_question(
                query_target.path,
                query_target.question,
                image_question_fn=image_question_fn,
                max_bytes=data.max_bytes,
            )
        if query_target is not None:
            _reject_special_file(query_target.path)
            return await asyncio.to_thread(
                execute_structured_query, query_target, max_bytes=data.max_bytes
            )

    path = Path(data.path)
    _reject_special_file(path)
    if data.mode == "directory":
        return _read_directory(path, data.max_bytes)
    active_model = active_model_fn() if active_model_fn is not None else None
    if data.mode == "image" or (data.mode == "text" and is_supported_image_path(path)):
        return await asyncio.to_thread(
            read_image_file, path, active_model=active_model
        )
    return _read_text(path, data)


async def write_tool(input_data: BaseModel) -> ToolOutput:
    """Create a new file, refusing to overwrite existing files."""
    data = coerce_input(input_data, WriteInput)
    path = Path(data.path)
    if data.create_parent_dirs:
        path.parent.mkdir(parents=True, exist_ok=True)
    payload = data.content.encode("utf-8")
    try:
        # O_CREAT | O_EXCL avoids TOCTOU races and rejects symlinks/directories.
        with path.open("xb") as fh:
            fh.write(payload)
    except (FileExistsError, IsADirectoryError) as exc:
        raise ToolExecutionError(
            f"refusing to overwrite existing file: {path}",
            metadata={"path": str(path)},
        ) from exc
    except FileNotFoundError as exc:
        if not data.create_parent_dirs and not path.parent.exists():
            raise ToolExecutionError(
                f"parent directory does not exist: {path.parent}",
                metadata={"path": str(path), "parent": str(path.parent)},
            ) from exc
        raise ToolExecutionError(
            f"failed to create file: {path}",
            metadata={"path": str(path)},
        ) from exc
    diff = build_file_diff(str(path), before=None, after=data.content)
    return ToolOutput(
        content=f"wrote {path}",
        metadata={
            "path": str(path),
            "bytes": len(payload),
            "diff": diff,
        },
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
    original, has_bom = _decode_utf8_text(path.read_bytes(), path)
    if data.patch is not None:
        updated = _apply_unified_patch(original, data.patch)
        operation = "patch"
    else:
        updated, operation = _apply_exact_edit(original, data, has_bom=has_bom)

    if updated == original:
        raise ToolExecutionError(
            "edit produced no changes",
            metadata={"path": str(path), "operation": operation},
        )
    encoded = (_UTF8_BOM if has_bom else b"") + updated.encode("utf-8")
    path.write_bytes(encoded)
    diff = build_file_diff(str(path), before=original, after=updated)
    return ToolOutput(
        content=f"edited {path}",
        metadata={
            "path": str(path),
            "operation": operation,
            "bytes": len(encoded),
            "diff": diff,
        },
    )


def _decode_utf8_text(raw: bytes, path: Path) -> tuple[str, bool]:
    has_bom = raw.startswith(_UTF8_BOM)
    body = raw[len(_UTF8_BOM) :] if has_bom else raw
    try:
        return body.decode("utf-8"), has_bom
    except UnicodeDecodeError as exc:
        raise ToolExecutionError(
            f"file is not valid UTF-8: {path}",
            metadata={"path": str(path)},
        ) from exc


def _next_line_for_body(
    body: str,
    *,
    first_line: int,
    total_lines: int,
) -> int | None:
    complete_lines = body.count("\n")
    if complete_lines > 0:
        return first_line + complete_lines
    if body and first_line < total_lines:
        return first_line + 1
    return None


def _format_read_truncation_hint(
    body: str,
    *,
    first_line: int,
    total_lines: int,
    max_bytes: int,
    style: _HintStyle = "full",
) -> tuple[str, int | None]:
    complete_lines = body.count("\n")
    sep = "" if not body or body.endswith("\n") else "\n"
    if complete_lines > 0:
        last_line = first_line + complete_lines - 1
        next_line = last_line + 1
        if style == "full":
            hint = (
                f"{sep}[truncated at {max_bytes} bytes "
                f"(showing through line {last_line} of {total_lines}); "
                f"call read with start_line={next_line} to continue]"
            )
        else:
            hint = f"{sep}[truncated; start_line={next_line}]"
        return hint, next_line
    can_increase = max_bytes < DEFAULT_MAX_OUTPUT_BYTES
    if first_line < total_lines:
        next_line = first_line + 1
        if can_increase:
            if style == "full":
                hint = (
                    f"{sep}[truncated at {max_bytes} bytes within line {first_line} of "
                    f"{total_lines}; increase max_bytes (up to "
                    f"{DEFAULT_MAX_OUTPUT_BYTES}) for full line or call read with "
                    f"start_line={next_line} to continue]"
                )
            elif style == "compact":
                hint = f"{sep}[truncated; increase max_bytes or start_line={next_line}]"
            else:
                hint = f"{sep}[truncated; start_line={next_line}]"
        else:
            if style == "full":
                hint = (
                    f"{sep}[truncated at {max_bytes} bytes within line {first_line} of "
                    f"{total_lines}; use bash to slice this line or call read with "
                    f"start_line={next_line} to continue]"
                )
            elif style == "compact":
                hint = f"{sep}[truncated; use bash to slice or start_line={next_line}]"
            else:
                hint = f"{sep}[truncated; start_line={next_line}]"
        return hint, next_line
    if can_increase:
        if style == "full":
            hint = (
                f"{sep}[truncated at {max_bytes} bytes within line {first_line} of "
                f"{total_lines}; increase max_bytes (up to {DEFAULT_MAX_OUTPUT_BYTES}) "
                "to read the rest of this line]"
            )
        else:
            hint = f"{sep}[truncated; increase max_bytes]"
    else:
        if style == "full":
            hint = (
                f"{sep}[truncated at {max_bytes} bytes within line {first_line} of "
                f"{total_lines}; use bash to slice the rest of this line]"
            )
        else:
            hint = f"{sep}[truncated; use bash to slice]"
    return hint, None


def _fit_body_and_hint(
    selected: str,
    *,
    first_line: int,
    total_lines: int,
    max_bytes: int,
    style: _HintStyle,
) -> tuple[str, int | None] | None:
    budget = max_bytes
    while budget > 0:
        raw_body, _ = cap_text(selected, budget)
        if not raw_body:
            return None
        body = raw_body[: raw_body.rfind("\n") + 1] if "\n" in raw_body else raw_body
        hint, next_line = _format_read_truncation_hint(
            body,
            first_line=first_line,
            total_lines=total_lines,
            max_bytes=max_bytes,
            style=style,
        )
        content = body + hint
        if len(content.encode("utf-8")) <= max_bytes:
            return content, next_line
        next_budget = max_bytes - len(hint.encode("utf-8"))
        if next_budget <= 0:
            return None
        budget = min(budget - 1, next_budget)
    return None


def _truncate_read_text(
    selected: str,
    *,
    first_line: int,
    total_lines: int,
    max_bytes: int,
) -> tuple[str, int | None]:
    for style in ("full", "compact", "minimal"):
        fitted = _fit_body_and_hint(
            selected,
            first_line=first_line,
            total_lines=total_lines,
            max_bytes=max_bytes,
            style=style,
        )
        if fitted is not None:
            return fitted
    body, _ = cap_text(selected, max_bytes)
    return body, _next_line_for_body(
        body,
        first_line=first_line,
        total_lines=total_lines,
    )


def format_read_text(decoded: str, data: ReadInput, path: str) -> ToolOutput:
    """Slice decoded text by line range and fit truncation hints within budget."""
    text = decoded.replace("\r\n", "\n")
    lines = _split_lines_keepends(text)
    start = 0 if data.start_line is None else data.start_line - 1
    end = len(lines) if data.end_line is None else data.end_line
    selected = "".join(lines[start:end])
    selected_bytes = len(selected.encode("utf-8"))
    truncated = selected_bytes > data.max_bytes
    next_start_line: int | None = None
    if truncated:
        content, next_start_line = _truncate_read_text(
            selected,
            first_line=start + 1,
            total_lines=len(lines),
            max_bytes=data.max_bytes,
        )
    else:
        content = selected
    metadata: dict[str, object] = {
        "path": path,
        "start_line": data.start_line,
        "end_line": data.end_line,
        "truncated": truncated,
        "bytes": len(content.encode("utf-8")),
    }
    if next_start_line is not None:
        metadata["next_start_line"] = next_start_line
    return ToolOutput(content=content, metadata=metadata)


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
    decoded, _ = _decode_utf8_text(path.read_bytes(), path)
    return format_read_text(decoded, data, str(path))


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

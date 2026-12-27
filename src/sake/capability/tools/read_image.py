"""Progressive image reading and `?q=` vision delegation helpers for `read`."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from pathlib import Path

from sake.agent.tools.types import ToolExecutionError, ToolOutput
from sake.capability.tools.utils import cap_text
from sake.provider.media import (
    ImageAttachmentError,
    attach_image_file,
    probe_image_dimensions,
    sniff_image_media_type,
)
from sake.provider.model_registry import vision_support
from sake.provider.types import ImageAttachment

ImageQuestionFn = Callable[[ImageAttachment, str], Awaitable[str]]
ActiveModelFn = Callable[[], str | None]


async def answer_image_question(
    path: Path,
    question: str,
    *,
    image_question_fn: ImageQuestionFn | None,
    max_bytes: int,
) -> ToolOutput:
    """Attach an image, delegate ``question`` to a vision model, return text only."""
    if image_question_fn is None:
        raise ToolExecutionError(
            "Image ?q= vision delegation is not configured for this session.",
            metadata={"path": str(path)},
        )
    try:
        attachment = await asyncio.to_thread(attach_image_file, path)
    except ImageAttachmentError as exc:
        raise ToolExecutionError(str(exc), metadata={"path": str(path)}) from exc
    answer = await image_question_fn(attachment, question)
    clipped, truncated = cap_text(answer, max_bytes)
    return ToolOutput(
        content=clipped,
        metadata={
            "path": str(path),
            "question": question,
            "media_type": attachment.media_type,
            "bytes": len(clipped.encode("utf-8")),
            "truncated": truncated,
        },
    )


def read_image_file(path: Path, *, active_model: str | None = None) -> ToolOutput:
    """Return progressive metadata+reminder for text-only models, or inline image."""
    if not path.exists():
        raise ToolExecutionError(
            f"image does not exist: {path}",
            metadata={"path": str(path)},
        )
    if vision_support(active_model) is False:
        size_bytes = path.stat().st_size
        with path.open("rb") as fh:
            head = fh.read(64 * 1024)
        media_type = sniff_image_media_type(head) or "application/octet-stream"
        dims = probe_image_dimensions(head, media_type)
        dim_line = f"{dims[0]}x{dims[1]}" if dims else "unknown"
        text = (
            "Image metadata:\n"
            f"- Path: {path}\n"
            f"- MIME: {media_type}\n"
            f"- Bytes: {size_bytes}\n"
            f"- Dimensions: {dim_line}\n\n"
            "<system-reminder>\n"
            "The active model does not accept inline images. "
            f"To analyze this image, call `read` with `{path}?q=<question>` — "
            "a vision model will answer and return text only.\n"
            "</system-reminder>"
        )
        return ToolOutput(
            content=text,
            metadata={
                "path": str(path),
                "bytes": size_bytes,
                "media_type": media_type,
                "width": dims[0] if dims else None,
                "height": dims[1] if dims else None,
                "progressive_metadata_only": True,
            },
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
    summary += (
        f"\nTip: append `?q=<question>` to `{path}` to query a vision model "
        "and return text only without occupying image context slots."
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

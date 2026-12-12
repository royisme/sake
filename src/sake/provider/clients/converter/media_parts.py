"""Protocol-specific multimodal image part builders and text-only fallbacks."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from sake.provider.media import (
    ImageAttachmentError,
    load_image_base64,
    load_image_bytes,
)
from sake.provider.model_registry import vision_support
from sake.provider.types.media import ImageAttachment
from sake.provider.types.message import Message, MessageInput


def strip_images_for_text_only(
    messages: Sequence[Message],
    *,
    reason: str,
) -> list[Message]:
    """Return copies of ``messages`` with image attachments replaced by text notes."""
    out: list[Message] = []
    for msg in messages:
        if not msg.images:
            out.append(msg)
            continue
        notes = "\n".join(img.placeholder_text(reason=reason) for img in msg.images)
        base = (msg.content or "").strip()
        merged = f"{base}\n\n{notes}" if base else notes
        out.append(
            msg.model_copy(update={"content": merged, "images": None}, deep=True)
        )
    return out


def sanitize_messages_for_model(
    messages: Sequence[MessageInput],
    model: str | None,
) -> list[MessageInput]:
    """Degrade image attachments to text notes when ``model`` is known non-vision."""
    if vision_support(model) is not False:
        return list(messages)
    out: list[MessageInput] = []
    reason = f"model {model} does not support vision"
    for item in messages:
        if isinstance(item, Message) and item.images:
            out.extend(strip_images_for_text_only([item], reason=reason))
        else:
            out.append(item)
    return out


def openai_chat_content(
    text: str | None,
    images: Sequence[ImageAttachment],
) -> list[dict[str, Any]]:
    """Build OpenAI Chat Completions multimodal content parts."""
    parts: list[dict[str, Any]] = []
    if text and text.strip():
        parts.append({"type": "text", "text": text})
    for img in images:
        try:
            b64, media_type = load_image_base64(img)
        except ImageAttachmentError:
            parts.append(
                {
                    "type": "text",
                    "text": img.placeholder_text(reason="file unavailable"),
                }
            )
            continue
        parts.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:{media_type};base64,{b64}"},
            }
        )
    return parts


def openai_responses_content(
    text: str | None,
    images: Sequence[ImageAttachment],
) -> list[dict[str, Any]]:
    """Build OpenAI Responses API multimodal input content parts."""
    parts: list[dict[str, Any]] = []
    if text and text.strip():
        parts.append({"type": "input_text", "text": text})
    for img in images:
        try:
            b64, media_type = load_image_base64(img)
        except ImageAttachmentError:
            parts.append(
                {
                    "type": "input_text",
                    "text": img.placeholder_text(reason="file unavailable"),
                }
            )
            continue
        parts.append(
            {
                "type": "input_image",
                "image_url": f"data:{media_type};base64,{b64}",
            }
        )
    return parts


def anthropic_content_blocks(
    text: str | None,
    images: Sequence[ImageAttachment],
) -> list[dict[str, Any]]:
    """Build Anthropic Messages API content blocks (for user or tool_result)."""
    blocks: list[dict[str, Any]] = []
    if text and text.strip():
        blocks.append({"type": "text", "text": text})
    for img in images:
        try:
            b64, media_type = load_image_base64(img)
        except ImageAttachmentError:
            blocks.append(
                {
                    "type": "text",
                    "text": img.placeholder_text(reason="file unavailable"),
                }
            )
            continue
        blocks.append(
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": media_type,
                    "data": b64,
                },
            }
        )
    return blocks


def google_image_parts(
    images: Sequence[ImageAttachment],
    gtypes_module: Any,
) -> list[Any]:
    """Build Google GenAI ``Part`` objects for a sequence of images."""
    parts: list[Any] = []
    for img in images:
        try:
            raw, media_type = load_image_bytes(img)
        except ImageAttachmentError:
            parts.append(
                gtypes_module.Part.from_text(
                    text=img.placeholder_text(reason="file unavailable")
                )
            )
            continue
        parts.append(gtypes_module.Part.from_bytes(data=raw, mime_type=media_type))
    return parts

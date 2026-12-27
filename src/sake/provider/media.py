"""Image sniffing, validation, content-addressed storage, and on-demand loading."""

from __future__ import annotations

import base64
import hashlib
import io
import os
import struct
from pathlib import Path

from PIL import Image, ImageOps

from sake.config import config_dir
from sake.provider.types.media import SUPPORTED_IMAGE_MEDIA_TYPES, ImageAttachment

MAX_IMAGE_BYTES = 20 * 1024 * 1024

# Providers bill images by area, so a larger image buys detail at several times the
# input-token cost. 1536 = 2x768 Gemini tiles = 3x512 OpenAI tiles, and sits under
# Anthropic's 1568 px standard-tier edge.
MAX_IMAGE_EDGE = 1536

# 4.5MB of base64 payload, headroom below Anthropic's 5MB per-image limit.
MAX_IMAGE_BASE64_BYTES = int(4.5 * 1024 * 1024)
TARGET_IMAGE_BYTES = 500 * 1024
COMFORTABLE_IMAGE_BYTES = TARGET_IMAGE_BYTES // 4
_JPEG_QUALITIES = (80, 70, 60, 50, 40)
_SCALE_STEPS = (0.75, 0.5, 0.35, 0.25)
_MIN_SCALED_EDGE = 100

IMAGE_EXTENSIONS: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
}

# 4:4:4 chroma keeps coloured text in JPEG screenshots sharp.
_PIL_SAVE_BY_MEDIA_TYPE: dict[str, tuple[str, dict[str, int]]] = {
    "image/png": ("PNG", {}),
    "image/jpeg": ("JPEG", {"quality": 85, "subsampling": 0}),
    "image/webp": ("WEBP", {"quality": 85}),
}

_EXT_BY_MEDIA_TYPE: dict[str, str] = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/webp": ".webp",
    "image/gif": ".gif",
}


class ImageAttachmentError(ValueError):
    """Raised when image bytes or paths are unsupported, missing, or too large."""


def default_attachment_dir() -> Path:
    """Return the persistent directory used for content-addressed image copies."""
    override = os.environ.get("SAKE_ATTACHMENTS_DIR")
    if override:
        return Path(override).expanduser()
    return config_dir() / "attachments"


def is_supported_image_path(path: Path) -> bool:
    """Return True if ``path`` is an existing file with a supported image suffix."""
    return path.suffix.lower() in IMAGE_EXTENSIONS and path.is_file()


def sniff_image_media_type(data: bytes) -> str | None:
    """Identify supported image MIME type from magic header bytes."""
    if len(data) >= 8 and data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if len(data) >= 3 and data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if len(data) >= 6 and data[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def probe_image_dimensions(data: bytes, media_type: str) -> tuple[int, int] | None:
    """Parse ``(width, height)`` from raw image bytes using stdlib only."""
    if media_type == "image/png":
        return _probe_png(data)
    if media_type == "image/gif":
        return _probe_gif(data)
    if media_type == "image/jpeg":
        return _probe_jpeg(data)
    if media_type == "image/webp":
        return _probe_webp(data)
    return None


def _probe_png(data: bytes) -> tuple[int, int] | None:
    if len(data) < 24 or not data.startswith(b"\x89PNG\r\n\x1a\n"):
        return None
    width, height = struct.unpack(">II", data[16:24])
    return (width, height) if width > 0 and height > 0 else None


def _probe_gif(data: bytes) -> tuple[int, int] | None:
    if len(data) < 10 or data[:6] not in (b"GIF87a", b"GIF89a"):
        return None
    width, height = struct.unpack("<HH", data[6:10])
    return (width, height) if width > 0 and height > 0 else None


def _probe_jpeg(data: bytes) -> tuple[int, int] | None:
    if len(data) < 4 or not data.startswith(b"\xff\xd8"):
        return None
    pos = 2
    size = len(data)
    sof_markers = {
        0xC0,
        0xC1,
        0xC2,
        0xC3,
        0xC5,
        0xC6,
        0xC7,
        0xC9,
        0xCA,
        0xCB,
        0xCD,
        0xCE,
        0xCF,
    }
    while pos + 4 <= size:
        if data[pos] != 0xFF:
            pos += 1
            continue
        while pos < size and data[pos] == 0xFF:
            pos += 1
        if pos >= size:
            return None
        marker = data[pos]
        pos += 1
        if marker in (0xD8, 0xD9, 0x01) or 0xD0 <= marker <= 0xD7:
            continue
        if pos + 2 > size:
            return None
        seg_len = struct.unpack(">H", data[pos : pos + 2])[0]
        if seg_len < 2 or pos + seg_len > size:
            return None
        if marker in sof_markers and seg_len >= 7:
            height, width = struct.unpack(">HH", data[pos + 3 : pos + 7])
            return (width, height) if width > 0 and height > 0 else None
        pos += seg_len
    return None


def _probe_webp(data: bytes) -> tuple[int, int] | None:
    if len(data) < 25 or data[:4] != b"RIFF" or data[8:12] != b"WEBP":
        return None
    chunk = data[12:16]
    if chunk == b"VP8X" and len(data) >= 30:
        width = 1 + int.from_bytes(data[24:27], "little")
        height = 1 + int.from_bytes(data[27:30], "little")
        return (width, height)
    if chunk == b"VP8 " and len(data) >= 30 and data[23:26] == b"\x9d\x01\x2a":
        width, height = struct.unpack("<HH", data[26:30])
        return (width & 0x3FFF, height & 0x3FFF)
    if chunk == b"VP8L" and len(data) >= 25 and data[20] == 0x2F:
        bits = struct.unpack("<I", data[21:25])[0]
        width = (bits & 0x3FFF) + 1
        height = ((bits >> 14) & 0x3FFF) + 1
        return (width, height)
    return None


def _base64_size(byte_count: int) -> int:
    return ((byte_count + 2) // 3) * 4


def _flatten_to_rgb(img: Image.Image) -> Image.Image:
    # JPEG has no alpha; composite on white so transparent pixels stay light
    # instead of showing whatever RGB the encoder stored under alpha 0.
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img if img.mode == "RGBA" else img.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.getchannel("A"))
        return background
    return img if img.mode == "RGB" else img.convert("RGB")


def _encode_jpeg(img: Image.Image, quality: int) -> bytes:
    out = io.BytesIO()
    img.save(out, format="JPEG", quality=quality, subsampling=0)
    return out.getvalue()


def _reencode_under_target(img: Image.Image, target_bytes: int) -> bytes:
    rgb = _flatten_to_rgb(img)
    best = _encode_jpeg(rgb, _JPEG_QUALITIES[0])
    if len(best) <= target_bytes and _base64_size(len(best)) <= MAX_IMAGE_BASE64_BYTES:
        return best
    for quality in _JPEG_QUALITIES[1:]:
        candidate = _encode_jpeg(rgb, quality)
        if len(candidate) < len(best):
            best = candidate
        if (
            len(best) <= target_bytes
            and _base64_size(len(best)) <= MAX_IMAGE_BASE64_BYTES
        ):
            return best
    orig_w, orig_h = rgb.size
    for scale in _SCALE_STEPS:
        w, h = round(orig_w * scale), round(orig_h * scale)
        if w < _MIN_SCALED_EDGE or h < _MIN_SCALED_EDGE:
            break
        scaled = rgb.resize((w, h), Image.Resampling.LANCZOS)
        for quality in _JPEG_QUALITIES:
            candidate = _encode_jpeg(scaled, quality)
            if len(candidate) < len(best):
                best = candidate
            if (
                len(best) <= target_bytes
                and _base64_size(len(best)) <= MAX_IMAGE_BASE64_BYTES
            ):
                return best
    return best


def downscale_image_bytes(
    data: bytes,
    media_type: str,
    *,
    target_bytes: int = TARGET_IMAGE_BYTES,
) -> bytes:
    """Resize and re-encode images exceeding the edge cap or comfortable byte size.

    Images within ``MAX_IMAGE_EDGE`` and ``target_bytes // 4`` (125 KiB by default)
    pass through untouched. Larger images are scaled to ``MAX_IMAGE_EDGE`` and
    compressed along a JPEG quality/dimension ladder until within ``target_bytes``.
    GIFs and undecodable payloads pass through untouched.
    """
    if media_type == "image/gif":
        return data
    dims = probe_image_dimensions(data, media_type)
    comfortable_bytes = target_bytes // 4
    within_edge = dims is not None and max(dims) <= MAX_IMAGE_EDGE
    if (
        within_edge
        and len(data) <= comfortable_bytes
        and _base64_size(len(data)) <= MAX_IMAGE_BASE64_BYTES
    ):
        return data

    save = _PIL_SAVE_BY_MEDIA_TYPE.get(media_type)
    if save is None:
        return data
    fmt, options = save
    try:
        with Image.open(io.BytesIO(data)) as src:
            if getattr(src, "is_animated", False):
                return data
            img = ImageOps.exif_transpose(src)
            if max(img.size) > MAX_IMAGE_EDGE:
                if img.mode in ("P", "PA", "1"):
                    img = img.convert("RGBA")
                img.thumbnail(
                    (MAX_IMAGE_EDGE, MAX_IMAGE_EDGE), Image.Resampling.LANCZOS
                )
            out = io.BytesIO()
            img.save(out, format=fmt, **options)
            same_fmt = out.getvalue()
            if (
                within_edge
                and len(data) <= len(same_fmt)
                and _base64_size(len(data)) <= MAX_IMAGE_BASE64_BYTES
            ):
                same_fmt = data
            if (
                len(same_fmt) <= comfortable_bytes
                and _base64_size(len(same_fmt)) <= MAX_IMAGE_BASE64_BYTES
            ):
                return same_fmt
            if media_type == "image/png" or len(same_fmt) > target_bytes:
                jpeg_best = _reencode_under_target(img, target_bytes)
                if len(jpeg_best) < len(same_fmt) or len(same_fmt) > target_bytes:
                    return jpeg_best
            if _base64_size(len(same_fmt)) > MAX_IMAGE_BASE64_BYTES:
                return _reencode_under_target(img, target_bytes)
            return same_fmt
    except (OSError, ValueError, Image.DecompressionBombError):
        return data


def store_image_bytes(
    data: bytes,
    *,
    media_type: str | None = None,
    name: str | None = None,
    storage_dir: Path | None = None,
    max_bytes: int = MAX_IMAGE_BYTES,
) -> ImageAttachment:
    """Validate and persist raw image bytes under a content-addressed path."""
    if not data:
        raise ImageAttachmentError("Image data is empty.")
    if len(data) > max_bytes:
        limit_mb = max_bytes / (1024 * 1024)
        raise ImageAttachmentError(f"Image exceeds {limit_mb:.0f}MB limit.")

    detected = sniff_image_media_type(data)
    resolved_type = detected or media_type
    if resolved_type not in SUPPORTED_IMAGE_MEDIA_TYPES:
        raise ImageAttachmentError(
            "Unsupported image format (supported: PNG, JPEG, WebP, GIF)."
        )

    data = downscale_image_bytes(data, resolved_type)
    # The byte cap may have re-encoded the payload as JPEG.
    resolved_type = sniff_image_media_type(data) or resolved_type
    digest = hashlib.sha256(data).hexdigest()
    ext = _EXT_BY_MEDIA_TYPE[resolved_type]
    target_dir = storage_dir or default_attachment_dir()
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / f"{digest[:16]}{ext}"
    if not target_path.exists():
        target_path.write_bytes(data)

    dims = probe_image_dimensions(data, resolved_type)
    display_name = name or f"image-{digest[:6]}{ext}"
    return ImageAttachment(
        path=str(target_path),
        media_type=resolved_type,
        name=display_name,
        size_bytes=len(data),
        width=dims[0] if dims else None,
        height=dims[1] if dims else None,
        sha256=digest,
    )


def attach_image_file(
    source: Path,
    *,
    storage_dir: Path | None = None,
    max_bytes: int = MAX_IMAGE_BYTES,
) -> ImageAttachment:
    """Validate a local image file and persist a stable content-addressed copy."""
    resolved = source.expanduser()
    if not resolved.exists():
        raise ImageAttachmentError(f"Image file does not exist: {resolved}")
    if not resolved.is_file():
        raise ImageAttachmentError(f"Path is not a file: {resolved}")
    size = resolved.stat().st_size
    if size > max_bytes:
        limit_mb = max_bytes / (1024 * 1024)
        raise ImageAttachmentError(f"Image exceeds {limit_mb:.0f}MB limit: {resolved}")
    data = resolved.read_bytes()
    hinted = IMAGE_EXTENSIONS.get(resolved.suffix.lower())
    return store_image_bytes(
        data,
        media_type=hinted,
        name=resolved.name,
        storage_dir=storage_dir,
        max_bytes=max_bytes,
    )


def load_image_bytes(
    attachment: ImageAttachment,
    *,
    max_bytes: int = MAX_IMAGE_BYTES,
) -> tuple[bytes, str]:
    """Read raw bytes and canonical media type for a persisted attachment."""
    path = Path(attachment.path)
    if not path.is_file():
        raise ImageAttachmentError(f"Image file not found: {attachment.path}")
    size = path.stat().st_size
    if size > max_bytes:
        raise ImageAttachmentError(f"Image exceeds size limit: {attachment.path}")
    data = path.read_bytes()
    media_type = sniff_image_media_type(data) or attachment.media_type
    if media_type not in SUPPORTED_IMAGE_MEDIA_TYPES:
        raise ImageAttachmentError(f"Unsupported image media type: {media_type}")
    return data, media_type


def load_image_base64(
    attachment: ImageAttachment,
    *,
    max_bytes: int = MAX_IMAGE_BYTES,
) -> tuple[str, str]:
    """Read an attachment and return ``(base64_str, media_type)``."""
    data, media_type = load_image_bytes(attachment, max_bytes=max_bytes)
    return base64.b64encode(data).decode("ascii"), media_type

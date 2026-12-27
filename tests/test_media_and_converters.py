from __future__ import annotations

import base64
import io
import json
import struct
from pathlib import Path

import pytest

from sake.provider.clients.converter.anthropic_converter import AnthropicConverter
from sake.provider.clients.converter.google_converter import GoogleConverter
from sake.provider.clients.converter.media_parts import sanitize_messages_for_model
from sake.provider.clients.converter.openai_converter import (
    OpenAICompliantMessageConverter,
)
from sake.provider.clients.converter.openai_responses_converter import (
    OpenAIResponsesConverter,
)
from sake.provider.clients.converter.transform import (
    ProtocolName,
    TransformPolicy,
    transform_messages,
)
from sake.provider.media import (
    MAX_IMAGE_BASE64_BYTES,
    MAX_IMAGE_EDGE,
    ImageAttachmentError,
    attach_image_file,
    default_attachment_dir,
    downscale_image_bytes,
    probe_image_dimensions,
    sniff_image_media_type,
    store_image_bytes,
)
from sake.provider.model_registry import vision_support
from sake.provider.types import (
    ChatCompletionMessageToolCall,
    Function,
    ImageAttachment,
    Message,
    Role,
)
from sake.provider.types.media import format_byte_size


def _make_png(width: int = 32, height: int = 16) -> bytes:
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + ihdr + b"\x00" * 4


def _make_jpeg(width: int = 64, height: int = 48) -> bytes:
    app0 = (
        b"\xff\xe0"
        + struct.pack(">H", 16)
        + b"JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
    )
    sof0_body = struct.pack(">BHHB", 8, height, width, 1)
    sof0 = b"\xff\xc0" + struct.pack(">H", len(sof0_body) + 2) + sof0_body
    return b"\xff\xd8" + app0 + sof0 + b"\xff\xd9"


def _make_gif(
    width: int = 20, height: int = 10, *, version: bytes = b"GIF89a"
) -> bytes:
    return version + struct.pack("<HH", width, height) + b"\x00\x00\x00"


def _make_webp_vp8(width: int = 120, height: int = 90) -> bytes:
    payload = b"\x00\x00\x00" + b"\x9d\x01\x2a" + struct.pack("<HH", width, height)
    return (
        b"RIFF"
        + struct.pack("<I", 12 + len(payload))
        + b"WEBP"
        + b"VP8 "
        + struct.pack("<I", len(payload))
        + payload
    )


def _make_webp_vp8l(width: int = 128, height: int = 64) -> bytes:
    bits = ((width - 1) & 0x3FFF) | (((height - 1) & 0x3FFF) << 14)
    payload = b"\x2f" + struct.pack("<I", bits) + b"\x00" * 5
    return (
        b"RIFF"
        + struct.pack("<I", 12 + len(payload))
        + b"WEBP"
        + b"VP8L"
        + struct.pack("<I", len(payload))
        + payload
    )


def _make_webp_vp8x(width: int = 800, height: int = 600) -> bytes:
    payload = (
        b"\x00\x00\x00\x00"
        + (width - 1).to_bytes(3, "little")
        + (height - 1).to_bytes(3, "little")
    )
    return (
        b"RIFF"
        + struct.pack("<I", 12 + len(payload))
        + b"WEBP"
        + b"VP8X"
        + struct.pack("<I", len(payload))
        + payload
    )


@pytest.mark.parametrize(
    ("data", "expected_mime", "expected_dims"),
    [
        (_make_png(32, 16), "image/png", (32, 16)),
        (_make_jpeg(64, 48), "image/jpeg", (64, 48)),
        (_make_gif(20, 10, version=b"GIF87a"), "image/gif", (20, 10)),
        (_make_gif(24, 12, version=b"GIF89a"), "image/gif", (24, 12)),
        (_make_webp_vp8(120, 90), "image/webp", (120, 90)),
        (_make_webp_vp8l(128, 64), "image/webp", (128, 64)),
        (_make_webp_vp8x(800, 600), "image/webp", (800, 600)),
    ],
)
def test_sniff_and_probe_supported_image_formats(
    data: bytes,
    expected_mime: str,
    expected_dims: tuple[int, int],
) -> None:
    mime = sniff_image_media_type(data)
    assert mime == expected_mime
    assert probe_image_dimensions(data, mime) == expected_dims


def test_sniff_and_probe_invalid_or_truncated_inputs() -> None:
    assert sniff_image_media_type(b"not an image") is None
    assert sniff_image_media_type(b"\x89PNG") is None
    assert probe_image_dimensions(b"\x89PNG\r\n\x1a\n", "image/png") is None
    assert probe_image_dimensions(b"GIF89a\x00\x00", "image/gif") is None
    assert probe_image_dimensions(b"\xff\xd8\xff\xd9", "image/jpeg") is None
    assert probe_image_dimensions(b"RIFF\x00\x00\x00\x00WEBP", "image/webp") is None
    assert probe_image_dimensions(_make_png(), "image/tiff") is None


def test_store_image_bytes_deduplicates_and_captures_metadata(tmp_path: Path) -> None:
    png = _make_png(40, 30)
    storage = tmp_path / "store"

    first = store_image_bytes(png, name="shot.png", storage_dir=storage)
    second = store_image_bytes(png, name="duplicate.png", storage_dir=storage)

    assert first.path == second.path
    assert first.sha256 == second.sha256
    assert first.media_type == "image/png"
    assert first.width == 40
    assert first.height == 30
    assert first.size_bytes == len(png)
    assert first.name == "shot.png"
    assert second.name == "duplicate.png"
    assert Path(first.path).read_bytes() == png
    assert len(list(storage.iterdir())) == 1


@pytest.mark.parametrize(
    ("mode", "fmt", "mime"),
    [
        ("RGB", "PNG", "image/png"),
        ("P", "PNG", "image/png"),
        ("RGB", "JPEG", "image/jpeg"),
        ("RGB", "WEBP", "image/webp"),
    ],
)
def test_store_image_bytes_downscales_oversized_images(
    tmp_path: Path, mode: str, fmt: str, mime: str
) -> None:
    from PIL import Image

    buf = io.BytesIO()
    Image.new(mode, (3000, 1500), "white").save(buf, format=fmt)
    stored = store_image_bytes(buf.getvalue(), storage_dir=tmp_path)

    assert stored.media_type == mime
    assert (stored.width, stored.height) == (MAX_IMAGE_EDGE, MAX_IMAGE_EDGE // 2)
    assert stored.size_bytes == Path(stored.path).stat().st_size
    with Image.open(stored.path) as img:
        assert img.size == (MAX_IMAGE_EDGE, MAX_IMAGE_EDGE // 2)


def _noisy_png(width: int, height: int) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.effect_noise((width, height), 80).convert("RGB").save(buf, format="PNG")
    return buf.getvalue()


def test_store_image_bytes_reencodes_noisy_png_over_base64_cap_as_jpeg(
    tmp_path: Path,
) -> None:
    # 1536px long edge needs no resizing, but the noisy PNG payload is over
    # the base64 cap, so it is re-encoded as JPEG at full size.
    from PIL import Image

    data = _noisy_png(1536, 1024)
    assert len(base64.b64encode(data)) > MAX_IMAGE_BASE64_BYTES

    stored = store_image_bytes(data, storage_dir=tmp_path)

    assert stored.media_type == "image/jpeg"
    assert Path(stored.path).suffix == ".jpg"
    assert len(base64.b64encode(Path(stored.path).read_bytes())) <= (
        MAX_IMAGE_BASE64_BYTES
    )
    assert stored.width is not None and stored.height is not None
    assert stored.width <= MAX_IMAGE_EDGE
    assert stored.width * 2 == stored.height * 3
    with Image.open(stored.path) as img:
        assert img.format == "JPEG"
        assert img.size == (stored.width, stored.height)


def test_store_image_bytes_reencodes_after_downscale_when_still_over_cap(
    tmp_path: Path,
) -> None:
    # Blocky random pixels stay incompressible after the 1536px downscale,
    # so the payload is re-encoded as JPEG on top of the resize.
    import random

    from PIL import Image

    rng = random.Random(0)
    small = Image.frombytes("RGB", (750, 500), rng.randbytes(750 * 500 * 3))
    buf = io.BytesIO()
    small.resize((3000, 2000), Image.Resampling.NEAREST).save(buf, format="PNG")

    stored = store_image_bytes(buf.getvalue(), storage_dir=tmp_path)

    assert stored.media_type == "image/jpeg"
    assert stored.width is not None and stored.height is not None
    assert stored.width <= MAX_IMAGE_EDGE
    assert stored.width * 2 == stored.height * 3
    assert len(base64.b64encode(Path(stored.path).read_bytes())) <= (
        MAX_IMAGE_BASE64_BYTES
    )


def test_store_image_bytes_flattens_transparency_onto_white_when_reencoding(
    tmp_path: Path,
) -> None:
    import random

    from PIL import Image

    # Random RGB under a fully transparent alpha channel: over the cap as
    # PNG, and white once flattened for JPEG.
    rng = random.Random(1)
    rgb = Image.frombytes("RGB", (1400, 1200), rng.randbytes(1400 * 1200 * 3))
    alpha = Image.new("L", rgb.size, 0)
    buf = io.BytesIO()
    Image.merge("RGBA", (*rgb.split(), alpha)).save(buf, format="PNG")
    assert len(base64.b64encode(buf.getvalue())) > MAX_IMAGE_BASE64_BYTES

    stored = store_image_bytes(buf.getvalue(), storage_dir=tmp_path)

    assert stored.media_type == "image/jpeg"
    with Image.open(stored.path) as img:
        assert img.mode == "RGB"
        assert all(channel > 240 for channel in img.convert("RGB").getpixel((0, 0)))


def test_store_image_bytes_leaves_gif_over_base64_cap_untouched(
    tmp_path: Path,
) -> None:
    gif = _make_gif(1536, 1024) + b"\x00" * (MAX_IMAGE_BASE64_BYTES)
    assert len(base64.b64encode(gif)) > MAX_IMAGE_BASE64_BYTES

    stored = store_image_bytes(gif, name="anim.gif", storage_dir=tmp_path)

    assert stored.media_type == "image/gif"
    assert stored.size_bytes == len(gif)
    assert Path(stored.path).read_bytes() == gif
    assert downscale_image_bytes(gif, "image/gif") == gif


def test_attach_image_file_persists_copy_and_deduplicates(tmp_path: Path) -> None:
    webp = _make_webp_vp8x(320, 240)
    src_a = tmp_path / "a.webp"
    src_b = tmp_path / "b.webp"
    src_a.write_bytes(webp)
    src_b.write_bytes(webp)
    storage = tmp_path / "store"

    att_a = attach_image_file(src_a, storage_dir=storage)
    att_b = attach_image_file(src_b, storage_dir=storage)

    assert att_a.path == att_b.path
    assert att_a.name == "a.webp"
    assert att_b.name == "b.webp"
    assert att_a.media_type == "image/webp"
    assert (att_a.width, att_a.height) == (320, 240)
    assert att_a.size_bytes == len(webp)
    assert len(list(storage.iterdir())) == 1


def test_store_and_attach_reject_invalid_inputs(tmp_path: Path) -> None:
    storage = tmp_path / "store"

    with pytest.raises(ImageAttachmentError, match="empty"):
        store_image_bytes(b"", storage_dir=storage)

    with pytest.raises(ImageAttachmentError, match="limit"):
        store_image_bytes(_make_png(), storage_dir=storage, max_bytes=8)

    with pytest.raises(ImageAttachmentError, match="Unsupported"):
        store_image_bytes(b"plain text", storage_dir=storage)

    missing = tmp_path / "missing.png"
    with pytest.raises(ImageAttachmentError, match="does not exist"):
        attach_image_file(missing, storage_dir=storage)

    subdir = tmp_path / "dir"
    subdir.mkdir()
    with pytest.raises(ImageAttachmentError, match="not a file"):
        attach_image_file(subdir, storage_dir=storage)

    text_file = tmp_path / "notes.txt"
    text_file.write_text("hello", encoding="utf-8")
    with pytest.raises(ImageAttachmentError, match="Unsupported"):
        attach_image_file(text_file, storage_dir=storage)

    big_png = tmp_path / "big.png"
    big_png.write_bytes(_make_png())
    with pytest.raises(ImageAttachmentError, match="limit"):
        attach_image_file(big_png, storage_dir=storage, max_bytes=10)


def test_image_attachment_display_and_byte_size_formatting() -> None:
    assert format_byte_size(None) == ""
    assert format_byte_size(-5) == ""
    assert format_byte_size(512) == "512B"
    assert format_byte_size(42 * 1024) == "42KB"
    assert format_byte_size(3 * 1024 * 1024) == "3.0MB"

    named = ImageAttachment(
        path="/tmp/abc.png",
        media_type="image/png",
        name="diagram.png",
        width=1280,
        height=720,
        size_bytes=42 * 1024,
    )
    assert named.display_name == "diagram.png"
    assert named.summary_details() == "1280x720, 42KB"
    assert named.placeholder_text() == "[Image: diagram.png (1280x720, 42KB)]"
    assert (
        named.placeholder_text(reason="non-vision")
        == "[Image omitted: diagram.png (1280x720, 42KB) — non-vision]"
    )

    fallback = ImageAttachment(path="/tmp/sub/shot.jpg", media_type="image/jpeg")
    assert fallback.display_name == "shot.jpg"
    assert fallback.summary_details() == ""
    assert fallback.placeholder_text() == "[Image: shot.jpg]"

    nameless = ImageAttachment(path="", media_type="image/png")
    assert nameless.display_name == "image"


def test_vision_support_three_states() -> None:
    for model_id in ("gpt-4o", "claude-opus-4-8", "gemini-2.5-pro"):
        assert vision_support(model_id) is True

    models_dev_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "sake"
        / "provider"
        / "model_data"
        / "models_dev.json"
    )
    models_dev_data = json.loads(models_dev_path.read_text(encoding="utf-8"))
    non_vision_model = "glm-5.1"
    assert models_dev_data[non_vision_model]["vision"] is False
    assert vision_support(non_vision_model) is False

    assert vision_support("my-custom-proxy-model") is None
    assert vision_support(None) is None


@pytest.mark.parametrize(
    "protocol",
    ["openai_chat", "openai_responses", "anthropic", "google"],
)
def test_transform_messages_preserves_image_only_user_message(
    protocol: ProtocolName,
    tmp_path: Path,
) -> None:
    att = store_image_bytes(_make_png(), name="only.png", storage_dir=tmp_path)
    messages = [
        Message(role=Role.USER, content="", images=[att]),
    ]

    transformed = transform_messages(messages, TransformPolicy(protocol=protocol))

    assert len(transformed) == 1
    assert transformed[0].role == Role.USER
    assert transformed[0].images == [att]


def test_openai_chat_converter_user_and_tool_images(tmp_path: Path) -> None:
    png = _make_png(16, 16)
    att_user = store_image_bytes(png, name="user.png", storage_dir=tmp_path)
    att_tool = store_image_bytes(
        _make_gif(12, 12), name="tool.gif", storage_dir=tmp_path
    )
    converter = OpenAICompliantMessageConverter()

    messages = [
        Message(role=Role.USER, content="check this", images=[att_user]),
        Message(
            role=Role.ASSISTANT,
            tool_calls=[
                ChatCompletionMessageToolCall(
                    id="call_1",
                    type="function",
                    function=Function(name="read", arguments='{"path": "a.gif"}'),
                ),
                ChatCompletionMessageToolCall(
                    id="call_2",
                    type="function",
                    function=Function(name="read", arguments='{"path": "b.txt"}'),
                ),
            ],
        ),
        Message(
            role=Role.TOOL, tool_call_id="call_1", content="read gif", images=[att_tool]
        ),
        Message(role=Role.TOOL, tool_call_id="call_2", content="read text"),
        Message(role=Role.USER, content=None, images=[att_user]),
    ]

    wire = converter.convert_request(messages)

    assert [item["role"] for item in wire] == [
        "user",
        "assistant",
        "tool",
        "tool",
        "user",
        "user",
    ]
    assert wire[0]["content"][0] == {"type": "text", "text": "check this"}
    assert wire[0]["content"][1]["type"] == "image_url"
    assert wire[0]["content"][1]["image_url"]["url"].startswith(
        "data:image/png;base64,"
    )

    assert wire[2]["tool_call_id"] == "call_1"
    assert wire[3]["tool_call_id"] == "call_2"
    assert wire[4]["content"][0] == {
        "type": "text",
        "text": "Attached image(s) from tool result:",
    }
    assert wire[4]["content"][1]["image_url"]["url"].startswith(
        "data:image/gif;base64,"
    )

    assert len(wire[5]["content"]) == 1
    assert wire[5]["content"][0]["type"] == "image_url"


def test_openai_responses_converter_user_and_tool_images(tmp_path: Path) -> None:
    att_user = store_image_bytes(_make_png(), name="u.png", storage_dir=tmp_path)
    att_tool = store_image_bytes(_make_jpeg(), name="t.jpg", storage_dir=tmp_path)
    converter = OpenAIResponsesConverter()

    messages = [
        Message(role=Role.SYSTEM, content="sys"),
        Message(role=Role.USER, content="", images=[att_user]),
        Message(
            role=Role.ASSISTANT,
            tool_calls=[
                ChatCompletionMessageToolCall(
                    id="c1",
                    type="function",
                    function=Function(name="inspect", arguments="{}"),
                ),
                ChatCompletionMessageToolCall(
                    id="c2",
                    type="function",
                    function=Function(name="note", arguments="{}"),
                ),
            ],
        ),
        Message(role=Role.TOOL, tool_call_id="c1", content="img", images=[att_tool]),
        Message(role=Role.TOOL, tool_call_id="c2", content="ok"),
    ]

    instructions, items = converter.convert_request(messages)

    assert instructions == "sys"
    assert items[0]["role"] == "user"
    assert len(items[0]["content"]) == 1
    assert items[0]["content"][0]["type"] == "input_image"

    assert [item.get("type") or item.get("role") for item in items[1:]] == [
        "function_call",
        "function_call",
        "function_call_output",
        "function_call_output",
        "user",
    ]
    tool_img_item = items[-1]
    assert tool_img_item["content"][0] == {
        "type": "input_text",
        "text": "Attached image(s) from tool result:",
    }
    assert tool_img_item["content"][1]["type"] == "input_image"
    assert tool_img_item["content"][1]["image_url"].startswith(
        "data:image/jpeg;base64,"
    )


def test_anthropic_converter_user_and_tool_images(tmp_path: Path) -> None:
    png = _make_png()
    att_user = store_image_bytes(png, name="u.png", storage_dir=tmp_path)
    att_tool = store_image_bytes(_make_webp_vp8(), name="t.webp", storage_dir=tmp_path)
    converter = AnthropicConverter()

    messages = [
        Message(role=Role.USER, content=None, images=[att_user]),
        Message(
            role=Role.ASSISTANT,
            tool_calls=[
                ChatCompletionMessageToolCall(
                    id="call_a",
                    type="function",
                    function=Function(name="read", arguments="{}"),
                )
            ],
        ),
        Message(
            role=Role.TOOL,
            tool_call_id="call_a",
            content="tool summary",
            images=[att_tool],
        ),
        Message(role=Role.ASSISTANT, content="done"),
        Message(role=Role.USER, content="look", images=[att_user]),
    ]

    _, converted = converter.convert_request(messages)

    assert len(converted[0]["content"]) == 1
    assert converted[0]["content"][0]["type"] == "image"
    assert converted[0]["content"][0]["source"]["data"] == base64.b64encode(png).decode(
        "ascii"
    )

    tool_result_block = converted[2]["content"][0]
    assert tool_result_block["type"] == "tool_result"
    assert isinstance(tool_result_block["content"], list)
    assert tool_result_block["content"][0] == {"type": "text", "text": "tool summary"}
    assert tool_result_block["content"][1]["type"] == "image"
    assert tool_result_block["content"][1]["source"]["media_type"] == "image/webp"

    assert converted[4]["content"][0] == {"type": "text", "text": "look"}
    assert converted[4]["content"][1]["type"] == "image"


def test_google_converter_user_and_tool_images(tmp_path: Path) -> None:
    png = _make_png()
    webp = _make_webp_vp8l()
    att_user = store_image_bytes(png, name="u.png", storage_dir=tmp_path)
    att_tool = store_image_bytes(webp, name="t.webp", storage_dir=tmp_path)
    converter = GoogleConverter()

    messages = [
        Message(role=Role.USER, content="describe", images=[att_user]),
        Message(
            role=Role.ASSISTANT,
            tool_calls=[
                ChatCompletionMessageToolCall(
                    id="call_g",
                    type="function",
                    function=Function(name="read", arguments="{}"),
                )
            ],
        ),
        Message(
            role=Role.TOOL,
            tool_call_id="call_g",
            content="loaded",
            images=[att_tool],
        ),
        Message(role=Role.ASSISTANT, content="ok"),
        Message(role=Role.USER, content=None, images=[att_user]),
    ]

    _, contents = converter.convert_request(messages)

    assert contents[0].role == "user"
    assert contents[0].parts[0].text == "describe"
    assert contents[0].parts[1].inline_data.data == png
    assert contents[0].parts[1].inline_data.mime_type == "image/png"

    tool_content = contents[2]
    assert tool_content.role == "user"
    assert tool_content.parts[0].function_response.name == "read"
    assert tool_content.parts[1].inline_data.data == webp
    assert tool_content.parts[1].inline_data.mime_type == "image/webp"

    assert contents[4].role == "user"
    assert len(contents[4].parts) == 1
    assert contents[4].parts[0].inline_data.data == png


def test_all_converters_degrade_gracefully_when_image_file_deleted(
    tmp_path: Path,
) -> None:
    att = store_image_bytes(_make_png(), name="gone.png", storage_dir=tmp_path)
    Path(att.path).unlink()

    messages = [Message(role=Role.USER, content="hello", images=[att])]

    chat_wire = OpenAICompliantMessageConverter().convert_request(messages)
    assert chat_wire[0]["content"][1]["type"] == "text"
    assert "file unavailable" in chat_wire[0]["content"][1]["text"]

    _, resp_items = OpenAIResponsesConverter().convert_request(messages)
    assert resp_items[0]["content"][1]["type"] == "input_text"
    assert "file unavailable" in resp_items[0]["content"][1]["text"]

    _, ant_msgs = AnthropicConverter().convert_request(messages)
    assert ant_msgs[0]["content"][1]["type"] == "text"
    assert "file unavailable" in ant_msgs[0]["content"][1]["text"]

    _, g_contents = GoogleConverter().convert_request(messages)
    assert "file unavailable" in g_contents[0].parts[1].text


def test_sanitize_messages_for_model_handles_vision_and_non_vision(
    tmp_path: Path,
) -> None:
    att = store_image_bytes(_make_png(), name="pic.png", storage_dir=tmp_path)
    original = [
        Message(role=Role.USER, content="check", images=[att]),
        Message(role=Role.USER, content=None, images=[att]),
    ]

    degraded = sanitize_messages_for_model(original, "glm-5.1")
    assert all(isinstance(m, Message) and m.images is None for m in degraded)
    assert "check" in (degraded[0].content or "")
    assert "does not support vision" in (degraded[0].content or "")
    assert "does not support vision" in (degraded[1].content or "")

    for model_id in ("gpt-4o", "my-custom-proxy-model", None):
        kept = sanitize_messages_for_model(original, model_id)
        assert kept[0].images == [att]
        assert kept[1].images == [att]


def test_default_attachment_dir_uses_config_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("SAKE_ATTACHMENTS_DIR", raising=False)
    sake_home = tmp_path / "sake-root"
    monkeypatch.setenv("SAKE_HOME", str(sake_home))

    assert default_attachment_dir() == sake_home / "attachments"
    assert sake_home.is_dir()

    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.delenv("SAKE_HOME", raising=False)
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))

    assert default_attachment_dir() == fake_home / ".sake" / "attachments"
    assert not (tmp_path / "xdg" / "sake").exists()


def test_store_image_bytes_writes_under_config_dir_when_env_unset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    monkeypatch.delenv("SAKE_ATTACHMENTS_DIR", raising=False)
    sake_home = tmp_path / "sake-root"
    monkeypatch.setenv("SAKE_HOME", str(sake_home))

    att = store_image_bytes(_make_png(), name="shot.png")
    att_path = Path(att.path)
    assert att_path.is_file()
    assert att_path.parent == sake_home / "attachments"
    if os.name == "posix":
        assert sake_home.stat().st_mode & 0o777 == 0o700

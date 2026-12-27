"""Tests for image re-encoding, 25% stepped image budget, and `read` ?q= queries."""

from __future__ import annotations

import io
import json
import random
import sqlite3
from pathlib import Path

import pytest
from PIL import Image

from sake.agent.runtime.context import ContextBuilder
from sake.agent.runtime.image_budget import (
    IMAGE_OMITTED_PLACEHOLDER,
    ImageEvictionMemory,
    clamp_context_images,
    stepped_excess,
)
from sake.agent.runtime.tape import InMemoryTape
from sake.agent.runtime.types import RuntimeConfig
from sake.agent.tools import ToolRegistry
from sake.agent.tools.types import ToolExecutionError
from sake.capability.tools.local import LocalOperations
from sake.capability.tools.schemas import ReadInput
from sake.provider.media import (
    COMFORTABLE_IMAGE_BYTES,
    TARGET_IMAGE_BYTES,
    downscale_image_bytes,
)
from sake.provider.types import ImageAttachment, Message, Role


def _png_bytes(width: int, height: int, *, noisy: bool = False) -> bytes:
    buf = io.BytesIO()
    if noisy:
        rng = random.Random(42)
        img = Image.frombytes("RGB", (width, height), rng.randbytes(width * height * 3))
    else:
        img = Image.new("RGB", (width, height), (20, 120, 220))
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_downscale_fast_path_under_125kib_and_reencodes_over_125kib() -> None:
    small = _png_bytes(128, 128, noisy=False)
    assert len(small) <= COMFORTABLE_IMAGE_BYTES
    assert downscale_image_bytes(small, "image/png") == small

    # >125 KiB noisy PNG within 1536px edge triggers JPEG re-encoding under 500 KiB.
    medium_noisy = _png_bytes(600, 400, noisy=True)
    assert len(medium_noisy) > COMFORTABLE_IMAGE_BYTES
    reencoded = downscale_image_bytes(medium_noisy, "image/png")
    assert reencoded != medium_noisy
    assert len(reencoded) <= TARGET_IMAGE_BYTES
    assert len(reencoded) < len(medium_noisy)


def test_stepped_excess_rounds_to_25_percent_batches() -> None:
    assert stepped_excess(0, 20, 25) == 0
    assert stepped_excess(1, 20, 25) == 5
    assert stepped_excess(5, 20, 25) == 5
    assert stepped_excess(6, 20, 25) == 10


def test_clamp_context_images_batch_evicts_and_stays_monotonic_per_epoch() -> None:
    def _msg(idx: int) -> Message:
        img = ImageAttachment(
            path=f"/tmp/img-{idx}.png",
            media_type="image/png",
            sha256=f"sha-{idx}",
        )
        return Message(role=Role.USER, content=f"turn {idx}", images=[img])

    memory = ImageEvictionMemory()
    messages = [_msg(i) for i in range(9)]

    clamped, snap = clamp_context_images(
        messages,
        budget=8,
        step_percent=25,
        eviction_memory=memory,
        boundary=(1, None),
    )
    # 9 > 8 with 25% of 8 = step 2 -> drops oldest 2 images, keeping 7.
    assert snap.total_images == 9
    assert snap.kept_images == 7
    assert snap.evicted_images == 2
    assert snap.approaching_limit is True
    assert clamped[0].images == []
    assert clamped[1].images == []
    assert IMAGE_OMITTED_PLACEHOLDER in (clamped[0].content or "")
    assert len(clamped[2].images) == 1

    # Even if a later build has fewer total images in the same epoch, evicted ones
    # remain evicted to keep the KV-cache prefix stable.
    fewer = messages[:5]
    clamped2, snap2 = clamp_context_images(
        fewer,
        budget=8,
        step_percent=25,
        eviction_memory=memory,
        boundary=(1, None),
    )
    assert snap2.evicted_images == 2
    assert snap2.kept_images == 3
    assert clamped2[0].images == []

    # Duplicate image across distinct user turns: evicting turn 0 must not drop turn 2.
    dup_a = ImageAttachment(path="/tmp/a.png", media_type="image/png", sha256="same-a")
    dup_b = ImageAttachment(path="/tmp/b.png", media_type="image/png", sha256="same-b")
    dup_msgs = [
        Message(role=Role.USER, content="first A", images=[dup_a]),
        Message(role=Role.USER, content="B", images=[dup_b]),
        Message(role=Role.USER, content="second A", images=[dup_a]),
    ]
    dup_clamped, dup_snap = clamp_context_images(
        dup_msgs, budget=2, step_percent=25, eviction_memory=ImageEvictionMemory()
    )
    assert dup_snap.evicted_images == 1
    assert dup_snap.kept_images == 2
    assert dup_clamped[0].images == []
    assert len(dup_clamped[1].images) == 1
    assert len(dup_clamped[2].images) == 1

    # A new compaction boundary resets the eviction memory.
    _, snap3 = clamp_context_images(
        fewer,
        budget=8,
        step_percent=25,
        eviction_memory=memory,
        boundary=(1, 99),
    )
    assert snap3.evicted_images == 0
    assert snap3.kept_images == 5


@pytest.mark.asyncio
async def test_context_builder_reports_image_budget_metadata(tmp_path: Path) -> None:
    tape = InMemoryTape()
    img = ImageAttachment(
        path=str(tmp_path / "a.png"), media_type="image/png", sha256="a1"
    )
    tape.append_user("look", images=[img])
    builder = ContextBuilder(
        RuntimeConfig(workspace=tmp_path, max_context_images=4),
        tape,
        ToolRegistry(),
    )
    ctx = await builder.build()
    assert ctx.metadata["image_budget"] == {
        "total_images": 1,
        "kept_images": 1,
        "evicted_images": 0,
        "budget": 4,
        "approaching_limit": False,
    }

    # Rewinding to root and re-sending the same image uses a fresh TapeEntry.id
    # and must not inherit the old eviction.
    rewind_tape = InMemoryTape()
    rewind_tape.append_system("system")
    root = rewind_tape.append_user("root")
    img_a = ImageAttachment(
        path=str(tmp_path / "a.png"), media_type="image/png", sha256="sa"
    )
    img_b = ImageAttachment(
        path=str(tmp_path / "b.png"), media_type="image/png", sha256="sb"
    )
    rewind_tape.append_user("a1", images=[img_a])
    rewind_tape.append_user("b1", images=[img_b])
    rewind_tape.append_user("a2", images=[img_a])
    rewind_builder = ContextBuilder(
        RuntimeConfig(workspace=tmp_path, max_context_images=2),
        rewind_tape,
        ToolRegistry(),
    )
    first_ctx = await rewind_builder.build()
    assert first_ctx.metadata["image_budget"]["evicted_images"] == 1
    rewind_tape.rewind(root.id)
    rewind_tape.append_user("a-after-rewind", images=[img_a])
    rewound_ctx = await rewind_builder.build()
    assert rewound_ctx.metadata["image_budget"]["total_images"] == 1
    assert rewound_ctx.metadata["image_budget"]["kept_images"] == 1
    assert rewound_ctx.metadata["image_budget"]["evicted_images"] == 0


@pytest.mark.asyncio
async def test_read_json_jq_filtering_pagination_and_literal_precedence(
    tmp_path: Path,
) -> None:
    ops = LocalOperations(tmp_path)
    data_file = tmp_path / "data.json"
    data_file.write_text(
        json.dumps(
            {
                "items": [
                    {"name": "alpha", "active": True},
                    {"name": "beta", "active": False},
                    {"name": "gamma", "active": True},
                ]
            }
        ),
        encoding="utf-8",
    )

    first = await ops.read(ReadInput(path="data.json?q=.items[0].name&raw=true"))
    assert first.content == "alpha"

    filtered = await ops.read(
        ReadInput(
            path="data.json?q=.items[] | select(.active == true) | .name&raw=true"
        )
    )
    assert filtered.content.splitlines() == ["alpha", "gamma"]

    paged = await ops.read(
        ReadInput(path="data.json?q=.items&limit=2&offset=0&compact=true")
    )
    assert "alpha" in paged.content and "beta" in paged.content
    assert "offset=2" in paged.content

    # Root array indexing (`[0]` / `.[0]`) works.
    arr_file = tmp_path / "arr.json"
    arr_file.write_text('["x", "y", "z"]', encoding="utf-8")
    root_idx = await ops.read(ReadInput(path="arr.json?q=.[1]&raw=true"))
    assert root_idx.content == "y"

    # Literal file with '?' in its name takes precedence over query parsing.
    literal = tmp_path / "weird.json?q=.x"
    literal.write_text("literal content\n", encoding="utf-8")
    from sake.capability.tools.read_query import strip_read_selector

    assert strip_read_selector("weird.json?q=.x", root=tmp_path) == "weird.json?q=.x"
    assert strip_read_selector("sample.sqlite:users?limit=1") == "sample.sqlite"
    assert strip_read_selector("screen.png?q=Is this sample.db?") == "screen.png"
    lit_out = await ops.read(ReadInput(path="weird.json?q=.x"))
    assert lit_out.content == "literal content\n"


@pytest.mark.asyncio
async def test_read_sqlite_tables_schema_row_filter_and_readonly_sql(
    tmp_path: Path,
) -> None:
    db = tmp_path / "sample.sqlite"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT, age INT)")
    conn.executemany(
        "INSERT INTO users (id, name, age) VALUES (?, ?, ?)",
        [(1, "Alice", 30), (2, "Bob", 22), (3, "Carol", 40)],
    )
    conn.commit()
    conn.close()

    ops = LocalOperations(tmp_path)

    tables = await ops.read(ReadInput(path="sample.sqlite"))
    assert "users" in tables.content and "3" in tables.content

    schema = await ops.read(ReadInput(path="sample.sqlite:users"))
    assert "CREATE TABLE users" in schema.content
    assert "Alice" in schema.content

    row = await ops.read(ReadInput(path="sample.sqlite:users:2"))
    assert "Bob" in row.content and "Alice" not in row.content

    filtered = await ops.read(
        ReadInput(path="sample.sqlite:users?where=age > 25&order=age:desc&limit=1")
    )
    assert "Carol" in filtered.content
    assert "where=" in filtered.content
    assert "order=" in filtered.content
    assert "offset=1" in filtered.content

    sql = await ops.read(
        ReadInput(
            path="sample.sqlite?q=SELECT name FROM users ORDER BY id&limit=2&offset=0"
        )
    )
    assert "Alice" in sql.content and "Bob" in sql.content
    assert "offset=2" in sql.content

    with pytest.raises(ToolExecutionError, match="unsafe SQLite where"):
        await ops.read(
            ReadInput(path="sample.sqlite:users?where=1=1; DROP TABLE users")
        )

    with pytest.raises(ToolExecutionError, match="SQLite query failed"):
        await ops.read(ReadInput(path="sample.sqlite?q=DELETE FROM users"))


@pytest.mark.asyncio
async def test_read_image_progressive_metadata_and_vision_question_delegation(
    tmp_path: Path,
) -> None:
    img_path = tmp_path / "screen.png"
    img_path.write_bytes(_png_bytes(64, 48))

    seen: list[tuple[ImageAttachment, str]] = []

    async def fake_vision(attachment: ImageAttachment, question: str) -> str:
        seen.append((attachment, question))
        return f"Answered '{question}' for {attachment.width}x{attachment.height}"

    # Text-only active model receives metadata + ?q= system-reminder, no inline image.
    text_only_ops = LocalOperations(
        tmp_path,
        image_question_fn=fake_vision,
        active_model_fn=lambda: "glm-5.1",
    )
    meta_out = await text_only_ops.read(ReadInput(path="screen.png"))
    assert meta_out.images == []
    assert "64x48" in meta_out.content
    assert "<system-reminder>" in meta_out.content
    assert "?q=<question>" in meta_out.content

    # Explicit ?q= delegates to vision callback and returns text only.
    qa_out = await text_only_ops.read(
        ReadInput(path="screen.png?q=what color is the screen?")
    )
    assert qa_out.images == []
    assert "what color is the screen?" in qa_out.content
    assert len(seen) == 1

    # Vision-capable active model receives inline image plus ?q= tip.
    vision_ops = LocalOperations(
        tmp_path,
        image_question_fn=fake_vision,
        active_model_fn=lambda: "gpt-4o",
    )
    inline_out = await vision_ops.read(ReadInput(path="screen.png"))
    assert len(inline_out.images) == 1
    assert "?q=<question>" in inline_out.content

from __future__ import annotations

import re

from sake.agent.runtime.compaction.user_messages import render_user_messages
from sake.agent.runtime.tape import InMemoryTape
from sake.agent.runtime.tokens import estimate_text_tokens
from sake.provider.types import ImageAttachment


def _bodies(rendered: str) -> list[str]:
    return re.findall(r"<user-message>\n(.*?)\n</user-message>", rendered, re.DOTALL)


def test_render_user_messages_orders_oldest_first() -> None:
    tape = InMemoryTape()
    tape.append_user("first")
    second = tape.append_user("second")

    rendered = render_user_messages(
        tape.entries, tape.lineage(), before_id=second.id + 1
    )

    assert rendered == (
        "[User messages so far, verbatim, oldest first]\n"
        "<user-message>\nfirst\n</user-message>\n"
        "<user-message>\nsecond\n</user-message>"
    )


def test_render_user_messages_before_id_excludes_later_messages() -> None:
    tape = InMemoryTape()
    tape.append_user("kept")
    boundary = tape.append_user("excluded")

    rendered = render_user_messages(tape.entries, tape.lineage(), before_id=boundary.id)

    assert _bodies(rendered) == ["kept"]


def test_render_user_messages_newest_win_budget_and_crossing_is_truncated() -> None:
    tape = InMemoryTape()
    tape.append_user("a" * 40)
    tape.append_user("b" * 40)
    tape.append_user("c" * 40)
    newest = tape.append_user("d" * 40)

    rendered = render_user_messages(
        tape.entries, tape.lineage(), before_id=newest.id + 1, max_tokens=25
    )

    bodies = _bodies(rendered)
    assert bodies == ["b" * 6 + "...[truncated]", "c" * 40, "d" * 40]
    assert sum(estimate_text_tokens(body, None) for body in bodies) <= 25


def test_render_user_messages_skips_pre_stop_nudge_and_keeps_steering() -> None:
    tape = InMemoryTape()
    tape.append_user("auto nudge")
    tape.append_event(
        "steering.injected", {"turn": 1, "count": 1, "source": "pre_stop"}
    )
    steer = tape.append_user("manual steer")
    tape.append_event(
        "steering.injected", {"turn": 2, "count": 1, "source": "steering"}
    )

    rendered = render_user_messages(
        tape.entries, tape.lineage(), before_id=steer.id + 1
    )

    assert _bodies(rendered) == ["manual steer"]


def test_render_user_messages_renders_image_note() -> None:
    tape = InMemoryTape()
    entry = tape.append_user(
        "look",
        images=[
            ImageAttachment(path="/tmp/cat.png", media_type="image/png", name="cat.png")
        ],
    )

    rendered = render_user_messages(
        tape.entries, tape.lineage(), before_id=entry.id + 1
    )

    assert _bodies(rendered) == ["look [Image: cat.png]"]


def test_render_user_messages_returns_empty_when_nothing_qualifies() -> None:
    tape = InMemoryTape()

    assert render_user_messages(tape.entries, tape.lineage(), before_id=1) == ""

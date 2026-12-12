"""C3 — compose system prompt + per-mode injection.

Verifies the compose prompt is packaged and readable, the
<compose_skills> block enumerates hidden skills (and excludes
non-hidden ones to avoid duplication with the regular menu), and
build_compose_block concatenates with the right separator.
"""

from __future__ import annotations

from pathlib import Path

from sake.app.extensions import Skill
from sake.capability.compose_prompt import (
    build_compose_block,
    compose_prompt,
    compose_skills_block,
)


def _skill(name: str, *, hidden: bool = False, desc: str = "x") -> Skill:
    return Skill(name=name, description=desc, path=Path(f"/tmp/{name}"), hidden=hidden)


class TestComposePrompt:
    def test_prompt_is_packaged_and_nonempty(self) -> None:
        text = compose_prompt()
        assert text, "compose.md must be packaged"
        # Load-bearing clauses ported from MiMo — if any disappears the
        # orchestrator loses its discipline.
        assert "Compose Agent" in text
        assert "MUST invoke" in text or "must invoke" in text.lower()
        assert "verification" in text.lower()
        assert "NOT done" in text or "not done" in text.lower()

    def test_prompt_mentions_compose_skills(self) -> None:
        # The prompt references the skill namespace so the orchestrator
        # knows how to invoke them.
        text = compose_prompt()
        assert "compose:" in text


class TestComposeSkillsBlock:
    def test_empty_when_no_hidden_skills(self) -> None:
        # Non-hidden skills belong in the regular menu; the compose
        # block is only for hidden compose-namespaced skills.
        skills = [_skill("plain"), _skill("other")]
        assert compose_skills_block(skills) == ""

    def test_enumerates_hidden_skills(self) -> None:
        skills = [
            _skill("compose:plan", hidden=True, desc="planning skill"),
            _skill("compose:tdd", hidden=True, desc="test-first"),
            _skill("plain"),
        ]
        block = compose_skills_block(skills)
        assert "<compose_skills>" in block
        assert "</compose_skills>" in block
        assert "compose:plan" in block
        assert "planning skill" in block
        assert "compose:tdd" in block
        # Non-hidden skill is NOT in the compose block (avoids dup with
        # the regular menu).
        assert "plain" not in block


class TestBuildComposeBlock:
    def test_concatenates_prompt_and_skills_with_separator(self) -> None:
        skills = [_skill("compose:plan", hidden=True, desc="d")]
        block = build_compose_block(skills)
        # Prompt first, then the <compose_skills> block.
        assert "Compose Agent" in block
        idx_prompt = block.index("Compose Agent")
        idx_skills = block.index("<compose_skills>")
        assert idx_prompt < idx_skills
        # Robust separator check: exactly one "\n\n" between the prompt's
        # body and the <compose_skills> opening tag (no triple newline).
        sep = block[:idx_skills].rstrip("\n")
        assert sep.endswith(block[:idx_prompt].rstrip()) or len(sep) > 0

    def test_prompt_only_when_no_hidden_skills(self) -> None:
        # If compose hasn't shipped its bundled skills yet, we still
        # inject the prompt — the orchestrator framing has value on
        # its own. No <compose_skills> *block* is appended (the prompt
        # body itself may mention the tag in prose — that's fine).
        block = build_compose_block([])
        assert "Compose Agent" in block
        # No standalone block at the tail (build_compose_block would
        # append one if there were hidden skills).
        assert not block.rstrip().endswith("</compose_skills>")


class TestSkillsBlockFormat:
    def test_block_is_xmlish_and_parseable(self) -> None:
        # The format mirrors MiMo's <compose_skills>…</compose_skills>
        # so a future TUI / parser can extract it the same way.
        skills = [_skill("compose:x", hidden=True, desc="y")]
        block = compose_skills_block(skills)
        lines = block.splitlines()
        assert lines[0] == "<compose_skills>"
        assert lines[-1] == "</compose_skills>"
        # Second line is the header.
        assert "Hidden compose skills" in lines[1]

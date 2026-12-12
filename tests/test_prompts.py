"""Layered system-prompt assembly (see docs/design/architecture.md §Prompt layering)."""

from datetime import date

from sake.capability.prompts import (
    SYSTEM_PROMPT,
    build_system_prompt,
    load_coding_context,
)


def test_build_system_prompt_injects_runtime_facts():
    out = build_system_prompt("/work/repo", today=date(2026, 6, 16))
    assert SYSTEM_PROMPT in out
    assert "Current date: 2026-06-16" in out
    assert "Working directory: /work/repo" in out
    assert out.startswith("You are sake")


def test_prompt_pack_is_appended_not_replacing_base(tmp_path):
    out = build_system_prompt(tmp_path, prompt_pack=["You are Bob, a reviewer."])
    # Coding base always present; pack fragment layered on top.
    assert SYSTEM_PROMPT in out
    assert "You are Bob, a reviewer." in out
    assert out.index("You are sake") < out.index("You are Bob")


def test_prompt_pack_fragments_kept_in_order(tmp_path):
    out = build_system_prompt(tmp_path, prompt_pack=["FRAG-ONE", "  ", "FRAG-TWO"])
    # Blank fragments dropped; order preserved.
    assert out.index("FRAG-ONE") < out.index("FRAG-TWO")


def test_no_prompt_pack_keeps_coding_base_only(tmp_path):
    out = build_system_prompt(tmp_path)
    assert SYSTEM_PROMPT in out
    assert "<project_context>" not in out


def test_coding_context_prefers_agents_over_claude(tmp_path):
    (tmp_path / "AGENTS.md").write_text("use uv", encoding="utf-8")
    (tmp_path / "CLAUDE.md").write_text("legacy guidance", encoding="utf-8")
    out = build_system_prompt(tmp_path)
    assert "use uv" in out
    assert "legacy guidance" not in out
    assert "<project_context>" in out


def test_coding_context_falls_back_to_claude(tmp_path):
    (tmp_path / "CLAUDE.md").write_text("legacy guidance", encoding="utf-8")
    assert load_coding_context(tmp_path) is not None
    assert "legacy guidance" in build_system_prompt(tmp_path)


def test_coding_context_absent_returns_none(tmp_path):
    assert load_coding_context(tmp_path) is None


def test_assembly_order_base_pack_context(tmp_path):
    (tmp_path / "AGENTS.md").write_text("repo rules", encoding="utf-8")
    out = build_system_prompt(
        tmp_path, prompt_pack=["PACK-MARK"], today=date(2026, 6, 16)
    )
    pos = [
        out.index(x)
        for x in ("You are sake", "PACK-MARK", "repo rules", "Current date")
    ]
    assert pos == sorted(pos)

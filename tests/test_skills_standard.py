"""Agent Skills standard alignment: multi-root discovery, frontmatter, ``/skill:``."""

from __future__ import annotations

from pathlib import Path

import pytest
from prompt_toolkit.completion import CompleteEvent
from prompt_toolkit.document import Document

from sake import config
from sake.app.build import build_app_runtime
from sake.app.commands.router import SlashCommandRouter
from sake.app.extensions import (
    Skill,
    discover_skills,
    find_skill,
    format_skill_payload,
    load_skill_prompt,
    load_skills,
    make_skill_tool,
    parse_frontmatter,
    skills_menu,
)
from sake.app.inline.completer import SlashCompleter
from sake.app.tui.slash_complete import _filtered_commands
from sake.session import FileTapeStore


def _write_skill(
    root: Path, name: str, frontmatter: str = "", body: str = "BODY"
) -> Path:
    skill_dir = root / name
    skill_dir.mkdir(parents=True)
    path = skill_dir / "SKILL.md"
    path.write_text(f"---\nname: {name}\n{frontmatter}---\n{body}\n", encoding="utf-8")
    return path


def _skill(name: str, **flags: bool) -> Skill:
    return Skill(
        name=name,
        description=f"desc {name}",
        path=Path("/x") / name / "SKILL.md",
        **flags,
    )


@pytest.fixture
def isolated_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.delenv("SAKE_GLOBAL_SKILLS", raising=False)
    return home


# --- multi-root discovery (config) -----------------------------------------


def test_global_skills_dirs_env_override_is_the_only_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    override = tmp_path / "only"
    monkeypatch.setenv("SAKE_GLOBAL_SKILLS", str(override))
    assert config.global_skills_dirs() == [override]
    assert config.global_skills_dir() == override


def test_global_skills_dirs_default_precedence_low_to_high(isolated_home: Path) -> None:
    assert config.global_skills_dirs() == [
        isolated_home / ".claude" / "skills",
        isolated_home / ".agents" / "skills",
        isolated_home / ".agent" / "skills",
        Path(config.config_dir()) / "skills",
    ]
    assert config.global_skills_dir() == isolated_home / ".agent" / "skills"


def test_skill_roots_order_globals_prefs_then_workspace(
    tmp_path: Path, isolated_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "ws"
    monkeypatch.setenv("SAKE_GLOBAL_SKILLS", str(tmp_path / "global"))
    config.save_prefs(
        config.Prefs(skill_paths=["~/extra", "rel", "/abs/shared", "~/extra"])
    )
    config.save_project_prefs(workspace, config.Prefs(skill_paths=["rel", "proj-only"]))

    prefs = config.effective_prefs(workspace)
    assert prefs.skill_paths == ["~/extra", "rel", "/abs/shared", "proj-only"]
    assert config.skill_roots(workspace) == [
        tmp_path / "global",
        isolated_home / "extra",
        workspace / "rel",
        Path("/abs/shared"),
        workspace / "proj-only",
        workspace / ".claude" / "skills",
        workspace / ".agents" / "skills",
        workspace / ".sake" / "skills",
    ]
    assert config.skill_roots(workspace, config.Prefs(skill_paths=[]))[-3:] == [
        workspace / ".claude" / "skills",
        workspace / ".agents" / "skills",
        workspace / ".sake" / "skills",
    ]


def test_discover_skills_later_roots_win(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "ws"
    global_root = tmp_path / "global"
    monkeypatch.setenv("SAKE_GLOBAL_SKILLS", str(global_root))
    for root in (
        global_root,
        workspace / ".claude" / "skills",
        workspace / ".agents" / "skills",
    ):
        _write_skill(root, "shared", f"description: from {root.parent.name}\n")
    merged = discover_skills(config.skill_roots(workspace), set())
    assert find_skill(merged, "shared").description == "from .agents"

    _write_skill(workspace / ".sake" / "skills", "shared", "description: from .sake\n")
    merged = discover_skills(config.skill_roots(workspace), set())
    assert find_skill(merged, "shared").description == "from .sake"


# --- load_skills: hidden dirs + symlinks -----------------------------------


def test_load_skills_skips_hidden_dirs_such_as_trash(tmp_path: Path) -> None:
    _write_skill(tmp_path, "keep")
    _write_skill(tmp_path / ".trash", "trashed")
    _write_skill(tmp_path / ".git", "hooks")
    (tmp_path / ".DS_Store").write_text("junk", encoding="utf-8")
    assert [skill.name for skill in load_skills(tmp_path)] == ["keep"]


def test_load_skills_follows_dir_symlinks_and_skips_broken(tmp_path: Path) -> None:
    real = tmp_path / "real"
    (real / "pdf").mkdir(parents=True)
    (real / "pdf" / "SKILL.md").write_text(
        "---\ndescription: linked\n---\nBODY\n", encoding="utf-8"
    )
    root = tmp_path / "root"
    root.mkdir()
    (root / "linked-pdf").symlink_to(real / "pdf", target_is_directory=True)
    (root / "dangling").symlink_to(tmp_path / "nowhere", target_is_directory=True)

    [skill] = load_skills(root)
    assert skill.name == "linked-pdf"
    assert skill.path == root / "linked-pdf" / "SKILL.md"


# --- frontmatter ----------------------------------------------------------


def test_parse_frontmatter_block_scalars_quotes_and_continuations() -> None:
    text = (
        "---\n"
        'name:"pdf-tools"\n'
        "description: |\n"
        "  Extract text from PDFs.\n"
        "  Fill forms too.\n"
        "summary: >\n"
        "  folded\n"
        "  lines\n"
        "hint: plain scalar\n"
        "  continued here\n"
        "quote: 'single quoted'\n"
        "disable-model-invocation: true\n"
        "---\n"
        "BODY LINE\n"
    )
    meta, body = parse_frontmatter(text)
    assert meta == {
        "name": "pdf-tools",
        "description": "Extract text from PDFs. Fill forms too.",
        "summary": "folded lines",
        "hint": "plain scalar continued here",
        "quote": "single quoted",
        "disable-model-invocation": "true",
    }
    assert body == "BODY LINE\n"


@pytest.mark.parametrize(
    "text",
    ["no frontmatter\n", "---\nname: x\n", "--- \nname: x\n"],
)
def test_parse_frontmatter_without_closing_is_left_untouched(text: str) -> None:
    assert parse_frontmatter(text) == ({}, text)


def test_parse_frontmatter_empty_block_and_missing_trailing_newline() -> None:
    assert parse_frontmatter("---\n---\nbody") == ({}, "body")
    assert parse_frontmatter("---\nname: x\n---") == ({"name": "x"}, "")


@pytest.mark.parametrize(
    "key", ["disable-model-invocation", "disable_model_invocation"]
)
@pytest.mark.parametrize(
    "value, expected", [("true", True), ("yes", True), ("false", False), ("off", False)]
)
def test_disable_model_invocation_frontmatter(
    tmp_path: Path, key: str, value: str, expected: bool
) -> None:
    path = _write_skill(tmp_path, "pdf", f"{key}: {value}\n")
    [skill] = load_skills(tmp_path)
    assert skill.disable_model_invocation is expected
    assert skill.path == path
    assert _skill("plain").disable_model_invocation is False


# --- compact menu + manual-only skills -------------------------------------


def test_skills_menu_hides_manual_skills_and_stays_compact() -> None:
    long = Skill(
        name="long",
        description="word\n\nword   " * 40,
        path=Path("/x/long/SKILL.md"),
    )
    skills = [_skill("pdf"), _skill("manual", disable_model_invocation=True), long]
    menu = skills_menu(skills)
    assert "- pdf: desc pdf" in menu
    assert "manual" not in menu
    (long_line,) = [line for line in menu.splitlines() if line.startswith("- long: ")]
    description = long_line[len("- long: ") :]
    assert len(description) == 120
    assert description.endswith("…")
    assert "\n" not in description and "  " not in description
    assert skills_menu([_skill("manual", disable_model_invocation=True)]) == ""


@pytest.mark.asyncio
async def test_skill_tool_still_loads_manual_skill_by_name(tmp_path: Path) -> None:
    _write_skill(tmp_path, "manual", "disable-model-invocation: true\n")
    tool = make_skill_tool(load_skills(tmp_path))
    listing = await tool.handler(tool.input_model())
    assert "manual" not in listing.content
    loaded = await tool.handler(tool.input_model(name="manual"))
    assert loaded.content.startswith(
        f'<skill name="manual" base_dir="{(tmp_path / "manual").resolve()}">\n'
    )
    assert "\nBODY\n" in loaded.content
    assert loaded.content.endswith("</skill>")


# --- base_dir wrapping + pagination ----------------------------------------


def test_format_skill_payload_wraps_name_and_resolved_base_dir() -> None:
    skill = _skill("pdf")
    assert format_skill_payload(skill, "BODY") == (
        '<skill name="pdf" base_dir="/x/pdf">\nBODY\n</skill>'
    )


@pytest.mark.asyncio
async def test_skill_tool_pages_keep_file_offsets_and_wrap_first_and_last(
    tmp_path: Path,
) -> None:
    body = "X" * 25_000
    (tmp_path / "big").mkdir()
    (tmp_path / "big" / "SKILL.md").write_text(body, encoding="utf-8")
    tool = make_skill_tool(load_skills(tmp_path))
    open_tag = f'<skill name="big" base_dir="{(tmp_path / "big").resolve()}">\n'

    first = await tool.handler(tool.input_model(name="big"))
    assert first.content.startswith(
        open_tag + "X" * 20_000 + "\n\n[skill big truncated to 20000 of 25000 bytes — "
    )
    middle = await tool.handler(tool.input_model(name="big", offset=20_000))
    assert middle.content.startswith("X")
    assert middle.content.endswith("\n</skill>")
    assert open_tag + first.content[len(open_tag) :].split("\n\n[skill big")[
        0
    ] + middle.content.removesuffix("\n</skill>") == (open_tag + body)
    end = await tool.handler(tool.input_model(name="big", offset=25_000))
    assert "end of skill big" in end.content


# --- /skill:<name> [args] via the router -----------------------------------


async def _runtime(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    global_root = tmp_path / "global"
    monkeypatch.setenv("SAKE_GLOBAL_SKILLS", str(global_root))
    _write_skill(global_root, "pdf", "description: Fill PDFs\n", body="Use pdftotext.")
    _write_skill(
        global_root, "Manual", "disable-model-invocation: true\n", body="Manual steps."
    )
    _write_skill(global_root, "secret", "hidden: true\n", body="HIDDEN STEPS.")
    runtime = build_app_runtime(
        tmp_path, store=FileTapeStore(tmp_path / "sessions"), trusted=True
    )
    return runtime, SlashCommandRouter(runtime)


@pytest.mark.asyncio
async def test_skill_colon_runs_the_skill_body_as_the_turn_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, router = await _runtime(tmp_path, monkeypatch)
    result = await router.run("/skill:pdf")
    assert result.message == "" and result.should_quit is False
    base_dir = (tmp_path / "global" / "pdf").resolve()
    assert (
        result.prompt
        == f'<skill name="pdf" base_dir="{base_dir}">\nUse pdftotext.\n</skill>'
    )

    with_args = await router.run('/skill:pdf extract "report final.pdf"  --verbose')
    assert with_args.prompt is not None
    assert with_args.prompt.startswith(
        f'<skill name="pdf" base_dir="{base_dir}">\nUse pdftotext.\n</skill>\n\n'
    )
    assert with_args.prompt.endswith('extract "report final.pdf"  --verbose')


@pytest.mark.asyncio
async def test_skill_colon_is_case_insensitive_and_reaches_manual_or_hidden_skills(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, router = await _runtime(tmp_path, monkeypatch)
    assert (await router.run("/skill:PDF")).prompt == (
        await router.run("/skill:pdf")
    ).prompt
    assert "Manual steps." in (await router.run("/skill:manual")).prompt
    assert "HIDDEN STEPS." in (await router.run("/skill:secret")).prompt
    assert (
        "Route decisions through the tool"
        in (await router.run("/skill:compose:ask")).prompt
    )


@pytest.mark.asyncio
async def test_skill_colon_unknown_or_empty_name_is_helpful(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, router = await _runtime(tmp_path, monkeypatch)
    unknown = await router.run("/skill:nope")
    assert unknown.prompt is None
    assert (
        unknown.message == "Unknown skill: nope. Run /skills to list available skills."
    )
    assert (await router.run("/skill:")).message == "Usage: /skill:<name> [args]"


@pytest.mark.asyncio
async def test_skills_command_mentions_direct_invocation_and_tags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, router = await _runtime(tmp_path, monkeypatch)
    listing = (await router.run("/skills")).message
    assert "Run /skill:<name> [args]" in listing
    assert "  pdf  Fill PDFs" in listing
    assert "  Manual  [manual]" in listing
    assert "  secret  [hidden]" in listing
    assert "  secret  [hidden] [manual]" not in listing


@pytest.mark.asyncio
async def test_skills_command_without_skills_lists_search_roots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("SAKE_GLOBAL_SKILLS", str(tmp_path / "empty"))
    monkeypatch.setenv("SAKE_DISABLE_COMPOSE_SKILLS", "1")
    runtime = build_app_runtime(
        tmp_path, store=FileTapeStore(tmp_path / "sessions"), trusted=True
    )
    assert runtime.skills == []
    message = (await SlashCommandRouter(runtime).run("/skills")).message
    for root in (
        "~/.claude/skills",
        "~/.agents/skills",
        "~/.agent/skills",
        "~/.sake/skills",
        ".sake/skills",
    ):
        assert root in message


def test_load_skill_prompt_strips_frontmatter(tmp_path: Path) -> None:
    path = _write_skill(tmp_path, "pdf", "description: x\n")
    skill = Skill(name="pdf", description="x", path=path)
    assert load_skill_prompt(skill) == format_skill_payload(skill, "BODY")
    assert (
        load_skill_prompt(skill, "  do it  ")
        == f"{format_skill_payload(skill, 'BODY')}\n\ndo it"
    )


# --- autocomplete surfaces ---------------------------------------------------


def test_tui_autocomplete_offers_skill_entries_only_after_the_colon() -> None:
    skills = [
        _skill("pdf"),
        _skill("plan"),
        _skill("h", hidden=True),
        _skill("manual", disable_model_invocation=True),
    ]
    assert not any(name.startswith("skill:") for name, _ in _filtered_commands("/"))
    assert _filtered_commands("/ski") == [
        ("skills", "List available skills"),
        ("skill", "Enable or disable a skill"),
    ]
    assert _filtered_commands("/skill:", skills) == [
        ("skill:pdf", "desc pdf"),
        ("skill:plan", "desc plan"),
        ("skill:manual", "desc manual"),
    ]
    assert _filtered_commands("/skill:P", skills) == [
        ("skill:pdf", "desc pdf"),
        ("skill:plan", "desc plan"),
    ]
    assert _filtered_commands("/skill:pdf arg", skills) == []


def test_inline_completer_offers_skill_entries_when_runtime_exposes_skills() -> None:
    skills = [_skill("pdf"), _skill("h", hidden=True)]
    completer = SlashCompleter(dict, skills_provider=lambda: skills)
    completions = list(completer.get_completions(Document("/skill:"), CompleteEvent()))
    assert [c.text for c in completions] == ["/skill:pdf"]
    assert completions[0].display_meta[0][1] == "desc pdf"
    assert "skill:" not in " ".join(
        c.text for c in completer.get_completions(Document("/"), CompleteEvent())
    )
    assert (
        list(SlashCompleter(dict).get_completions(Document("/skill:"), CompleteEvent()))
        == []
    )


@pytest.mark.asyncio
async def test_build_app_runtime_discovers_from_every_root_and_survives_reload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("SAKE_GLOBAL_SKILLS", str(tmp_path / "global"))
    workspace = tmp_path / "ws"
    _write_skill(tmp_path / "global", "from-global")
    _write_skill(workspace / ".claude" / "skills", "from-claude")
    _write_skill(workspace / ".agents" / "skills", "from-agents")
    _write_skill(tmp_path / "extra", "from-prefs")
    config.save_project_prefs(
        workspace, config.Prefs(skill_paths=[str(tmp_path / "extra")])
    )
    (tmp_path / "extra" / ".trash").mkdir()
    _write_skill(tmp_path / "extra" / ".trash", "trashed")

    runtime = build_app_runtime(
        workspace, store=FileTapeStore(tmp_path / "sessions"), trusted=True
    )
    names = {skill.name for skill in runtime.skills}
    assert {"from-global", "from-claude", "from-agents", "from-prefs"} <= names
    assert "trashed" not in names
    runtime.reload_extensions()
    assert {skill.name for skill in runtime.skills} == names


@pytest.mark.asyncio
async def test_tui_dropdown_lists_runtime_skills_after_skill_colon(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sake.app.tui import SakeApp

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("SAKE_GLOBAL_SKILLS", str(tmp_path / "global"))
    _write_skill(tmp_path / "global", "pdf")
    _write_skill(tmp_path / "global", "hush", "hidden: true\n")
    runtime = build_app_runtime(
        tmp_path, store=FileTapeStore(tmp_path / "sessions"), trusted=True
    )
    app = SakeApp(runtime=runtime)
    async with app.run_test() as pilot:
        composer = pilot.app.query_one("#prompt-input")
        composer.text = "/skill:"
        composer.post_message(composer.TextChanged("/skill:"))
        await pilot.pause()
        dropdown = pilot.app.query_one("#slash-complete")
        assert dropdown.display is True
        names = [
            dropdown.get_option_at_index(i).command_name
            for i in range(dropdown.option_count)
        ]
        assert "skill:pdf" in names
        assert "skill:hush" not in names
        assert names and all(name.startswith("skill:") for name in names)

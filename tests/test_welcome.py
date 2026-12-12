from sake.app import welcome

_CHANGELOG = (
    "# Changelog\n\nintro line\n\n"
    "## [0.2.0] - 2026-06-17\n- newer thing\n\n"
    "## [0.1.0] - 2026-01-01\n- older thing\n"
)


def test_recent_changelog_extracts_version_blocks_skipping_intro() -> None:
    one = welcome.recent_changelog(_CHANGELOG, max_versions=1)
    assert "0.2.0" in one
    assert "0.1.0" not in one
    assert "intro line" not in one  # top matter is skipped

    two = welcome.recent_changelog(_CHANGELOG, max_versions=2)
    assert "0.2.0" in two and "0.1.0" in two

    assert welcome.recent_changelog("no version headings here") == ""


def test_recent_changelog_caps_bullet_entries() -> None:
    bullets = "\n".join(f"- entry {i}" for i in range(10))
    out = welcome.recent_changelog(f"## [0.1.0]\n{bullets}\n", max_entries=5)
    assert out.count("- entry") == 5  # capped, not the full 10
    assert "## [0.1.0]" in out  # heading kept


def test_welcome_banner_is_minimal_sake_emblem_without_command_or_changelog_wall() -> (
    None
):
    pour = welcome.welcome_banner("1.2.3", "## [1.2.3]\n- a change")
    opening = welcome.welcome_banner("1.2.3", mode="open")
    assert "s a k e" in pour
    assert "v1.2.3" in pour
    assert "v1.2.3" in opening
    assert "乾杯 · cheers" in pour
    assert "開酒 · open" in opening
    assert welcome.format_version_tag("dev") == "dev"
    assert welcome.format_version_tag("v2.0.0") == "v2.0.0"
    assert "Recent changes:" not in pour
    assert "- a change" not in pour
    assert "/provider" not in pour


def test_welcome_banner_stays_compact_and_ignores_duplicated_context_kwargs() -> None:
    with_both = welcome.welcome_banner(
        "1.2.3", workspace="~/repo", model="claude-sonnet"
    )
    bare = welcome.welcome_banner("1.2.3")
    assert with_both == bare
    assert max(len(line) for line in bare.splitlines()) <= 24


def test_format_changelog_view_supports_on_demand_display() -> None:
    rendered = welcome.format_changelog_view(_CHANGELOG)
    assert rendered.startswith("Recent changes:")
    assert "0.2.0" in rendered
    assert "newer thing" in rendered
    assert welcome.format_changelog_view("no headings") == "No changelog entries found."


def test_pixel_sake_constants_and_version_present() -> None:
    from sake.app.tui.motion.pixel_sake import OPEN_FRAMES, POUR_FRAMES

    assert OPEN_FRAMES == 22
    assert POUR_FRAMES == 12
    assert isinstance(welcome.app_version(), str) and welcome.app_version()

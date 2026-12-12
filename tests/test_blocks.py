"""Tests for the pure transcript block widgets."""

from __future__ import annotations

from textual.widgets import Static

from sake.app.tui.blocks import TaskTree, TodoChecklist, WelcomeBox


def test_welcome_box_renders_default_content() -> None:
    box = WelcomeBox()
    assert "sake ready" in str(box.visual)


def test_welcome_box_accepts_custom_content() -> None:
    box = WelcomeBox("hello world")
    assert "hello world" in str(box.visual)


def test_welcome_box_subclass_of_static() -> None:
    assert issubclass(WelcomeBox, Static)


def test_welcome_box_uses_minimal_centered_transparent_css() -> None:
    assert "border: none;" in WelcomeBox.DEFAULT_CSS
    assert "background: transparent;" in WelcomeBox.DEFAULT_CSS
    assert "content-align: center middle;" in WelcomeBox.DEFAULT_CSS
    assert "border: round" not in WelcomeBox.DEFAULT_CSS


def test_tasktree_single_child_uses_last_marker() -> None:
    tree = TaskTree('Search(pattern: "**/*.go")', ["Found 0 files"])
    rendered = str(tree.visual)
    assert 'Search(pattern: "**/*.go")' in rendered
    assert "└ Found 0 files" in rendered
    assert "├ " not in rendered


def test_tasktree_multiple_children_marks_only_last() -> None:
    tree = TaskTree(
        "Search(pattern: '**/*.go')",
        ["Found 0 files", "Indexing…", "Done"],
    )
    rendered = str(tree.visual)
    # First two children use ├, last uses └.
    assert "├ Found 0 files" in rendered
    assert "├ Indexing…" in rendered
    assert "└ Done" in rendered


def test_tasktree_header_rendered_before_children() -> None:
    tree = TaskTree("HEADER", ["child1", "child2"])
    rendered = str(tree.visual)
    lines = rendered.split("\n")
    assert lines[0] == "HEADER"
    assert lines[1] == "├ child1"
    assert lines[2] == "└ child2"


def test_tasktree_update_children_replaces_content() -> None:
    tree = TaskTree("INITIAL", ["a"])
    tree.update_children("UPDATED", ["x", "y"])
    rendered = str(tree.visual)
    assert "UPDATED" in rendered
    assert "├ x" in rendered
    assert "└ y" in rendered
    assert "INITIAL" not in rendered


def test_tasktree_no_children_renders_only_header() -> None:
    tree = TaskTree("ONLY HEADER")
    rendered = str(tree.visual)
    assert rendered == "ONLY HEADER"


def test_todochecklist_checked_uses_strike_style() -> None:
    checklist = TodoChecklist(["[x] done thing"])
    spans = checklist.renderable_text.spans
    styles = [span.style for span in spans]
    assert "strike" in styles


def test_todochecklist_unchecked_has_no_strike_style() -> None:
    checklist = TodoChecklist(["[ ] todo thing"])
    styles = [span.style for span in checklist.renderable_text.spans]
    assert "strike" not in styles


def test_todochecklist_dash_prefix_checked_uses_strike() -> None:
    checklist = TodoChecklist(["- [x] finished"])
    rendered = str(checklist.renderable_text)
    assert "finished" in rendered
    styles = [span.style for span in checklist.renderable_text.spans]
    assert "strike" in styles


def test_todochecklist_dash_prefix_unchecked_no_strike() -> None:
    checklist = TodoChecklist(["- [ ] still pending"])
    styles = [span.style for span in checklist.renderable_text.spans]
    assert "strike" not in styles
    assert "○" in str(checklist.renderable_text)


def test_todochecklist_markers_present() -> None:
    checklist = TodoChecklist(["[x] a", "[ ] b"])
    rendered = str(checklist.renderable_text)
    assert "✓" in rendered
    assert "○" in rendered


def test_todochecklist_update_items_replaces_content() -> None:
    checklist = TodoChecklist(["[x] old"])
    checklist.update_items(["[ ] new1", "[ ] new2"])
    rendered = str(checklist.renderable_text)
    assert "old" not in rendered
    assert "new1" in rendered
    assert "new2" in rendered
    # Two pending items means no strike style.
    styles = [span.style for span in checklist.renderable_text.spans]
    assert "strike" not in styles


def test_todochecklist_empty_renders_empty() -> None:
    checklist = TodoChecklist()
    assert str(checklist.renderable_text) == ""


# ---------------------------------------------------------------------------
# Markup-injection regression: literal "[" in content must not be parsed as a
# Rich tag. Static defaults to markup=True, which would either mis-render
# "[red]...[/]" or raise MarkupError on an unknown tag like "[notes]".
# ---------------------------------------------------------------------------


def test_tasktree_literal_brackets_render_verbatim() -> None:
    """A child containing literal '[notes].md' renders as-is, not as a tag."""
    tree = TaskTree("read", ["path=[notes].md"])
    rendered = str(tree.visual)
    # The literal bracket pair survives in the rendered output.
    assert "[notes]" in rendered


def test_tasktree_unknown_tag_does_not_raise() -> None:
    """'[urgent]' would be an unknown Rich tag (MarkupError); markup=False
    must render it as literal text without raising."""
    tree = TaskTree("edit", ["[urgent] fix"])  # must not raise
    assert "[urgent]" in str(tree.visual)


def test_tasktree_red_tag_is_not_interpreted() -> None:
    """A '[red]hi[/]' payload must NOT be applied as styling."""
    tree = TaskTree("x", ["payload=[red]hi[/]"])
    rendered = str(tree.visual)
    # The literal text survives intact; no styling spans get created.
    assert "[red]hi[/]" in rendered
    assert not tree.visual.spans


def test_welcomebox_literal_brackets_render_verbatim() -> None:
    """WelcomeBox shows version/changelog text that may contain '[' — must
    render literally, never as markup."""
    box = WelcomeBox("sake v1 [notes section]")
    assert "[notes section]" in str(box.visual)


def test_todochecklist_checked_content_with_brackets_renders_literal() -> None:
    """A checked item whose text contains '[x]'-unrelated brackets must
    render the bracket verbatim and still get the strike style."""
    checklist = TodoChecklist(["[x] fix [notes].md"])  # must not raise
    rendered = str(checklist.renderable_text)
    assert "[notes]" in rendered
    # strike style is still applied via the widget's Text styling.
    styles = [span.style for span in checklist.renderable_text.spans]
    assert "strike" in styles


def test_todochecklist_pending_content_with_brackets_renders_literal() -> None:
    """Unchecked item with a literal '[tag]' renders verbatim, no strike."""
    checklist = TodoChecklist(["[ ] review [PR-42]"])  # must not raise
    rendered = str(checklist.renderable_text)
    assert "[PR-42]" in rendered
    styles = [span.style for span in checklist.renderable_text.spans]
    assert "strike" not in styles

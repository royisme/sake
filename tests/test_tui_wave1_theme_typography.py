"""Integration coverage for theme switching and prose/code typography."""

from __future__ import annotations

import asyncio
import shlex
import shutil
import sys
from pathlib import Path
from typing import Any, Literal

import pytest
from textual.widgets import Button, Label, Markdown
from textual.widgets._markdown import MarkdownH1, MarkdownParagraph, MarkdownTable

from sake.app.build import build_app_runtime
from sake.app.tui import SakeApp
from sake.app.tui.code_fence import SakeCodeFence
from sake.app.tui.statusbar import StatusBar, StatusBarData
from sake.app.tui.theme import get_theme, theme_for_app
from sake.app.tui.widgets import AssistantMessageView, Composer
from sake.config import load_prefs
from sake.session import FileTapeStore


def _build_app(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, no_color: bool = False
) -> SakeApp:
    monkeypatch.setenv("SAKE_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    if no_color:
        monkeypatch.setenv("NO_COLOR", "1")
    else:
        monkeypatch.delenv("NO_COLOR", raising=False)
    runtime = build_app_runtime(tmp_path, store=FileTapeStore(tmp_path / "sessions"))
    return SakeApp(runtime=runtime, trusted=True)


def _clipboard_command_name() -> str:
    if sys.platform == "darwin":
        return "pbcopy"
    if sys.platform.startswith("linux"):
        return "wl-copy"
    return "clip"


def _install_clipboard_script(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    record: Path,
    *,
    exit_code: int = 0,
) -> None:
    for name in ("SSH_CONNECTION", "SSH_TTY"):
        monkeypatch.delenv(name, raising=False)
    cat = shutil.which("cat") or next(
        (path for path in ("/bin/cat", "/usr/bin/cat") if Path(path).exists()), None
    )
    assert cat is not None
    script = tmp_path / _clipboard_command_name()
    body = f"{cat} > {shlex.quote(str(record))}\n"
    if exit_code:
        body += f"exit {exit_code}\n"
    script.write_text(f"#!/bin/sh\n{body}", encoding="utf-8")
    script.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))


async def _wait_button_label(pilot: Any, button: Button, expected: str) -> None:
    for _ in range(50):
        if str(button.label) == expected:
            return
        await asyncio.sleep(0.05)
        await pilot.pause()
    raise AssertionError(f"button label stayed {button.label!r}, expected {expected!r}")


async def _mount_assistant(pilot: Any, markdown: str) -> AssistantMessageView:
    view = AssistantMessageView(classes="assistant")
    await pilot.app.query_one("#transcript").mount(view)
    await view.update(markdown)
    await pilot.pause()
    return view


@pytest.mark.asyncio
async def test_default_theme_is_ink_and_switching_persists_and_keeps_draft(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        assert app.theme == "sake-ink"
        composer = pilot.app.query_one("#prompt-input", Composer)
        composer.text = "first draft line\nsecond draft line"
        composer.move_cursor((1, 5))
        await pilot.pause()
        cursor = composer.selection.start
        assert cursor == (1, 5)
        for name in ("sake-paper", "sake-dark", "sake-light", "sake-ink"):
            await pilot.app.controller._apply_theme([name])
            await pilot.pause()
            assert app.theme == name
            assert load_prefs().theme == name
            assert composer.text == "first draft line\nsecond draft line"
            assert composer.selection.start == cursor


@pytest.mark.asyncio
async def test_prose_capped_at_100_while_fence_and_table_use_full_width(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test(size=(140, 40)) as pilot:
        markdown = (
            "# Heading "
            + "x" * 120
            + "\n\n"
            + "word " * 40
            + "\n\n"
            + "```python\n"
            + "\n".join(f"line {i} " + "y" * 120 for i in range(6))
            + "\n```\n\n"
            + "| a | b |\n|---|---|\n| "
            + "z" * 60
            + " | "
            + "w" * 60
            + " |\n"
        )
        view = await _mount_assistant(pilot, markdown)

        paragraph = view.query_one(MarkdownParagraph)
        assert paragraph.region.width == 100
        heading = view.query_one(MarkdownH1)
        assert heading.region.width == 100
        assert heading.styles.text_align == "left"
        assert heading.styles.content_align_horizontal == "left"
        assert "underline" not in str(heading.styles.text_style)

        fence = view.query_one(SakeCodeFence)
        assert fence.region.width > 100
        assert view.query_one(MarkdownTable).region.width > 100


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX sh clipboard stub")
@pytest.mark.asyncio
async def test_code_fence_compact_short_output_and_copy_header_for_long_block(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test(size=(120, 40)) as pilot:
        markdown = (
            "```\nshort output one\nshort output two\n```\n\n"
            "```python\n" + "\n".join(f"line {i}" for i in range(6)) + "\n```\n"
        )
        view = await _mount_assistant(pilot, markdown)
        fences = list(view.query(SakeCodeFence))
        assert len(fences) == 2

        short, long_block = fences
        assert short.has_class("-compact")
        assert short.query_one(".code-fence-header").display is False
        assert long_block.has_class("-compact") is False
        assert long_block.query_one(".code-fence-header").display is True
        language = long_block.query_one(".code-fence-language", Label)
        assert language.render().plain == "python"

        button = long_block.query_one(".code-copy-button", Button)
        assert button.label == "Copy"
        assert button.can_focus is False
        assert button.FOCUS_ON_CLICK is False
        assert button.content_size.height >= 1
        assert "Copy" in button.render().plain
        await pilot.pause()
        assert "Copy" in button.render_line(0).text

        composer = pilot.app.query_one("#prompt-input", Composer)
        composer.text = "still typing"
        composer.move_cursor((0, len("still typing")))
        composer.focus()
        await pilot.pause()
        assert pilot.app.focused is composer

        record = tmp_path / "copied.bin"
        _install_clipboard_script(tmp_path, monkeypatch, record)
        await pilot.click(button)
        await _wait_button_label(pilot, button, "Copied")
        assert record.read_bytes() == long_block.code.encode("utf-8")
        assert button.content_size.height >= 1
        assert "Copied" in button.render().plain
        await pilot.pause()
        assert "Copied" in button.render_line(0).text
        assert long_block._copy_timer is not None
        assert pilot.app.focused is composer
        await pilot.press("!")
        await pilot.pause()
        assert composer.text == "still typing!"

        await long_block.remove()
        await pilot.pause()
        assert long_block._copy_timer is None


@pytest.mark.asyncio
async def test_copy_button_uses_the_terminal_without_clipboard_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test(size=(120, 40)) as pilot:
        markdown = "```python\n" + "\n".join(f"line {i}" for i in range(6)) + "\n```\n"
        view = await _mount_assistant(pilot, markdown)
        button = view.query_one(".code-copy-button", Button)

        empty_bin = tmp_path / "empty-bin"
        empty_bin.mkdir()
        monkeypatch.setenv("PATH", str(empty_bin))
        await pilot.click(button)
        await _wait_button_label(pilot, button, "Sent to terminal")
        assert button.content_size.height >= 1
        assert "Sent to terminal" in button.render().plain
        await pilot.pause()
        assert "Sent to terminal" in button.render_line(0).text


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX sh clipboard stub")
@pytest.mark.asyncio
async def test_copy_button_uses_the_terminal_when_command_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test(size=(120, 40)) as pilot:
        markdown = "```python\n" + "\n".join(f"line {i}" for i in range(6)) + "\n```\n"
        view = await _mount_assistant(pilot, markdown)
        fence = view.query_one(SakeCodeFence)
        button = view.query_one(".code-copy-button", Button)

        record = tmp_path / "failed.bin"
        _install_clipboard_script(tmp_path, monkeypatch, record, exit_code=1)
        await pilot.click(button)
        await _wait_button_label(pilot, button, "Sent to terminal")
        assert record.read_bytes() == fence.code.encode("utf-8")
        assert button.content_size.height >= 1
        assert "Sent to terminal" in button.render().plain
        await pilot.pause()
        assert "Sent to terminal" in button.render_line(0).text


@pytest.mark.asyncio
async def test_code_fence_bracket_language_and_line_count_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test(size=(120, 40)) as pilot:
        markdown = (
            "```python [/]\n"
            + "\n".join(f"a{i}" for i in range(6))
            + "\n```\n\n"
            + "```\n"
            + "\n".join(f"b{i}" for i in range(4))
            + "\n```\n\n"
            + "```\n"
            + "\n".join(f"c{i}" for i in range(5))
            + "\n```\n"
        )
        view = await _mount_assistant(pilot, markdown)
        fences = list(view.query(SakeCodeFence))
        assert len(fences) == 3
        bracketed, four_lines, five_lines = fences
        language = bracketed.query_one(".code-fence-language", Label)
        assert language.render().plain == "python [/]"
        assert four_lines.has_class("-compact")
        assert four_lines.query_one(".code-fence-header").display is False
        assert five_lines.has_class("-compact") is False
        assert five_lines.query_one(".code-fence-header").display is True
        assert (
            five_lines.query_one(".code-fence-language", Label).render().plain == "text"
        )


@pytest.mark.asyncio
async def test_streaming_fence_growth_drops_compact_and_shows_header(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test(size=(120, 40)) as pilot:
        view = AssistantMessageView(classes="assistant")
        await pilot.app.query_one("#transcript").mount(view)
        stream = Markdown.get_stream(view)
        try:
            await stream.write("```\na\nb\nc\n")
            await pilot.pause()
            fence = view.query_one(SakeCodeFence)
            assert fence.has_class("-compact")
            assert fence.query_one(".code-fence-header").display is False
            await stream.write("d\ne\nf\n```\n")
            await pilot.pause()
        finally:
            await stream.stop()
        await pilot.pause()
        fence = view.query_one(SakeCodeFence)
        assert fence.has_class("-compact") is False
        assert fence.query_one(".code-fence-header").display is True
        assert fence.query_one(".code-fence-language", Label).render().plain == "text"
        assert fence.code == "a\nb\nc\nd\ne\nf"


@pytest.mark.asyncio
async def test_no_color_suppresses_theme_colors_but_keeps_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _build_app(tmp_path, monkeypatch, no_color=True)
    modes: tuple[Literal["ink", "paper", "dark", "light"], ...] = (
        "ink",
        "paper",
        "dark",
        "light",
    )
    for mode in modes:
        theme = get_theme(mode)
        assert theme.no_color is True
        assert theme.get("fg") == ""
        assert theme.state_color("done") == ""
        assert "#" not in theme.style("fg", bg="bg", bold=True)
        assert theme.state("done").glyph
    text = StatusBar._build_text(
        StatusBarData(pwd="~", branch="main", git_dirty=True, ctx_pct=90.0),
        120,
        theme=get_theme("paper", no_color=True),
    )
    assert text.plain
    assert all("#" not in str(span.style) for span in text.spans)

    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        assert theme_for_app(app).get("fg") == ""
        markdown = "```python\n" + "\n".join(f"line {i}" for i in range(6)) + "\n```\n"
        view = await _mount_assistant(pilot, markdown)
        fence = view.query_one(SakeCodeFence)
        assert fence.query_one(".code-fence-header").display is True
        assert fence.query_one(".code-fence-language", Label).render().plain == "python"
        assert "line 0" in fence.code
        assert view.query_one(".code-copy-button", Button).render().plain == "Copy"
        assert app.theme == "sake-ink"

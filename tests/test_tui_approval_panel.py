"""ApprovalPanel detection, parsing, and pilot key handling."""

import asyncio
from typing import Any

import pytest
from textual.app import App, ComposeResult
from textual.widgets import Input

from sake.agent.harness.ask import Choice, Question
from sake.app.commands.picker import PickerOption, PickerRequest
from sake.app.tui.approval_panel import (
    ApprovalPanel,
    is_approval_question,
    parse_approval_prompt,
)


def _question(
    values: list[str],
    prompt: str = "Allow tool `bash`?\n\nls -la",
) -> Question:
    return Question(
        prompt=prompt,
        options=[Choice(label=value, value=value) for value in values],
    )


class _ApprovalApp(App[None]):
    def __init__(self, panel: ApprovalPanel) -> None:
        super().__init__()
        self._panel = panel

    def compose(self) -> ComposeResult:
        yield self._panel


async def _ask(
    pilot: Any, panel: ApprovalPanel, question: Question
) -> asyncio.Task[tuple[str, bool]]:
    task = asyncio.create_task(panel.ask_approval(question))
    await pilot.pause()
    return task


def test_is_approval_question_bash_approval_true() -> None:
    assert is_approval_question(_question(["once", "always", "deny"]))


def test_is_approval_question_swarm_approval_true() -> None:
    question = _question(
        ["allow_once", "allow_session", "deny"],
        prompt="[swarm:worker] Allow tool `write`?\n\npath=x",
    )
    assert is_approval_question(question)


def test_is_approval_question_picker_request_false() -> None:
    request = PickerRequest(
        prompt="Allow tool `bash`?",
        options=[PickerOption(label="once", value="once")],
    )
    assert not is_approval_question(request)


def test_is_approval_question_model_picker_false() -> None:
    request = PickerRequest(
        prompt="Select a model",
        options=[PickerOption(label="gpt-x", value="gpt-x")],
    )
    assert not is_approval_question(request)


def test_is_approval_question_exit_confirm_false() -> None:
    question = _question(
        ["accept", "deny"],
        prompt="Stop 2 active session(s) and exit?",
    )
    assert not is_approval_question(question)


def test_is_approval_question_without_deny_false() -> None:
    assert not is_approval_question(_question(["once", "always"]))


def test_parse_approval_prompt_bash() -> None:
    parts = parse_approval_prompt("Allow tool `bash`?\n\nrm -rf ./cache")
    assert parts.prefix == ""
    assert parts.tool_name == "bash"
    assert parts.detail == "rm -rf ./cache"
    assert parts.is_shell


def test_parse_approval_prompt_non_bash() -> None:
    parts = parse_approval_prompt("Allow tool `write`?\n\npath=notes.txt")
    assert parts.tool_name == "write"
    assert parts.detail == "path=notes.txt"
    assert not parts.is_shell


def test_parse_approval_prompt_swarm_prefix() -> None:
    parts = parse_approval_prompt("[swarm:worker] Allow tool `bash`?\n\nls")
    assert parts.prefix == "[swarm:worker]"
    assert parts.tool_name == "bash"
    assert parts.detail == "ls"
    assert parts.is_shell


@pytest.mark.asyncio
async def test_press_y_resolves_once() -> None:
    panel = ApprovalPanel()
    async with _ApprovalApp(panel).run_test() as pilot:
        task = await _ask(pilot, panel, _question(["once", "always", "deny"]))
        assert panel.is_open
        await pilot.press("y")
        assert await task == ("once", False)
        await pilot.pause()
        assert not panel.is_open


@pytest.mark.asyncio
async def test_press_a_resolves_always() -> None:
    panel = ApprovalPanel()
    async with _ApprovalApp(panel).run_test() as pilot:
        task = await _ask(pilot, panel, _question(["once", "always", "deny"]))
        await pilot.press("a")
        assert await task == ("always", False)


@pytest.mark.asyncio
async def test_press_a_ignored_without_always() -> None:
    panel = ApprovalPanel()
    async with _ApprovalApp(panel).run_test() as pilot:
        task = await _ask(pilot, panel, _question(["once", "deny"]))
        await pilot.press("a")
        await pilot.pause()
        assert not task.done()
        await pilot.press("y")
        assert await task == ("once", False)


@pytest.mark.asyncio
async def test_actions_hide_allow_session_without_always() -> None:
    from textual.widgets import Static

    panel = ApprovalPanel()
    async with _ApprovalApp(panel).run_test() as pilot:
        task = await _ask(pilot, panel, _question(["once", "deny"]))
        actions = panel.query_one("#approval-actions", Static)
        assert "Allow session" not in str(actions.content)
        await pilot.press("n")
        assert await task == ("deny", False)
        task = await _ask(pilot, panel, _question(["once", "allow_session", "deny"]))
        assert "Allow session" in str(actions.content)
        await pilot.press("a")
        assert await task == ("allow_session", False)


@pytest.mark.asyncio
async def test_long_detail_scrolls_with_page_down() -> None:
    from textual.containers import VerticalScroll

    panel = ApprovalPanel()
    long_prompt = "Allow tool `run_code`?\n\n" + "\n".join(
        f"line {i} " + "x" * 40 for i in range(60)
    )
    async with _ApprovalApp(panel).run_test(size=(60, 20)) as pilot:
        task = await _ask(pilot, panel, _question(["once", "deny"], prompt=long_prompt))
        detail = panel.query_one("#approval-detail", VerticalScroll)
        await pilot.pause()
        assert detail.max_scroll_y > 0
        await pilot.press("pagedown")
        await pilot.pause()
        assert detail.scroll_offset.y > 0
        await pilot.press("n")
        assert await task == ("deny", False)


def test_hints_for_state_hides_allow_session_when_absent() -> None:
    from sake.app.tui.key_hints import hints_for_state

    left_with, _ = hints_for_state("awaiting")
    assert ("a", "Allow session") in [(h.key, h.label) for h in left_with]
    left_without, _ = hints_for_state("awaiting", allow_session=False)
    assert [(h.key, h.label) for h in left_without] == [
        ("y", "Allow once"),
        ("e", "Edit"),
        ("n", "Deny"),
    ]


@pytest.mark.asyncio
async def test_press_n_resolves_deny_not_cancelled() -> None:
    panel = ApprovalPanel()
    async with _ApprovalApp(panel).run_test() as pilot:
        task = await _ask(pilot, panel, _question(["once", "always", "deny"]))
        await pilot.press("n")
        assert await task == ("deny", False)


@pytest.mark.asyncio
async def test_press_escape_resolves_deny_cancelled() -> None:
    panel = ApprovalPanel()
    async with _ApprovalApp(panel).run_test() as pilot:
        task = await _ask(pilot, panel, _question(["once", "always", "deny"]))
        await pilot.press("escape")
        assert await task == ("deny", True)


@pytest.mark.asyncio
async def test_unhandled_key_is_ignored_while_open() -> None:
    panel = ApprovalPanel()
    async with _ApprovalApp(panel).run_test() as pilot:
        task = await _ask(pilot, panel, _question(["once", "deny"]))
        await pilot.press("x")
        await pilot.pause()
        assert not task.done()
        await pilot.press("y")
        assert await task == ("once", False)


@pytest.mark.asyncio
async def test_edit_escape_returns_then_enter_resolves_with_edited_command() -> None:
    panel = ApprovalPanel()
    async with _ApprovalApp(panel).run_test() as pilot:
        task = await _ask(pilot, panel, _question(["once", "deny"]))
        await pilot.press("e")
        await pilot.pause()
        edit_input = panel.query_one("#approval-edit-input", Input)
        assert edit_input.value == "ls -la"
        await pilot.press("escape")
        await pilot.pause()
        assert panel.is_open
        assert not task.done()
        await pilot.press("e")
        await pilot.pause()
        edit_input.value = "echo edited"
        await pilot.press("enter")
        assert await task == ("deny", False)
        assert panel.edited_command == "echo edited"


@pytest.mark.asyncio
async def test_edit_resolves_edit_value_when_offered() -> None:
    panel = ApprovalPanel()
    async with _ApprovalApp(panel).run_test() as pilot:
        task = await _ask(pilot, panel, _question(["once", "edit", "deny"]))
        await pilot.press("e")
        await pilot.pause()
        panel.query_one("#approval-edit-input", Input).value = "echo hi"
        await pilot.press("enter")
        assert await task == ("deny", False)
        assert panel.edited_command == "echo hi"


@pytest.mark.asyncio
async def test_cancel_aborts_pending_approval() -> None:
    panel = ApprovalPanel()
    async with _ApprovalApp(panel).run_test() as pilot:
        task = await _ask(pilot, panel, _question(["once", "always", "deny"]))
        panel.cancel()
        assert await task == ("deny", True)
        await pilot.pause()
        assert not panel.is_open


@pytest.mark.asyncio
async def test_run_scoped_option_is_labelled_allow_this_run() -> None:
    from textual.widgets import Static

    panel = ApprovalPanel()
    async with _ApprovalApp(panel).run_test() as pilot:
        task = await _ask(pilot, panel, _question(["once", "allow_run", "deny"]))
        actions = str(panel.query_one("#approval-actions", Static).content)
        assert "Allow this run" in actions
        assert "Allow session" not in actions
        await pilot.press("a")
        assert await task == ("allow_run", False)


def test_key_hint_bar_names_the_run_scope() -> None:
    from sake.app.tui.key_hints import KeyHintBar

    bar = KeyHintBar("awaiting")
    bar.set_allow_session(True, label="Allow this run")
    assert "Allow this run" in str(bar._applied_text)
    bar.set_allow_session(True)
    assert "Allow session" in str(bar._applied_text)

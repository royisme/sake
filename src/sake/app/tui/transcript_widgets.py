"""Transcript and inline prompt widgets: messages, spinner, and radio select."""

from __future__ import annotations

import asyncio
from typing import Any, ClassVar

from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Vertical
from textual.widgets import Label, Markdown, OptionList, Static
from textual.widgets.option_list import Option

from sake.app.tui.code_fence import SakeCodeFence
from sake.app.tui.menu_list import MenuList
from sake.app.tui.motion import WaitLine


class MessageView(Static):
    """One transcript message."""

    ALLOW_SELECT = True

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("ctrl+a", "select_all", "Select all", show=False),
    ]

    def __init__(self, content: str = "", **kwargs: Any) -> None:
        super().__init__(content, markup=False, **kwargs)
        self.text = content

    def set_text(self, content: str) -> None:
        """Update the rendered content and test-visible text."""
        self.text = content
        self.update(content)

    def action_select_all(self) -> None:
        self.text_select_all()


class AssistantMessageView(Markdown):
    """Assistant message rendered as Markdown (streaming-friendly)."""

    ALLOW_SELECT = True

    BLOCKS = {  # noqa: RUF012
        **Markdown.BLOCKS,
        "fence": SakeCodeFence,
        "code_block": SakeCodeFence,
    }

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("ctrl+a", "select_all", "Select all", show=False),
    ]

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

    @property
    def text(self) -> str:
        """Accumulated markdown source (compat with ``MessageView.text``)."""
        return self.source

    def action_select_all(self) -> None:
        self.text_select_all()


class ActionSpinner(WaitLine):
    """Transcript waiting widget shown while the agent works."""

    def __init__(self, label: str | None = None, **kwargs: Any) -> None:
        super().__init__(label=label, kind="model_wait", **kwargs)


class InlineRadioSelect(Vertical):
    """In-transcript radio prompt: question label + focusable OptionList."""

    DEFAULT_CSS = """
    InlineRadioSelect {
        height: auto;
    }
    InlineRadioSelect OptionList {
        height: auto;
    }
    """

    def __init__(
        self,
        question: str,
        options: list[str],
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._question = question
        self._options = options
        self.result: asyncio.Future[str] | None = None

    def compose(self) -> ComposeResult:
        yield Label(self._question)
        yield MenuList(
            *[Option(opt, id=f"opt_{i}") for i, opt in enumerate(self._options)],
        )

    def on_mount(self) -> None:
        if self.result is None:
            self.result = asyncio.get_running_loop().create_future()
        self.query_one(OptionList).focus()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        """Resolve the future with the selected option's prompt text."""
        if self.result is not None and not self.result.done():
            self.result.set_result(str(event.option.prompt))
        self.remove()

    async def ask(self) -> str:
        """Await until the user makes a selection. Returns the chosen option text."""
        assert self.result is not None, "ask() called before mount"
        return await self.result


__all__ = [
    "ActionSpinner",
    "AssistantMessageView",
    "InlineRadioSelect",
    "MessageView",
]

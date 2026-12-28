"""Non-full-screen inline picker and guided login wizard."""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Callable
from functools import lru_cache
from typing import Any

from prompt_toolkit import Application
from prompt_toolkit.application.current import get_app_or_none
from prompt_toolkit.buffer import Buffer
from prompt_toolkit.data_structures import Point
from prompt_toolkit.formatted_text import StyleAndTextTuples
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.layout import HSplit, Layout, VSplit, Window
from prompt_toolkit.layout.controls import BufferControl, FormattedTextControl
from prompt_toolkit.layout.dimension import Dimension
from prompt_toolkit.layout.screen import Char
from prompt_toolkit.styles import Style
from rich.cells import cell_len, chop_cells

from sake import auth
from sake.agent.harness.ask import Choice, Question
from sake.app.commands.picker import SESSION_ONLY, PickerOption, PickerRequest
from sake.app.inline.actions import create_inline_output
from sake.app.level_track import layout_track
from sake.provider.exceptions import LlmError

InlinePickerInput = Question | PickerRequest

MAX_VISIBLE_OPTIONS = 10
CUSTOM_LABEL = "+ Custom model…"
PROVIDER_TYPES = ("openai", "anthropic", "google")
FOOTER = "↑/↓ move · Enter select · Esc cancel"
SLIDER_FOOTER = "←/→ adjust · Enter save as default · s this session only · Esc cancel"
CUSTOM_FOOTER = "Enter confirm · Esc back"
SELECTED = "› "  # noqa: RUF001 - accent caret

# Sentinel row, compared by identity so it can never collide with a real value.
_CUSTOM = Choice(label=CUSTOM_LABEL, value="__custom_model__")

STYLE = Style.from_dict(
    {
        "header": "#888888",
        "filter": "bold #5f87d7",
        "selected": "reverse bold",
        "custom": "#00afaf",
        "footer": "#888888",
    }
)


class _Picker:
    """Selection state of one inline pick, independent of prompt_toolkit."""

    def __init__(self, question: InlinePickerInput) -> None:
        self.question = question
        self.query = ""
        self.index = 0
        self.scroll = 0
        self.custom = False
        self.slider = False
        self.result: str | None = None
        if isinstance(question, PickerRequest):
            self._custom_choice: Choice | PickerOption = PickerOption(
                label=question.custom_label, value="__custom_value__"
            )
            self.slider = question.slider
            default_footer = SLIDER_FOOTER if question.slider else FOOTER
            self._footer_text = question.footer_hint or default_footer
            values = [option.value for option in question.options]
            if question.initial in values:
                self.index = values.index(question.initial)
        else:
            self._custom_choice = _CUSTOM
            self._footer_text = FOOTER

    def rows(self) -> list[Choice | PickerOption]:
        options: list[Choice | PickerOption] = list(self.question.options)
        if self.question.searchable and self.query:
            needle = self.query.lower()
            options = [c for c in options if needle in c.label.lower()]
        return (
            [*options, self._custom_choice] if self.question.allow_custom else options
        )

    def selected(self) -> Choice | PickerOption | None:
        rows = self.rows()
        return rows[self.index] if 0 <= self.index < len(rows) else None

    def slide(self, delta: int) -> None:
        """Move without wrapping, so the ends of the scale feel like ends."""
        self.index = max(0, min(self.index + delta, len(self.rows()) - 1))

    def slider_lines(self, width: int) -> StyleAndTextTuples:
        rows = self.rows()
        track = layout_track([row.label for row in rows], self.index, width - 1)
        lines: StyleAndTextTuples = [
            ("class:header", track.ends + "\n"),
            ("class:header", track.rail[0]),
            ("class:filter", track.rail[1]),
            ("class:header", track.rail[2] + "\n"),
        ]
        for index, cell in enumerate(track.labels):
            if index != self.index:
                lines.append(("", cell))
                continue
            label = rows[index].label
            start = max(0, cell.index(label) - 1)
            end = cell.index(label) + len(label) + 1
            lines += [
                ("", cell[:start]),
                ("class:selected", cell[start:end]),
                ("", cell[end:]),
            ]
        note = getattr(rows[self.index], "description", "")
        return [*lines, ("class:header", f"\n{note}")]

    def move(self, delta: int) -> None:
        if rows := self.rows():
            self.index = (self.index + delta) % len(rows)

    def set_query(self, query: str) -> None:
        if not self.question.searchable:
            return
        self.query = query.strip()
        self.index = 0

    def viewport(self) -> tuple[int, int]:
        total = len(self.rows())
        if total <= MAX_VISIBLE_OPTIONS:
            return 0, total
        start = min(max(0, self.index - MAX_VISIBLE_OPTIONS // 2), total - 10)
        return start, start + MAX_VISIBLE_OPTIONS

    def header(self, width: int | None = None) -> StyleAndTextTuples:
        if not (prompt := self.question.prompt):
            return []
        text = prompt if width is None else "\n".join(_wrap(prompt, width))
        return [("class:header", text)]

    def scroll_by(self, delta: int, height: int, total: int) -> None:
        self.scroll = max(0, min(self.scroll + delta, total - height))

    def clamp_scroll(self, width: int, height: int) -> int:
        """Tighten ``scroll`` to the wrapped prompt at the current size.

        Widening the terminal reduces wrapped rows; without this the cursor
        row lands past the last line and rendering clears the approval.
        """
        if not self.question.prompt:
            self.scroll = 0
            return self.scroll
        text = "".join(part[1] for part in self.header(width))
        total = text.count("\n") + 1 if text else 0
        self.scroll = max(0, min(self.scroll, max(0, total - height)))
        return self.scroll

    def footer(self) -> StyleAndTextTuples:
        return [("class:footer", CUSTOM_FOOTER if self.custom else self._footer_text)]

    def list_lines(self, width: int) -> StyleAndTextTuples:
        if self.slider:
            return self.slider_lines(width)
        start, end = self.viewport()
        rows = self.rows()
        fragments: StyleAndTextTuples = []
        for index in range(start, end):
            if fragments:
                fragments.append(("", "\n"))
            choice = rows[index]
            selected = index == self.index
            style = "class:selected" if selected else ""
            if not selected and choice is self._custom_choice:
                style = "class:custom"
            marker = SELECTED if selected else "  "
            fragments.append((style, _clip(marker + choice.label, width)))
        return fragments


@lru_cache(maxsize=4)
def _wrap(text: str, width: int) -> tuple[str, ...]:
    """Split into screen rows, measuring characters as prompt_toolkit draws them."""
    rows: list[str] = []
    for line in text.split("\n"):
        row, used = "", 0
        for char in line:
            size = Char(char).width
            if row and used + size > width:
                rows.append(row)
                row, used = "", 0
            row += char
            used += size
        rows.append(row)
    return tuple(rows)


def _clip(text: str, width: int) -> str:
    if width <= 0:
        return ""
    if cell_len(text) <= width:
        return text
    return f"{chop_cells(text, width - 1)[0]}…" if width > 1 else "…"


def _columns() -> int:
    app = get_app_or_none()
    return app.output.get_size().columns if app is not None else 80


async def maybe_await(value: Any) -> Any:
    """Await ``value`` when it is awaitable, else return it directly."""
    return await value if inspect.isawaitable(value) else value


def _build_app(state: _Picker, input: Any, output: Any) -> Application[None]:
    question = state.question
    bindings = KeyBindings()
    filter_buffer = Buffer(on_text_changed=lambda buf: state.set_query(buf.text))
    model_buffer = Buffer()

    def show(app: Application[None], custom: bool) -> None:
        app.layout.container = container(custom)
        app.layout.focus(model_window if custom else list_focus())
        app.invalidate()

    # prompt_toolkit scrolls only unwrapped windows, and only to keep the cursor
    # visible, so the text is wrapped beforehand and the cursor marks the top row.
    def clamped_scroll() -> int:
        info = header_window.render_info
        height = info.window_height if info is not None else 12
        return state.clamp_scroll(_columns(), height)

    header_window = Window(
        FormattedTextControl(
            lambda: state.header(_columns()),
            get_cursor_position=lambda: Point(0, clamped_scroll()),
        ),
        get_vertical_scroll=lambda _window: clamped_scroll(),
        dont_extend_height=True,
        height=Dimension(min=1, max=12),
    )

    def scroll_header(delta: int = 0, *, pages: int = 0) -> None:
        if info := header_window.render_info:
            height = info.window_height
            state.scroll_by(delta + pages * height, height, info.content_height)

    def footer() -> StyleAndTextTuples:
        # Drawn after the header, so render_info already describes this frame.
        info = header_window.render_info
        if info is None or info.content_height <= info.window_height:
            return state.footer()
        top = info.vertical_scroll
        shown = f"{top + 1}-{top + info.window_height}/{info.content_height}"
        hint = f"Lines {shown} · PgUp/PgDn scroll · "
        return [("class:filter", hint), *state.footer()]

    def label(text: str, width: int | None = None) -> Window:
        return Window(
            FormattedTextControl(lambda: [("class:header", text)]),
            width=Dimension.exact(width) if width else None,
            height=1,
            dont_extend_width=bool(width),
        )

    list_window = Window(
        FormattedTextControl(lambda: state.list_lines(_columns())),
        dont_extend_height=True,
    )
    filter_window = Window(BufferControl(buffer=filter_buffer), height=1)
    model_window = Window(BufferControl(buffer=model_buffer), height=1)

    def list_focus() -> Window:
        return filter_window if question.searchable else list_window

    def container(custom: bool) -> HSplit:
        rows: list[Any] = [header_window] if question.prompt else []
        if custom:
            prompt_text = (
                "Value: "
                if isinstance(question, PickerRequest)
                and question.custom_label != CUSTOM_LABEL
                else "Model ID: "
            )
            rows.append(VSplit([label(prompt_text, len(prompt_text)), model_window]))
        else:
            if question.searchable:
                rows.append(VSplit([label("Filter: ", 8), filter_window]))
            rows.append(list_window)
        return HSplit([*rows, Window(FormattedTextControl(footer), height=1)])

    @bindings.add("up")
    @bindings.add("c-p")
    def _up(event: Any) -> None:
        if not state.custom:
            state.move(-1)
            event.app.invalidate()

    @bindings.add("down")
    @bindings.add("c-n")
    def _down(event: Any) -> None:
        if not state.custom:
            state.move(1)
            event.app.invalidate()

    if state.slider:

        @bindings.add("left")
        def _left(event: Any) -> None:
            state.slide(-1)
            event.app.invalidate()

        @bindings.add("right")
        def _right(event: Any) -> None:
            state.slide(1)
            event.app.invalidate()

        @bindings.add("s")
        def _session_only(event: Any) -> None:
            if (choice := state.selected()) is not None:
                state.result = SESSION_ONLY + choice.value
                event.app.exit()

    @bindings.add("pageup")
    def _page_up(event: Any) -> None:
        scroll_header(pages=-1)

    @bindings.add("pagedown")
    def _page_down(event: Any) -> None:
        scroll_header(pages=1)

    @bindings.add("s-up")
    def _line_up(event: Any) -> None:
        scroll_header(-1)

    @bindings.add("s-down")
    def _line_down(event: Any) -> None:
        scroll_header(1)

    @bindings.add("enter")
    def _enter(event: Any) -> None:
        if state.custom:
            if text := model_buffer.text.strip():
                state.result = text
                event.app.exit()
            return
        choice = state.selected()
        if choice is state._custom_choice:
            state.custom = True
            model_buffer.reset()
            show(event.app, True)
        elif choice is not None:
            state.result = choice.value
            event.app.exit()

    @bindings.add("escape")
    def _escape(event: Any) -> None:
        if not state.custom:
            event.app.exit()
            return
        state.custom = False
        show(event.app, False)

    @bindings.add("c-c")
    def _cancel(event: Any) -> None:
        event.app.exit()

    return Application(
        layout=Layout(container(False), focused_element=list_focus()),
        key_bindings=bindings,
        style=STYLE,
        full_screen=False,
        erase_when_done=True,
        mouse_support=False,
        input=input,
        output=output if output is not None else create_inline_output(),
    )


async def inline_pick_async(
    question: InlinePickerInput, *, input: Any = None, output: Any = None
) -> str | None:
    """Pick one of ``question.options`` inline on the running event loop."""
    state = _Picker(question)
    await _build_app(state, input, output).run_async()
    return state.result


def inline_pick(
    question: InlinePickerInput, *, input: Any = None, output: Any = None
) -> str | None:
    """Pick one of ``question.options`` inline; ``None`` when cancelled."""
    state = _Picker(question)
    _build_app(state, input, output).run()
    return state.result


def deny_or_first(question: InlinePickerInput) -> str:
    """The ``deny`` choice when present, else the first option (``""`` if none)."""
    for option in question.options:
        if option.value == "deny":
            return option.value
    return question.options[0].value if question.options else ""


async def inline_ask_user_async(
    question: Question, *, input: Any = None, output: Any = None
) -> str:
    """Async ask-user wrapper: a cancelled pick answers deny/first."""
    chosen = await inline_pick_async(question, input=input, output=output)
    return chosen if chosen is not None else deny_or_first(question)


def inline_ask_user(
    question: Question, *, input: Any = None, output: Any = None
) -> str:
    """Ask-user wrapper: a cancelled pick answers deny/first instead of ``None``."""
    chosen = inline_pick(question, input=input, output=output)
    return chosen if chosen is not None else deny_or_first(question)


def pick_one(
    ask_fn: Callable[[Question], str | None], prompt: str, labels: list[str], **kw: Any
) -> str | None:
    if len(labels) < 2:
        return labels[0] if labels else None
    options = [Choice(label=label, value=label) for label in labels]
    return ask_fn(Question(prompt=prompt, options=options, **kw))


async def pick_one_async(
    ask_fn: Callable[[Question], Any], prompt: str, labels: list[str], **kw: Any
) -> str | None:
    if len(labels) < 2:
        return labels[0] if labels else None
    options = [Choice(label=label, value=label) for label in labels]
    return await maybe_await(ask_fn(Question(prompt=prompt, options=options, **kw)))


async def inline_login_wizard_async(
    *,
    ask_fn: Callable[[Question], Any],
    prompt_fn: Callable[[str], Any],
    secret_prompt_fn: Callable[[str], Any],
    print_fn: Callable[[str], None],
) -> dict[str, str] | None:
    """Walk the user through a provider login and persist the profile asynchronously."""
    provider = await pick_one_async(ask_fn, "Provider type", list(PROVIDER_TYPES))
    if provider is None:
        print_fn("Login cancelled.")
        return None
    name = (await maybe_await(prompt_fn(f"Profile name [{provider}]: "))) or provider
    base_url = await maybe_await(prompt_fn("Base URL (blank = provider default): "))
    api_key = await maybe_await(secret_prompt_fn("API key: "))
    if not api_key:
        print_fn("Login cancelled — an API key is required.")
        return None
    print_fn(f"Validating {name}…")
    try:
        models = await auth.login(
            name, provider, base_url=base_url or None, api_key=api_key
        )
    except LlmError as exc:
        print_fn(f"Login failed: {exc}. Check the API key, base URL, provider type.")
        return None
    model = await pick_one_async(
        ask_fn, f"Select a model for {name}", models, searchable=True, allow_custom=True
    ) or await maybe_await(prompt_fn("Model id: "))
    if not model:
        print_fn("Login cancelled — a model is required.")
        return None
    auth.select_model(name, model)
    print_fn(f"Saved {name}@{model}")
    return {"profile": name, "model": model}


def inline_login_wizard(
    *,
    ask_fn: Callable[[Question], str | None],
    prompt_fn: Callable[[str], str],
    secret_prompt_fn: Callable[[str], str],
    print_fn: Callable[[str], None],
) -> dict[str, str] | None:
    """Synchronous entry point for the guided provider login wizard."""
    return asyncio.run(
        inline_login_wizard_async(
            ask_fn=ask_fn,
            prompt_fn=prompt_fn,
            secret_prompt_fn=secret_prompt_fn,
            print_fn=print_fn,
        )
    )

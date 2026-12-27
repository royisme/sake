"""UI-free interaction contract — a structured question and its answer.

These are engine-layer concepts, not front-end ones: a run may need to ask its
caller a bounded question (pick a model, confirm a gate) without knowing or
caring whether a Textual dock picker, an ACP prompt, or ``auto_deny`` answers
it. So the *contract* lives here in ``agent/harness/`` where both the front-end
(``app/``) and the server (``server/``) import it from a layer below them; the
Textual *rendering* of it (the dock picker) stays in ``app/``.

Splitting these out is what severs the ``server → app`` reverse import: the
server reaches ``AskUser``/``auto_deny`` here, never through ``sake.app``. See
``docs/design/front-end-structure.md`` Change 3.
"""

from collections.abc import Awaitable, Callable

from pydantic import BaseModel, Field


class Choice(BaseModel):
    """One selectable answer."""

    label: str
    value: str


class Question(BaseModel):
    """A structured question with a small bounded choice set.

    ``allow_custom`` is a presentation hint for renderers that support free-text
    entry (e.g. DockPicker).  Non-interactive renderers (``auto_deny``) ignore
    it — they can only return a value already present in ``options``.

    ``searchable`` is a presentation hint for renderers that show a filter
    input over wide option sets (e.g. a long model list). Ignored by renderers
    that render a short fixed choice set or by ``auto_deny``.
    """

    prompt: str
    options: list[Choice] = Field(min_length=2)
    allow_custom: bool = False
    searchable: bool = False


# A caller-supplied resolver: given a Question, return the chosen ``value``.
AskUser = Callable[[Question], Awaitable[str]]


async def auto_deny(question: Question) -> str:
    """Return ``deny`` for headless permission prompts."""
    for option in question.options:
        if option.value == "deny":
            return option.value
    return question.options[0].value


auto_deny._is_auto_deny = True  # type: ignore[attr-defined]

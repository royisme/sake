"""Fixed model-role slots.

A *role slot* names a job (e.g. the ``fast`` quick-task model, the ``thinking``
reasoning model). The user assigns a model spec to a slot — a bare model id /
shortcut, or a cross-provider ``<profile>@<model>`` spec, so ``default`` can sit
on one provider while ``fast`` sits on another. An unassigned slot resolves to
``None``, which every consumer treats the same as ``inherit`` — i.e. fall back
to the session's DEFAULT model. So adding a slot reference is behaviour-neutral
until the user actually fills the slot.
"""

from __future__ import annotations

from collections.abc import Mapping

# ponytail: full 9-slot taxonomy per the reference app. Several slots have no
# consumer yet (vision/commit/designer/advisor) — they are assignable now and
# wired when their feature lands, rather than added piecemeal later.
ROLE_SLOTS: tuple[str, ...] = (
    "default",
    "fast",
    "thinking",
    "vision",
    "plan",
    "designer",
    "commit",
    "subtask",
    "advisor",
)

#: Reserved slot names. A subagent ``model:`` or any spec field matching one of
#: these resolves through the role table *before* the model-id alias table, so a
#: slot name always wins over a same-named model shortcut.
ROLE_SLOT_SET = frozenset(ROLE_SLOTS)


def resolve_role_model(slot: str, role_models: Mapping[str, str]) -> str | None:
    """Return the model spec assigned to ``slot``, or ``None`` to fall back.

    ``None`` means "unassigned" — the caller uses the session's DEFAULT model,
    exactly as it would for an ``inherit`` spec. An unknown ``slot`` also returns
    ``None`` (harmless fallback rather than an error). The returned spec is the
    raw assignment (e.g. ``"google@gemini-3-flash"`` or ``"sonnet"``); resolving
    it to a client is the consumer's job.
    """
    return role_models.get(slot) or None

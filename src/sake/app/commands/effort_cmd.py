"""``/effort``: how hard the model thinks, per model or for one session."""

from __future__ import annotations

from typing import TYPE_CHECKING

from sake import config
from sake.app.commands.picker import SESSION_ONLY, PickerOption, PickerRequest
from sake.app.commands.types import CommandResult
from sake.provider import model_registry
from sake.provider.types import ReasoningLevel

if TYPE_CHECKING:
    from sake.agent.harness import AgentSession
    from sake.app.commands.router import SlashCommandRouter

_HELP: dict[ReasoningLevel, str] = {
    ReasoningLevel.NONE: "No extended thinking",
    ReasoningLevel.LOW: "Quick questions and small edits",
    ReasoningLevel.MEDIUM: "Everyday work with a clear scope",
    ReasoningLevel.HIGH: "Bug fixes and work with edge cases",
    ReasoningLevel.XHIGH: "Deeper thinking that uses more tokens",
    ReasoningLevel.MAX: "The hardest problems. Slowest, and lasts this session only",
}


def _offered(runtime: AgentSession) -> tuple[ReasoningLevel, ...]:
    """Levels to choose from, always including the one in use."""
    levels = model_registry.effort_levels(runtime.model)
    current = runtime.effective_reasoning()
    if not levels or current in levels:
        return levels
    return tuple(lv for lv in ReasoningLevel if lv in levels or lv is current)


def _unsupported(runtime: AgentSession) -> str:
    return f"{runtime.model} has no effort levels."


def _save(model: str, level: ReasoningLevel | None) -> None:
    prefs = config.load_prefs()
    if level is None:
        prefs.model_effort.pop(model, None)
    else:
        prefs.model_effort[model] = level.value
    config.save_prefs(prefs)


def _status(runtime: AgentSession) -> str:
    level = runtime.effective_reasoning().value
    if runtime._reasoning_override is not None:
        source = "this session"
    elif runtime.model and runtime.model in config.load_prefs().model_effort:
        source = f"saved for {runtime.model}"
    else:
        source = "default"
    return f"Effort: {level} ({source})"


def _set(
    runtime: AgentSession, wanted: ReasoningLevel, *, session_only: bool
) -> CommandResult:
    model = runtime.model
    level = model_registry.fit_effort(model, wanted)
    note = "" if level is wanted else f"{model} has no {wanted.value} level. "
    if session_only or level is ReasoningLevel.MAX or not model:
        runtime.set_reasoning(level)
        scope = "for this session"
    else:
        _save(model, level)
        runtime.set_reasoning(None)
        scope = f"and saved for {model}"
    return CommandResult(
        f"{note}Effort set to {level.value} {scope}. Applies from your next message."
    )


async def _slide(router: SlashCommandRouter) -> CommandResult:
    assert router.picker is not None
    runtime = router.runtime
    chosen = await router.picker(
        PickerRequest(
            prompt=f"Effort for {runtime.model}" if runtime.model else "Effort",
            options=[
                PickerOption(level.value, level.value, _HELP[level])
                for level in _offered(runtime)
            ],
            slider=True,
            initial=runtime.effective_reasoning().value,
        )
    )
    if chosen is None:
        return CommandResult("")
    return _set(
        runtime,
        ReasoningLevel(chosen.removeprefix(SESSION_ONLY)),
        session_only=chosen.startswith(SESSION_ONLY),
    )


async def handle_effort(router: SlashCommandRouter, args: list[str]) -> CommandResult:
    """Open the slider, or set, reset or report the effort level."""
    runtime = router.runtime
    choice = args[0].lower() if args else ""
    if choice == "status" or (not args and router.picker is None):
        return CommandResult(_status(runtime))
    if choice == "auto":
        if runtime.model:
            _save(runtime.model, None)
        runtime.set_reasoning(None)
        level = runtime.effective_reasoning().value
        return CommandResult(f"Effort reset to the default, {level}.")
    if choice and choice not in set(ReasoningLevel):
        valid = ", ".join([*ReasoningLevel, "auto", "status"])
        return CommandResult(f"Unknown effort level '{choice}'. Use: {valid}.")
    if not _offered(runtime):
        return CommandResult(_unsupported(runtime))
    if not choice:
        return await _slide(router)
    return _set(runtime, ReasoningLevel(choice), session_only=False)


def step_effort(runtime: AgentSession, delta: int) -> str:
    """Move one level up or down for this session; return what to tell the user."""
    levels = _offered(runtime)
    if not levels:
        return _unsupported(runtime)
    index = levels.index(runtime.effective_reasoning()) + delta
    if not 0 <= index < len(levels):
        edge = "highest" if delta > 0 else "lowest"
        return f"Effort: {levels[-1 if delta > 0 else 0]} ({edge})"
    runtime.set_reasoning(levels[index])
    return f"Effort: {levels[index]} (this session)"


__all__ = ["handle_effort", "step_effort"]

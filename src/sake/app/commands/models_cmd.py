"""Handlers for ``/model``, ``/models``, ``/provider``, ``/switch``, and ``/login``."""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING

from sake import auth, config
from sake.agent.harness import Choice, Question
from sake.app.commands.provider_cmd import handle_provider, handle_switch
from sake.app.commands.roles_cmd import pick_model_action
from sake.app.commands.types import CommandResult

__all__ = [
    "CANCEL_CHOICE",
    "REFRESH_CHOICE",
    "available_models",
    "cycle_next_model",
    "format_model_choice",
    "handle_model",
    "handle_models",
    "handle_provider",
    "handle_switch",
    "pick_model_for_profile",
]
from sake.provider.exceptions import LlmError

if TYPE_CHECKING:
    from sake.agent.harness import AgentSession
    from sake.app.commands.router import SlashCommandRouter

_log = logging.getLogger(__name__)

REFRESH_CHOICE = "__refresh__"
CANCEL_CHOICE = "__cancel__"

_PROVIDER_ADD_USAGE = (
    "Usage: /provider add <name> <provider> <api-key> <model> [base-url]"
)
_PROVIDER_USAGE = (
    "Usage: /provider [list | add <name> <provider> <api-key> <model> [base-url] "
    "| models <profile> <m1,m2,...|clear> | window <profile> <tokens|clear> [model] "
    "| refresh [profile] | remove <profile>]"
)
_MODEL_USAGE = "Usage: /model [<profile>@<model> | <model> | refresh [profile]]"
_NO_PROVIDER_MSG = (
    "No provider configured. Run /login or "
    "/provider add <name> <provider> <api-key> <model> [base-url]."
)


def _unknown_profile(name: str) -> CommandResult:
    return CommandResult(f"Unknown profile: {name!r}. Run /provider list or /login.")


def _empty_models_msg(profile: str) -> str:
    return (
        f"No models configured for '{profile}'. "
        f"Run /model refresh {profile} or /provider models {profile} <m1,m2>."
    )


def format_model_choice(profile: str, model: str, *, is_active: bool) -> str:
    """Render one picker row with active marker and resolved context window."""
    marker = "●" if is_active else " "
    window = auth.effective_context_window(profile, model)
    ctx = f"ctx {config.format_token_count(window)}" if window is not None else "ctx ?"
    return f"{marker} {profile}@{model}  ({ctx})"


def _profile_choices(
    profile: str, models: list[str], active: str | None = None
) -> list[Choice]:
    ordered = (
        [active, *(m for m in models if m != active)]
        if active and active in models
        else models
    )
    return [
        Choice(label=format_model_choice(profile, m, is_active=(m == active)), value=m)
        for m in ordered
    ]


async def available_models(router: SlashCommandRouter, profile: str) -> list[str]:
    """Return locally known models for ``profile`` without network I/O."""
    active = router.runtime.model if router.runtime.profile == profile else None
    return auth.resolve_profile_models_fast(profile, active_model=active).models


async def pick_model_for_profile(router: SlashCommandRouter, profile: str) -> str:
    """Prompt the user to pick (or type) a model for ``profile``."""
    models = await router._available_models(profile)
    if not models:
        return "default"
    if len(models) == 1:
        return models[0]
    active = router.runtime.model if router.runtime.profile == profile else None
    return await router.ask_user(
        Question(
            prompt=f"Choose model for {profile}",
            options=_profile_choices(profile, models, active),
            allow_custom=True,
            searchable=True,
        )
    )


def _switch_to_model(
    router: SlashCommandRouter, profile: str, model: str
) -> CommandResult:
    try:
        auth.client_for_profile(profile, model)
        auth.select_model(profile, model)
        router.runtime.switch_provider(
            auth.current_client(), profile=profile, model=model
        )
    except KeyError:
        return _unknown_profile(profile)
    except LlmError as exc:
        _log.exception("Switch failed for profile=%s", profile)
        return CommandResult(
            f"Switch failed: {exc}. Check the profile's api-key and base-url."
        )
    return CommandResult(f"Switched to {profile}@{model}")


async def _refresh_profile(profile: str) -> tuple[list[str], CommandResult | None]:
    try:
        return await auth.refresh_models(profile), None
    except KeyError:
        return [], _unknown_profile(profile)
    except Exception as exc:
        _log.exception("Model refresh failed for profile=%s", profile)
        return [], CommandResult(
            f"Refresh failed for {profile}: {exc}. "
            f"Configure models manually with /provider models {profile} <m1,m2>."
        )


def _refresh_summary(profile: str, models: list[str]) -> CommandResult:
    if not models:
        return CommandResult(
            f"Refreshed {profile}: 0 models. "
            f"Set an allowlist with /provider models {profile} <m1,m2>."
        )
    return CommandResult(f"Refreshed {profile}: {len(models)} models")


async def _prompt_with_refresh(
    router: SlashCommandRouter,
    *,
    refresh_profile: str,
    prompt: str,
    build_options: Callable[[], Awaitable[list[Choice]]],
) -> tuple[str | None, CommandResult | None]:
    refreshed: list[str] | None = None
    while True:
        options = await build_options()
        if not options:
            options = [Choice(label="(cancel)", value=CANCEL_CHOICE)]
        options.append(
            Choice(
                label=f"↻ Refresh models from provider ({refresh_profile})",
                value=REFRESH_CHOICE,
            )
        )
        chosen = await router.ask_user(
            Question(prompt=prompt, options=options, allow_custom=True, searchable=True)
        )
        if chosen == CANCEL_CHOICE:
            return None, CommandResult(_empty_models_msg(refresh_profile))
        if chosen != REFRESH_CHOICE:
            return chosen, None
        if refreshed is not None:
            return None, _refresh_summary(refresh_profile, refreshed)
        models, err = await _refresh_profile(refresh_profile)
        if err is not None or not models:
            return None, err or _refresh_summary(refresh_profile, models)
        refreshed = models


def _parse_model_spec(spec: str, default_profile: str | None) -> tuple[str, str] | None:
    if "@" in spec:
        head, tail = (part.strip() for part in spec.split("@", 1))
        return (head, tail) if head and tail else None
    model_id = spec.strip()
    return (default_profile, model_id) if model_id and default_profile else None


async def handle_model(router: SlashCommandRouter, args: list[str]) -> CommandResult:
    """Fast local model switcher, direct spec switch, or explicit catalog refresh."""
    if args:
        if args[0] == "refresh":
            return await _refresh_command(router, args[1:])
        if len(args) > 1:
            return CommandResult(_MODEL_USAGE)
        parsed = _parse_model_spec(args[0], router.runtime.profile)
        if parsed is None:
            if "@" not in args[0] and not router.runtime.profile:
                return CommandResult(
                    "No active profile. Use /model <profile>@<model> or run /login."
                )
            return CommandResult(_MODEL_USAGE)
        return _switch_to_model(router, *parsed)

    profiles = config.load_auth().profiles
    active_profile, active_model = router.runtime.profile, router.runtime.model
    if not profiles and not active_profile:
        return CommandResult(_NO_PROVIDER_MSG)
    refresh_profile = active_profile or next(iter(profiles))

    async def _build_options() -> list[Choice]:
        entries = auth.list_all_configured_models(
            active_profile=active_profile, active_model=active_model
        )
        if active_profile and active_model:
            pair = (active_profile, active_model)
            head = [e for e in entries if (e[0], e[1]) == pair] or [
                (active_profile, active_model, "active_only")
            ]
            entries = head + [e for e in entries if (e[0], e[1]) != pair]
        return [
            Choice(
                label=format_model_choice(
                    p, m, is_active=(p == active_profile and m == active_model)
                ),
                value=f"{p}@{m}",
            )
            for p, m, _ in entries
        ]

    prompt = (
        f"Choose model (current: {active_profile}@{active_model})"
        if active_profile and active_model
        else "Choose model"
    )
    chosen, early = await _prompt_with_refresh(
        router,
        refresh_profile=refresh_profile,
        prompt=prompt,
        build_options=_build_options,
    )
    if early is not None:
        return early
    assert chosen is not None
    parsed = _parse_model_spec(chosen, refresh_profile)
    if parsed is None:
        return CommandResult("Invalid model spec. Use <profile>@<model> or <model>.")
    if parsed == (active_profile, active_model):
        return CommandResult(f"{parsed[0]}@{parsed[1]}")
    return _switch_to_model(router, *parsed)


async def _refresh_command(
    router: SlashCommandRouter, rest: list[str]
) -> CommandResult:
    if len(rest) > 1:
        return CommandResult("Usage: /model refresh [profile]")
    target = rest[0] if rest else router.runtime.profile
    if not target:
        return CommandResult(
            _NO_PROVIDER_MSG
            if not config.load_auth().profiles
            else "No active profile. Run /model refresh <profile>."
        )
    models, err = await _refresh_profile(target)
    return err if err is not None else _refresh_summary(target, models)


async def handle_models(router: SlashCommandRouter, args: list[str]) -> CommandResult:
    """List current profile's local models and offer switch or role assignment."""
    if args:
        return await handle_model(router, args)
    profile = router.runtime.profile
    if not profile:
        return CommandResult(
            "No profile selected. Run /login or "
            "/provider add <name> <provider> <api-key> <model> [base-url]."
        )

    async def _build_options() -> list[Choice]:
        return _profile_choices(
            profile, await router._available_models(profile), router.runtime.model
        )

    chosen, early = await _prompt_with_refresh(
        router,
        refresh_profile=profile,
        prompt=f"Choose model for {profile}",
        build_options=_build_options,
    )
    if early is not None:
        return early
    assert chosen is not None
    parsed = _parse_model_spec(chosen, profile)
    if parsed is None:
        return CommandResult("Invalid model spec. Use <profile>@<model> or <model>.")
    target_profile, target_model = parsed
    if target_profile != profile:
        try:
            auth.client_for_profile(target_profile)
        except KeyError:
            return _unknown_profile(target_profile)
    return await pick_model_action(router, target_profile, target_model)


def cycle_next_model(runtime: AgentSession) -> str | None:
    """Cycle to the next configured ``(profile, model)`` pair and switch to it."""
    entries = auth.list_all_configured_models(
        active_profile=runtime.profile, active_model=runtime.model
    )
    if len(entries) < 2:
        return None
    # Keep profile ordering stable across switches so 3+ profiles do not oscillate.
    order = {name: i for i, name in enumerate(config.load_auth().profiles)}
    pairs = [
        (p, m) for p, m, _ in sorted(entries, key=lambda x: order.get(x[0], len(order)))
    ]
    if (
        runtime.profile is not None
        and runtime.model is not None
        and (current := (runtime.profile, runtime.model)) in pairs
    ):
        next_p, next_m = pairs[(pairs.index(current) + 1) % len(pairs)]
    else:
        next_p, next_m = pairs[0]
    client = auth.client_for_profile(next_p, next_m)
    auth.select_model(next_p, next_m)
    runtime.switch_provider(client, profile=next_p, model=next_m)
    return f"Switched to {next_p}@{next_m}"

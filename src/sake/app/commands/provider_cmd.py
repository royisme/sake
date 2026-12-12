"""Handlers for ``/provider`` and ``/switch`` (split out of ``models_cmd``)."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING

from sake import auth, config
from sake.agent.harness import Choice
from sake.app.commands.effects import OpenLoginWizardEffect
from sake.app.commands.picker import PickerOption, PickerRequest
from sake.app.commands.types import CommandResult

if TYPE_CHECKING:
    from sake.app.commands.router import SlashCommandRouter

_PROVIDER_ADD_USAGE = (
    "Usage: /provider add <name> <provider> <api-key> <model> [base-url]"
)
_PROVIDER_USAGE = (
    "Usage: /provider [list | add <name> <provider> <api-key> <model> [base-url] "
    "| models <provider> <m1,m2,...|clear> | window <provider> <tokens|clear> [model] "
    "| refresh [provider] | remove [provider]]"
)
_NO_PROVIDER_MSG = (
    "No provider configured. Run /login or "
    "/provider add <name> <provider> <api-key> <model> [base-url]."
)


async def handle_switch(router: SlashCommandRouter, args: list[str]) -> CommandResult:
    """Switch active provider (and optionally pick or specify a model)."""
    from sake.app.commands.models_cmd import (
        _profile_choices,
        _prompt_with_refresh,
        _switch_to_model,
        _unknown_profile,
    )

    if not args:
        return await _interactive_switch(router)

    profile = args[0]
    try:
        auth.client_for_profile(profile)
    except KeyError:
        return _unknown_profile(profile)
    if len(args) > 1:
        return _switch_to_model(router, profile, args[1])
    return await _switch_profile_pick_model(
        router,
        profile,
        _profile_choices=_profile_choices,
        _prompt_with_refresh=_prompt_with_refresh,
        _switch_to_model=_switch_to_model,
    )


async def _interactive_switch(router: SlashCommandRouter) -> CommandResult:
    from sake.app.commands.models_cmd import (
        _profile_choices,
        _prompt_with_refresh,
        _switch_to_model,
    )

    profiles = config.load_auth().profiles
    if not profiles:
        if router.frontend in ("tui", "inline"):
            return CommandResult("", effect=OpenLoginWizardEffect())
        return CommandResult(_NO_PROVIDER_MSG)

    if router.picker is None:
        names = ", ".join(profiles)
        return CommandResult(
            f"Usage: /switch <provider> [model]\nConfigured providers: {names}"
        )

    if len(profiles) == 1:
        only = next(iter(profiles))
        return await _switch_profile_pick_model(
            router,
            only,
            _profile_choices=_profile_choices,
            _prompt_with_refresh=_prompt_with_refresh,
            _switch_to_model=_switch_to_model,
        )

    options: list[PickerOption] = []
    for name, prof in profiles.items():
        marker = "●" if name == router.runtime.profile else " "
        cached, _ = auth.peek_cached_models(name)
        count = len(set(prof.models) | set(cached))
        detail = f"{prof.provider} · {count} model(s)"
        options.append(
            PickerOption(
                label=f"{marker} {name}  ({detail})",
                value=name,
            )
        )

    chosen = await router.picker(
        PickerRequest(
            prompt="Select a provider",
            options=options,
            searchable=True,
        )
    )
    if chosen is None:
        return CommandResult("")
    return await _switch_profile_pick_model(
        router,
        chosen,
        _profile_choices=_profile_choices,
        _prompt_with_refresh=_prompt_with_refresh,
        _switch_to_model=_switch_to_model,
    )


async def _switch_profile_pick_model(
    router: SlashCommandRouter,
    profile: str,
    *,
    _profile_choices: Callable[..., list[Choice]],
    _prompt_with_refresh: Callable[
        ..., Awaitable[tuple[str | None, CommandResult | None]]
    ],
    _switch_to_model: Callable[[SlashCommandRouter, str, str], CommandResult],
) -> CommandResult:
    models = await router._available_models(profile)
    if len(models) == 1:
        return _switch_to_model(router, profile, models[0])
    if len(models) > 1:
        if router.picker is not None:
            from sake.app.commands.models_cmd import format_model_choice

            opts = [
                PickerOption(
                    label=format_model_choice(
                        profile,
                        m,
                        is_active=(
                            profile == router.runtime.profile
                            and m == router.runtime.model
                        ),
                    ),
                    value=m,
                )
                for m in models
            ]
            picked = await router.picker(
                PickerRequest(
                    prompt=f"Choose model for {profile}",
                    options=opts,
                    searchable=True,
                    allow_custom=True,
                    custom_label="+ Custom model…",
                    custom_placeholder="Type model id and press Enter",
                )
            )
            if picked is None:
                return CommandResult("")
            return _switch_to_model(router, profile, picked)
        return _switch_to_model(router, profile, await router._pick_model(profile))

    async def _build_options() -> list[Choice]:
        return _profile_choices(profile, await router._available_models(profile))

    picked, early = await _prompt_with_refresh(
        router,
        refresh_profile=profile,
        prompt=f"Choose model for {profile}",
        build_options=_build_options,
    )
    return (
        early if early is not None else _switch_to_model(router, profile, picked or "")
    )


async def handle_provider(router: SlashCommandRouter, args: list[str]) -> CommandResult:
    """Manage providers, model allowlists, context windows, and catalog refresh."""
    sub = args[0].lower() if args else "list"
    rest = args[1:] if args else []
    if sub == "add":
        if not rest and router.frontend in ("tui", "inline"):
            return CommandResult("", effect=OpenLoginWizardEffect())
        if len(rest) < 4:
            return CommandResult(_PROVIDER_ADD_USAGE)
        return await router._cmd_login(rest)
    if sub == "refresh":
        return await _provider_refresh(rest)
    if sub == "remove":
        return await _provider_remove(router, rest)
    handlers: dict[str, Callable[[], CommandResult]] = {
        "list": lambda: _provider_list(router),
        "models": lambda: _provider_models(rest),
        "window": lambda: _provider_window(rest),
    }
    handler = handlers.get(sub)
    return handler() if handler is not None else CommandResult(_PROVIDER_USAGE)


def _provider_list(router: SlashCommandRouter) -> CommandResult:
    profiles = config.load_auth().profiles
    if not profiles:
        return CommandResult(_NO_PROVIDER_MSG)
    lines: list[str] = []
    for name, prof in profiles.items():
        key_status = "configured" if (prof.api_key or "").strip() else "unset"
        cfg_n = sum(1 for m in prof.models if m.strip())
        cached, fresh = auth.peek_cached_models(name)
        counts = ([f"{cfg_n} configured"] if cfg_n else []) + (
            [f"{len(cached)} cached{'' if fresh else ' (stale)'}"] if cached else []
        )
        parts = [
            f"{'*' if name == router.runtime.profile else ' '} {name}",
            prof.provider,
            prof.base_url or "default",
            f"key:{key_status}",
            f"models:{', '.join(counts) or '0 models'}",
        ]
        ctx = (
            [config.format_token_count(prof.context_window)]
            if prof.context_window is not None
            else []
        )
        if prof.model_windows:
            ov = ", ".join(
                f"{m}={config.format_token_count(w)}"
                for m, w in prof.model_windows.items()
            )
            ctx.append(f"({ov})")
        if ctx:
            parts.append("ctx:" + " ".join(ctx))
        lines.append("  ".join(parts))
    return CommandResult("\n".join(lines))


def _provider_models(rest: list[str]) -> CommandResult:
    from sake.app.commands.models_cmd import _unknown_profile

    usage = "Usage: /provider models <provider> <m1,m2,... | clear>"
    if len(rest) < 2:
        return CommandResult(usage)
    profile_name, raw_tokens = rest[0], rest[1:]
    clearing = len(raw_tokens) == 1 and raw_tokens[0].lower() == "clear"
    parsed = (
        []
        if clearing
        else [p.strip() for tok in raw_tokens for p in tok.split(",") if p.strip()]
    )
    if not clearing and not parsed:
        return CommandResult(usage)
    try:
        saved = auth.set_profile_models(profile_name, parsed)
    except KeyError:
        return _unknown_profile(profile_name)
    if clearing:
        return CommandResult(f"Cleared configured models for {profile_name}.")
    return CommandResult(
        f"Configured {len(saved)} model(s) for {profile_name}: {', '.join(saved)}"
    )


def _provider_window(rest: list[str]) -> CommandResult:
    from sake.app.commands.models_cmd import _unknown_profile

    if len(rest) < 2 or len(rest) > 3:
        return CommandResult(
            "Usage: /provider window <provider> <tokens|clear> [model]"
        )
    profile_name, raw_window = rest[0], rest[1]
    model_name = rest[2] if len(rest) == 3 else None
    window: int | None = None
    if raw_window.lower() != "clear":
        try:
            window = config.parse_token_count(raw_window)
        except ValueError:
            return CommandResult(
                f"Invalid token count: {raw_window!r}. "
                "Use e.g. 128k, 300k, 1m, 200000, or clear."
            )
    try:
        auth.set_profile_context_window(profile_name, window, model=model_name)
    except KeyError:
        return _unknown_profile(profile_name)
    target = f"{profile_name}@{model_name}" if model_name else profile_name
    if window is None:
        kind = "context window override" if model_name else "default context window"
        return CommandResult(f"Cleared {kind} for {target}.")
    kind = "context window" if model_name else "default context window"
    return CommandResult(
        f"Set {kind} for {target} to {config.format_token_count(window)} "
        f"({window:,} tokens)."
    )


async def _provider_refresh(rest: list[str]) -> CommandResult:
    from sake.app.commands.models_cmd import _refresh_profile, _refresh_summary

    if len(rest) > 1:
        return CommandResult("Usage: /provider refresh [provider]")
    if len(rest) == 1:
        models, err = await _refresh_profile(rest[0])
        return err if err is not None else _refresh_summary(rest[0], models)
    targets = list(config.load_auth().profiles)
    if not targets:
        return CommandResult(_NO_PROVIDER_MSG)
    lines: list[str] = []
    for target in targets:
        models, err = await _refresh_profile(target)
        lines.append(
            err.message if err is not None else f"{target}: {len(models)} models"
        )
    return CommandResult("\n".join(lines))


async def _provider_remove(
    router: SlashCommandRouter,
    rest: list[str],
) -> CommandResult:
    from sake.app.commands.models_cmd import _unknown_profile

    if not rest:
        if router.picker is None:
            return CommandResult("Usage: /provider remove <provider>")
        profiles = config.load_auth().profiles
        removable = [
            (name, prof)
            for name, prof in profiles.items()
            if name != router.runtime.profile
        ]
        if not removable:
            return CommandResult(
                "No inactive providers to remove (active provider cannot be removed)."
            )
        chosen = await router.picker(
            PickerRequest(
                prompt="Remove which provider?",
                options=[
                    PickerOption(
                        label=f"{name}  ({prof.provider})",
                        value=name,
                    )
                    for name, prof in removable
                ],
                searchable=len(removable) > 4,
            )
        )
        if chosen is None:
            return CommandResult("")
        confirm = await router.picker(
            PickerRequest(
                prompt=f"Confirm removing provider '{chosen}'?",
                options=[
                    PickerOption(label="Cancel", value="cancel"),
                    PickerOption(label=f"Remove {chosen}", value="confirm"),
                ],
            )
        )
        if confirm != "confirm":
            return CommandResult("Cancelled.")
        target = chosen
    elif len(rest) == 1:
        target = rest[0]
    else:
        return CommandResult("Usage: /provider remove <provider>")

    if target == router.runtime.profile:
        return CommandResult(
            f"Cannot remove active profile '{target}'. "
            "Switch first with /model <provider>@<model> or /switch <provider>."
        )
    if not auth.remove_profile(target):
        return _unknown_profile(target)
    return CommandResult(f"Removed profile '{target}'.")

"""Provider/model switch helpers for ``AgentSession``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, cast

from sake.agent.harness.run_state import RunState
from sake.agent.loop import TurnSnapshot
from sake.provider.client import ProviderClient
from sake.session import SessionRecord


@dataclass(frozen=True)
class PendingProviderSwitch:
    """Provider/profile/model change waiting for the next turn boundary."""

    provider: ProviderClient
    profile: str
    model: str


class ProviderSwitchHost(Protocol):
    """Session slice for applying a provider/model switch.

    ``run_state.run_active`` gates immediate-apply vs pending. Structural.
    """

    provider: ProviderClient | None
    profile: str | None
    model: str | None
    record: SessionRecord
    run_state: RunState
    _pending_provider_switch: PendingProviderSwitch | None

    @property
    def session(self) -> Any: ...

    def _provider_request_kwargs(self) -> dict[str, Any]: ...


def switch_provider(
    owner: ProviderSwitchHost,
    provider: ProviderClient,
    *,
    profile: str,
    model: str,
) -> None:
    """Switch the provider/model used by the next loop run."""
    if owner.run_state.run_active:
        owner._pending_provider_switch = PendingProviderSwitch(
            provider=provider,
            profile=profile,
            model=model,
        )
        owner.session.tape.append_model_change(
            profile=profile,
            model=model,
            status="pending",
        )
        return
    apply_provider_switch(owner, provider, profile=profile, model=model)
    owner.session.tape.append_model_change(
        profile=profile,
        model=model,
        status="applied",
    )


def apply_provider_switch(
    owner: ProviderSwitchHost,
    provider: ProviderClient,
    *,
    profile: str,
    model: str,
) -> None:
    """Apply a provider/model switch immediately."""
    owner.provider = provider
    owner.profile = profile
    owner.model = model
    owner.record.tape.update_meta(profile=profile, model=model)


async def prepare_next_turn(
    owner: ProviderSwitchHost,
    turn: int,
    snapshot: TurnSnapshot,
) -> TurnSnapshot | None:
    """Apply pending provider/model changes at a turn boundary."""
    pending = owner._pending_provider_switch
    if pending is None:
        return None
    owner._pending_provider_switch = None
    apply_provider_switch(
        owner,
        pending.provider,
        profile=pending.profile,
        model=pending.model,
    )
    owner.session.tape.append_model_change(
        profile=pending.profile,
        model=pending.model,
        status="applied",
        turn=turn,
    )
    managed: ProviderClient = pending.provider
    with_no_sdk_retries = getattr(managed, "with_no_sdk_retries", None)
    if callable(with_no_sdk_retries):
        managed = cast(ProviderClient, with_no_sdk_retries())
    return TurnSnapshot(
        model=owner.model,
        stream=snapshot.stream,
        create_completion=managed.create_chat_completion,
        stream_completion=managed.stream_chat_completion,
        request_kwargs=owner._provider_request_kwargs(),
    )

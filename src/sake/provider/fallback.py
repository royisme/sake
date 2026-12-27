"""Cross-model cascade on transient failures, guarded by per-target breakers."""

from __future__ import annotations

import copy
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from typing import Any

from pydantic import BaseModel

from sake.provider.client import ProviderClient
from sake.provider.exceptions import (
    APIConnectionError,
    AuthError,
    ErrorClass,
    LlmError,
    is_retryable_error,
)
from sake.provider.streaming import COMMITTED_STREAM_EVENTS, closing_stream
from sake.provider.types.completion_response import CompletionResponse
from sake.provider.types.enums import ReasoningLevel
from sake.provider.types.message import MessageInput
from sake.provider.types.provider_config import ProviderConfig
from sake.provider.types.stream import StreamError, StreamEvent

FallbackCallback = Callable[["FallbackEvent"], Awaitable[None]]


class FallbackTarget(BaseModel):
    """One cascade candidate: a display name plus optional model override."""

    name: str
    model: str | None = None
    provider_name: str | None = None


class FallbackEvent(BaseModel):
    """Emitted to ``on_fallback`` right before the cascade moves to a target."""

    from_target: str
    to_target: str
    reason: str
    error_type: str
    status_code: int | None = None
    attempt: int


class CircuitBreakerConfig(BaseModel):
    """Consecutive failures that open a breaker and how long it stays open."""

    failure_threshold: int = 3
    cooldown_seconds: float = 60.0


_UNNAMED_STREAM_ERROR = StreamError(error_type="APIStatusError", message="stream error")


class _Circuit:
    failures: int = 0
    opened_at: float | None = None

    def cooldown_remaining(self, now: float, cooldown: float) -> float:
        if self.opened_at is None:
            return 0.0
        return max(0.0, cooldown - (now - self.opened_at))

    def record_failure(self, now: float, threshold: int, cooldown: float) -> None:
        if self.opened_at is not None and self.cooldown_remaining(now, cooldown) > 0:
            return
        self.failures += 1
        if cooldown > 0 and self.failures >= threshold:
            self.opened_at = now

    def record_success(self) -> None:
        self.failures = 0
        self.opened_at = None


class FallbackProviderClient(ProviderClient):
    """Cascade across ordered targets only on transient errors.

    Non-transient failures raise immediately; the caller's ``model`` argument
    is ignored in favour of each target's ``model`` override. ``targets[0]``
    supplies ``request_options`` and ``list_models``.
    """

    def __init__(
        self,
        targets: Sequence[tuple[FallbackTarget, ProviderClient]],
        *,
        circuit_config: CircuitBreakerConfig | None = None,
        on_fallback: FallbackCallback | None = None,
        allow_auth_fallback: bool = False,
        config: ProviderConfig | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.targets = tuple(targets)
        if not self.targets:
            raise ValueError("FallbackProviderClient needs at least one target")
        self.circuit_config = circuit_config or CircuitBreakerConfig()
        self._on_fallback = on_fallback
        self._allow_auth_fallback = allow_auth_fallback
        self._clock = clock
        self._circuits = [_Circuit() for _ in self.targets]
        super().__init__(config or ProviderConfig(model=self.targets[0][0].model))

    def with_no_sdk_retries(self) -> FallbackProviderClient:
        view = copy.copy(self)
        view.targets = tuple(
            (target, client.with_no_sdk_retries()) for target, client in self.targets
        )
        return view

    def request_options(
        self,
        *,
        reasoning: ReasoningLevel = ReasoningLevel.NONE,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        return self.targets[0][1].request_options(
            reasoning=reasoning, max_tokens=max_tokens
        )

    async def list_models(self) -> list[str]:
        return await self.targets[0][1].list_models()

    def _should_fallback(self, error: LlmError) -> bool:
        if is_retryable_error(error):
            return True
        return self._allow_auth_fallback and isinstance(error, AuthError)

    def _select(self, skipped: set[int]) -> int | None:
        remaining = [i for i in range(len(self.targets)) if i not in skipped]
        cooldown = self.circuit_config.cooldown_seconds
        healthy = [
            i
            for i in remaining
            if self._circuits[i].cooldown_remaining(self._clock(), cooldown) <= 0
        ]
        if healthy:
            return healthy[0]
        if not remaining:
            return None
        return min(remaining, key=self._recovery_key)

    def _recovery_key(self, index: int) -> float:
        opened_at = self._circuits[index].opened_at
        return opened_at if opened_at is not None else float("-inf")

    def _record_failure(self, index: int) -> None:
        self._circuits[index].record_failure(
            self._clock(),
            self.circuit_config.failure_threshold,
            self.circuit_config.cooldown_seconds,
        )

    async def _emit(
        self,
        source: FallbackTarget,
        destination: FallbackTarget,
        error: LlmError,
        attempt: int,
    ) -> None:
        if self._on_fallback is None:
            return
        await self._on_fallback(
            FallbackEvent(
                from_target=source.name,
                to_target=destination.name,
                reason=str(error),
                error_type=type(error).__name__,
                status_code=error.status_code,
                attempt=attempt,
            )
        )

    async def create_chat_completion(
        self,
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> CompletionResponse:
        skipped: set[int] = set()
        source: FallbackTarget | None = None
        last_error: LlmError | None = None
        while (index := self._select(skipped)) is not None:
            target, client = self.targets[index]
            skipped.add(index)
            if source is not None and last_error is not None:
                await self._emit(source, target, last_error, len(skipped))
            try:
                response = await client.create_chat_completion(
                    messages, model=target.model, **kwargs
                )
            except LlmError as exc:
                self._record_failure(index)
                if not self._should_fallback(exc):
                    raise
                source, last_error = target, exc
                continue
            except Exception:
                self._record_failure(index)
                raise
            self._circuits[index].record_success()
            return response
        assert last_error is not None, "unreachable: targets is never empty"
        raise last_error

    async def stream_chat_completion(
        self,
        messages: list[MessageInput],
        model: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamEvent]:
        skipped: set[int] = set()
        source: FallbackTarget | None = None
        last_error: LlmError | None = None
        while (index := self._select(skipped)) is not None:
            target, client = self.targets[index]
            skipped.add(index)
            if source is not None and last_error is not None:
                await self._emit(source, target, last_error, len(skipped))
            committed = False
            finished = False
            pending_start: StreamEvent | None = None
            failure: LlmError | None = None
            failure_event: StreamEvent | None = None
            try:
                async with closing_stream(
                    client.stream_chat_completion(
                        messages, model=target.model, **kwargs
                    )
                ) as events:
                    async for event in events:
                        if event.type == "error":
                            failure_event = event
                            failure = (
                                event.error or _UNNAMED_STREAM_ERROR
                            ).to_exception()
                            break
                        if event.type == "stream_start":
                            pending_start = event
                            continue
                        if pending_start is not None:
                            yield pending_start
                            pending_start = None
                        committed = committed or event.type in COMMITTED_STREAM_EVENTS
                        finished = finished or event.type == "done"
                        yield event
            except LlmError as exc:
                failure = exc
            if failure is None and not finished:
                failure = APIConnectionError(
                    "stream ended without a done event",
                    error_class=ErrorClass.TRANSIENT,
                )
            if failure is None:
                self._circuits[index].record_success()
                return
            self._record_failure(index)
            if not committed and self._should_fallback(failure):
                source, last_error = target, failure
                continue
            if failure_event is not None:
                yield failure_event
                return
            raise failure
        assert last_error is not None, "unreachable: targets is never empty"
        raise last_error

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import pytest

from sake.provider.client import ProviderClient
from sake.provider.exceptions import (
    APIConnectionError,
    AuthError,
    BadRequestError,
    ContextLengthError,
    RateLimitError,
    TimeoutError,
)
from sake.provider.fallback import (
    CircuitBreakerConfig,
    FallbackEvent,
    FallbackProviderClient,
    FallbackTarget,
)
from sake.provider.model_registry import ModelInfo, lookup
from sake.provider.pricing import (
    MeterSummary,
    SessionTokenMeter,
    compute_usage_cost,
)
from sake.provider.types.completion_response import CompletionResponse
from sake.provider.types.message import CompletionUsage
from sake.provider.types.stream import StreamError, StreamEvent


class _Registry:
    def __init__(self, **prices: float | None) -> None:
        self.info = ModelInfo(**prices)

    def lookup(self, model: str | None) -> ModelInfo:
        return self.info


_REGISTRY = _Registry(
    input_cost_per_token=1e-5,
    output_cost_per_token=2e-5,
    cache_read_input_token_cost=1e-6,
)

_FULL_USAGE = {
    "prompt_tokens": 1000,
    "completion_tokens": 200,
    "cached_tokens": 400,
    "cache_write_tokens": 100,
}


def test_compute_usage_cost_splits_each_token_class_at_its_own_rate() -> None:
    cost = compute_usage_cost("m", _FULL_USAGE, registry=_REGISTRY)

    assert cost.model == "m"
    assert cost.prompt_tokens == 1000
    assert cost.cached_tokens == 400
    assert cost.cache_write_tokens == 100
    assert cost.uncached_prompt_tokens == 500
    assert cost.completion_tokens == 200
    assert cost.input_cost_usd == pytest.approx(500 * 1e-5)
    assert cost.cached_cost_usd == pytest.approx(400 * 1e-6)
    assert cost.cache_write_cost_usd == pytest.approx(100 * 1e-5)
    assert cost.output_cost_usd == pytest.approx(200 * 2e-5)
    assert cost.total_cost_usd == pytest.approx(
        500 * 1e-5 + 400 * 1e-6 + 100 * 1e-5 + 200 * 2e-5
    )
    assert cost.cache_hit_ratio == pytest.approx(0.4)


def test_compute_usage_cost_reads_nested_usage_details() -> None:
    usage = CompletionUsage(
        prompt_tokens=100,
        completion_tokens=10,
        prompt_tokens_details={"cached_tokens": 25},
    )

    cost = compute_usage_cost("m", usage, registry=_REGISTRY)

    assert cost.cached_tokens == 25
    assert cost.uncached_prompt_tokens == 75
    assert cost.cache_hit_ratio == pytest.approx(0.25)


def test_compute_usage_cost_reads_anthropic_cache_field_names() -> None:
    usage = {
        "prompt_tokens": 100,
        "cache_read_input_tokens": 60,
        "cache_creation_input_tokens": 20,
    }

    cost = compute_usage_cost("m", usage, registry=_REGISTRY)

    assert (cost.cached_tokens, cost.cache_write_tokens) == (60, 20)
    assert cost.uncached_prompt_tokens == 20


@pytest.mark.parametrize(
    ("usage", "prompt", "cached", "write"),
    [
        (None, 0, 0, 0),
        ({}, 0, 0, 0),
        ({"prompt_tokens": -5, "completion_tokens": -1, "cached_tokens": -3}, 0, 0, 0),
        ({"prompt_tokens": 100, "cached_tokens": 150}, 100, 100, 0),
        (
            {"prompt_tokens": 100, "cached_tokens": 80, "cache_write_tokens": 50},
            100,
            80,
            20,
        ),
        ({"prompt_tokens": "many", "completion_tokens": None}, 0, 0, 0),
        ({"prompt_tokens": float("inf")}, 0, 0, 0),
    ],
)
def test_compute_usage_cost_clamps_invalid_counts(
    usage: dict[str, Any] | None, prompt: int, cached: int, write: int
) -> None:
    cost = compute_usage_cost("m", usage, registry=_REGISTRY)

    assert (cost.prompt_tokens, cost.cached_tokens, cost.cache_write_tokens) == (
        prompt,
        cached,
        write,
    )
    assert cost.uncached_prompt_tokens == prompt - cached - write
    assert cost.total_cost_usd >= 0


@pytest.mark.parametrize("model", [None, "", "no-such-model"])
def test_compute_usage_cost_prices_unknown_model_at_zero(model: str | None) -> None:
    cost = compute_usage_cost(model, _FULL_USAGE)

    assert cost.model == (model or "")
    assert cost.prompt_tokens == 1000
    assert cost.total_cost_usd == 0.0
    assert cost.cache_hit_ratio == pytest.approx(0.4)


def test_compute_usage_cost_treats_bad_registry_prices_as_zero() -> None:
    negative = _Registry(input_cost_per_token=-1, output_cost_per_token=float("nan"))

    cost = compute_usage_cost("m", _FULL_USAGE, registry=negative)

    assert cost.total_cost_usd == 0.0


def test_compute_usage_cost_bills_cached_tokens_at_input_rate_without_cache_price() -> (
    None
):
    registry = _Registry(input_cost_per_token=1e-5, output_cost_per_token=1e-5)

    cost = compute_usage_cost("m", _FULL_USAGE, registry=registry)

    assert cost.cached_cost_usd == pytest.approx(400 * 1e-5)


def test_compute_usage_cost_uses_bundled_registry_prices() -> None:
    info = lookup("gpt-4o-mini")

    cost = compute_usage_cost(
        "gpt-4o-mini", {"prompt_tokens": 1000, "completion_tokens": 100}
    )

    assert cost.total_cost_usd == pytest.approx(
        1000 * info.input_cost_per_token + 100 * info.output_cost_per_token
    )
    assert cost.total_cost_usd > 0


def test_session_meter_accumulates_and_summarizes_per_model() -> None:
    meter = SessionTokenMeter()
    first = compute_usage_cost("a", _FULL_USAGE, registry=_REGISTRY)
    second = compute_usage_cost(
        "b", {"prompt_tokens": 100, "completion_tokens": 50}, registry=_REGISTRY
    )
    assert meter.add(first, call_id="c1")
    assert meter.add(second, call_id="c2")
    assert meter.add(first, call_id="c3")

    summary = meter.summary()

    assert isinstance(summary, MeterSummary)
    assert summary.total_calls == 3
    assert summary.total_cost_usd == pytest.approx(
        2 * first.total_cost_usd + second.total_cost_usd
    )
    assert summary.overall_cache_hit_ratio == pytest.approx(800 / 2100)
    assert set(summary.by_model) == {"a", "b"}
    assert summary.by_model["a"].calls == 2
    assert summary.by_model["a"].cache_hit_ratio == pytest.approx(0.4)
    assert summary.by_model["b"].cache_hit_ratio == 0.0
    assert summary.model_dump_json()


def test_session_meter_deduplicates_replayed_call_ids() -> None:
    meter = SessionTokenMeter()
    cost = compute_usage_cost("a", _FULL_USAGE, registry=_REGISTRY)

    assert meter.add(cost, call_id="call-1") is True
    assert meter.add(cost, call_id="call-1") is False
    assert meter.add(cost) is True
    assert meter.summary().total_calls == 2


class _FakeClient(ProviderClient):
    def __init__(self, *steps: object) -> None:
        super().__init__({"model": "configured"})
        self.steps = list(steps)
        self.calls: list[str | None] = []

    def _step(self, model: str | None) -> object:
        self.calls.append(model)
        return self.steps.pop(0) if len(self.steps) > 1 else self.steps[0]

    async def create_chat_completion(
        self, messages: list[Any], model: str | None = None, **kwargs: Any
    ) -> CompletionResponse:
        step = self._step(model)
        if isinstance(step, BaseException):
            raise step
        assert isinstance(step, CompletionResponse)
        return step

    async def stream_chat_completion(
        self, messages: list[Any], model: str | None = None, **kwargs: Any
    ) -> AsyncIterator[StreamEvent]:
        step = self._step(model)
        assert isinstance(step, list)
        for event in step:
            if isinstance(event, BaseException):
                raise event
            yield event


def _ok(text: str = "ok") -> CompletionResponse:
    return CompletionResponse.model_validate(
        {
            "id": "r1",
            "object": "chat.completion",
            "created": 0,
            "model": "m",
            "choices": [
                {"index": 0, "message": {"role": "assistant", "content": text}}
            ],
        }
    )


def _stream(*chunks: str) -> list[StreamEvent]:
    events = [StreamEvent(type="stream_start")]
    events += [StreamEvent(type="text_delta", delta=c) for c in chunks]
    events.append(StreamEvent(type="done", response=_ok("".join(chunks))))
    return events


def _error_event(exc: Exception) -> StreamEvent:
    return StreamEvent(type="error", error=StreamError.from_exception(exc))


def _target(
    name: str, client: ProviderClient, model: str | None = None
) -> tuple[FallbackTarget, ProviderClient]:
    return FallbackTarget(name=name, model=model, provider_name="fake"), client


async def _drain(events: AsyncIterator[StreamEvent]) -> list[StreamEvent]:
    return [event async for event in events]


def _recorder(events: list[FallbackEvent]) -> Any:
    async def on_fallback(event: FallbackEvent) -> None:
        events.append(event)

    return on_fallback


async def test_fallback_client_cascades_on_rate_limit_and_reports_event() -> None:
    primary = _FakeClient(RateLimitError("slow down", status_code=429))
    secondary = _FakeClient(_ok("from secondary"))
    events: list[FallbackEvent] = []
    client = FallbackProviderClient(
        [_target("primary", primary), _target("secondary", secondary, model="m2")],
        on_fallback=_recorder(events),
    )

    response = await client.create_chat_completion([{"role": "user", "content": "hi"}])

    assert response.choices[0].message.content == "from secondary"
    assert primary.calls == [None]
    assert secondary.calls == ["m2"]
    assert [e.model_dump() for e in events] == [
        {
            "from_target": "primary",
            "to_target": "secondary",
            "reason": "slow down",
            "error_type": "RateLimitError",
            "status_code": 429,
            "attempt": 2,
        }
    ]


@pytest.mark.parametrize(
    "exc",
    [
        APIConnectionError("down"),
        TimeoutError("late"),
        BadRequestError("bug", status_code=500),
    ],
)
async def test_fallback_client_cascades_on_each_transient_error(exc: Exception) -> None:
    client = FallbackProviderClient(
        [_target("a", _FakeClient(exc)), _target("b", _FakeClient(_ok()))]
    )

    response = await client.create_chat_completion([])

    assert response.choices[0].message.content == "ok"


@pytest.mark.parametrize(
    "exc",
    [
        BadRequestError("bad param", status_code=400),
        ContextLengthError("too long", status_code=413),
        AuthError("bad key", status_code=401),
    ],
)
async def test_fallback_client_raises_non_retryable_error_without_cascading(
    exc: Exception,
) -> None:
    events: list[FallbackEvent] = []
    secondary = _FakeClient(_ok())
    client = FallbackProviderClient(
        [_target("a", _FakeClient(exc)), _target("b", secondary)],
        on_fallback=_recorder(events),
    )

    with pytest.raises(type(exc)):
        await client.create_chat_completion([])

    assert secondary.calls == []
    assert events == []


async def test_fallback_client_cascades_on_auth_only_when_allowed() -> None:
    targets = [
        _target("a", _FakeClient(AuthError("bad key", status_code=401))),
        _target("b", _FakeClient(_ok())),
    ]

    with pytest.raises(AuthError):
        await FallbackProviderClient(targets).create_chat_completion([])

    response = await FallbackProviderClient(
        targets, allow_auth_fallback=True
    ).create_chat_completion([])

    assert response.choices[0].message.content == "ok"


async def test_fallback_client_raises_last_error_when_every_target_fails() -> None:
    client = FallbackProviderClient(
        [
            _target("a", _FakeClient(TimeoutError("t"))),
            _target("b", _FakeClient(APIConnectionError("c"))),
        ]
    )

    with pytest.raises(APIConnectionError):
        await client.create_chat_completion([])


def test_fallback_client_rejects_empty_targets() -> None:
    with pytest.raises(ValueError):
        FallbackProviderClient([])


async def test_fallback_client_delegates_request_options_to_first_target() -> None:
    client = FallbackProviderClient(
        [_target("a", _FakeClient(_ok()), "m1"), _target("b", _FakeClient(_ok()))]
    )

    assert isinstance(client, ProviderClient)
    assert client.request_options(max_tokens=99) == {"max_tokens": 99}
    assert client.resolve_model() == "m1"
    assert await client.list_models() == []


async def test_fallback_client_opens_circuit_after_threshold_and_skips_target() -> None:
    now = 100.0
    primary = _FakeClient(RateLimitError("limited", status_code=429))
    secondary = _FakeClient(_ok())
    client = FallbackProviderClient(
        [_target("a", primary), _target("b", secondary)],
        circuit_config=CircuitBreakerConfig(failure_threshold=3, cooldown_seconds=60.0),
        clock=lambda: now,
    )

    for _ in range(4):
        await client.create_chat_completion([])

    assert len(primary.calls) == 3
    assert len(secondary.calls) == 4


async def test_fallback_client_probes_half_open_target_after_cooldown() -> None:
    now = 0.0
    primary = _FakeClient(
        *[RateLimitError("limited", status_code=429)] * 2, _ok("recovered")
    )
    secondary = _FakeClient(_ok())
    client = FallbackProviderClient(
        [_target("a", primary), _target("b", secondary)],
        circuit_config=CircuitBreakerConfig(failure_threshold=2, cooldown_seconds=30.0),
        clock=lambda: now,
    )

    for _ in range(2):
        await client.create_chat_completion([])
    now = 10.0
    await client.create_chat_completion([])
    assert len(primary.calls) == 2

    now = 30.0
    response = await client.create_chat_completion([])
    assert response.choices[0].message.content == "recovered"
    assert len(primary.calls) == 3

    now = 100.0
    await client.create_chat_completion([])
    assert len(primary.calls) == 4


async def test_fallback_client_forces_earliest_recovering_target_when_all_open() -> (
    None
):
    now = 0.0
    primary = _FakeClient(*[TimeoutError("a")] * 3, _ok("a back"))
    secondary = _FakeClient(*[TimeoutError("b")] * 2)
    client = FallbackProviderClient(
        [_target("a", primary), _target("b", secondary)],
        circuit_config=CircuitBreakerConfig(failure_threshold=2, cooldown_seconds=30.0),
        clock=lambda: now,
    )

    for _ in range(2):
        with pytest.raises(TimeoutError):
            await client.create_chat_completion([])
    assert len(primary.calls) == 2
    assert len(secondary.calls) == 2

    now = 20.0
    with pytest.raises(TimeoutError):
        await client.create_chat_completion([])
    assert len(primary.calls) == 3
    assert len(secondary.calls) == 3

    now = 40.0
    response = await client.create_chat_completion([])
    assert response.choices[0].message.content == "a back"
    assert len(primary.calls) == 4


async def test_fallback_client_cascades_stream_before_first_content_chunk() -> None:
    primary = _FakeClient(
        [
            StreamEvent(type="stream_start"),
            _error_event(RateLimitError("429", status_code=429)),
        ]
    )
    secondary = _FakeClient(_stream("hello"))
    events: list[FallbackEvent] = []
    client = FallbackProviderClient(
        [_target("a", primary), _target("b", secondary)], on_fallback=_recorder(events)
    )

    received = await _drain(client.stream_chat_completion([]))

    assert [e.type for e in received] == ["stream_start", "text_delta", "done"]
    assert received[-1].response.choices[0].message.content == "hello"
    assert [e.attempt for e in events] == [2]


async def test_fallback_client_cascades_stream_that_raises_before_first_chunk() -> None:
    primary = _FakeClient([TimeoutError("slow")])
    secondary = _FakeClient(_stream("hello"))
    client = FallbackProviderClient([_target("a", primary), _target("b", secondary)])

    received = await _drain(client.stream_chat_completion([]))

    assert received[-1].response.choices[0].message.content == "hello"
    assert primary.calls == [None]


async def test_fallback_client_never_switches_model_after_content_was_emitted() -> None:
    primary = _FakeClient(
        [*_stream("partial")[:-1], _error_event(RateLimitError("429", status_code=429))]
    )
    secondary = _FakeClient(_stream("other model"))
    events: list[FallbackEvent] = []
    client = FallbackProviderClient(
        [_target("a", primary), _target("b", secondary)], on_fallback=_recorder(events)
    )

    received = await _drain(client.stream_chat_completion([]))

    assert [e.type for e in received] == ["stream_start", "text_delta", "error"]
    assert received[1].delta == "partial"
    assert secondary.calls == []
    assert events == []


async def test_fallback_client_switches_after_thinking_only() -> None:
    primary = _FakeClient(
        [
            StreamEvent(type="stream_start"),
            StreamEvent(type="thinking_delta", delta="hm"),
            _error_event(TimeoutError("idle")),
        ]
    )
    client = FallbackProviderClient(
        [_target("a", primary), _target("b", _FakeClient(_stream("hello")))]
    )

    received = await _drain(client.stream_chat_completion([]))

    assert [e.type for e in received] == [
        "stream_start",
        "thinking_delta",
        "stream_start",
        "text_delta",
        "done",
    ]


async def test_fallback_client_treats_stream_without_done_as_failure() -> None:
    primary = _FakeClient([StreamEvent(type="stream_start")])
    secondary = _FakeClient(_stream("hello"))
    client = FallbackProviderClient(
        [_target("a", primary), _target("b", secondary)],
        circuit_config=CircuitBreakerConfig(failure_threshold=1),
    )

    for _ in range(2):
        received = await _drain(client.stream_chat_completion([]))
        assert received[-1].type == "done"

    assert len(primary.calls) == 1
    assert len(secondary.calls) == 2


async def test_fallback_client_closes_failed_stream_before_next_target() -> None:
    order: list[str] = []

    class _Tracked(_FakeClient):
        async def stream_chat_completion(
            self, messages: list[Any], model: str | None = None, **kwargs: Any
        ) -> AsyncIterator[StreamEvent]:
            order.append("open")
            try:
                for event in self.steps[0]:
                    yield event
            finally:
                order.append("close")

    client = FallbackProviderClient(
        [
            _target("a", _Tracked([_error_event(TimeoutError("idle"))])),
            _target("b", _Tracked(_stream("hello"))),
        ]
    )

    await _drain(client.stream_chat_completion([]))

    assert order == ["open", "close", "open", "close"]


async def test_fallback_client_reraises_mid_stream_exception_without_switching() -> (
    None
):
    primary = _FakeClient(
        [*_stream("partial")[:-1], RateLimitError("429", status_code=429)]
    )
    secondary = _FakeClient(_stream("other model"))
    client = FallbackProviderClient([_target("a", primary), _target("b", secondary)])
    received: list[StreamEvent] = []

    with pytest.raises(RateLimitError):
        async for event in client.stream_chat_completion([]):
            received.append(event)

    assert [e.type for e in received] == ["stream_start", "text_delta"]
    assert secondary.calls == []


async def test_fallback_client_forwards_non_retryable_stream_error_before_content() -> (
    None
):
    secondary = _FakeClient(_stream("other model"))
    client = FallbackProviderClient(
        [
            _target(
                "a",
                _FakeClient(
                    [_error_event(ContextLengthError("too long", status_code=413))]
                ),
            ),
            _target("b", secondary),
        ]
    )

    assert [e.type for e in await _drain(client.stream_chat_completion([]))] == [
        "error"
    ]
    assert secondary.calls == []


async def test_fallback_client_counts_consecutive_failures_per_target() -> None:
    now = 0.0
    primary = _FakeClient(
        TimeoutError("t"), TimeoutError("t"), _ok(), TimeoutError("t"), _ok("fine")
    )
    client = FallbackProviderClient(
        [_target("a", primary), _target("b", _FakeClient(_ok("b")))],
        circuit_config=CircuitBreakerConfig(failure_threshold=3, cooldown_seconds=60.0),
        clock=lambda: now,
    )

    answers = []
    for _ in range(5):
        response = await client.create_chat_completion([])
        answers.append(response.choices[0].message.content)

    assert primary.calls == [None] * 5
    assert answers == ["b", "b", "ok", "b", "fine"]


class _NoRetryClient(ProviderClient):
    def __init__(self, name: str, *, no_retry: bool = False) -> None:
        super().__init__({"model": "m"})
        self.name = name
        self.no_retry = no_retry

    def with_no_sdk_retries(self) -> _NoRetryClient:
        return _NoRetryClient(self.name, no_retry=True)

    async def create_chat_completion(
        self, messages: list[Any], model: str | None = None, **kwargs: Any
    ) -> CompletionResponse:
        return _ok(self.name)

    async def stream_chat_completion(
        self, messages: list[Any], model: str | None = None, **kwargs: Any
    ) -> AsyncIterator[StreamEvent]:
        for event in _stream(self.name):
            yield event


async def test_fallback_with_no_sdk_retries_wraps_targets_and_shares_circuits() -> None:
    primary = _NoRetryClient("primary")
    secondary = _NoRetryClient("secondary")
    client = FallbackProviderClient(
        [_target("a", primary, "ma"), _target("b", secondary, "mb")],
        circuit_config=CircuitBreakerConfig(
            failure_threshold=1,
            cooldown_seconds=60.0,
        ),
        on_fallback=_recorder([]),
        allow_auth_fallback=True,
        clock=lambda: 5.0,
    )

    view = client.with_no_sdk_retries()

    assert view is not client
    assert [target.name for target, _ in view.targets] == ["a", "b"]
    assert [target.model for target, _ in view.targets] == ["ma", "mb"]
    assert all(target_client.no_retry for _, target_client in view.targets)
    assert not any(target_client.no_retry for _, target_client in client.targets)
    assert view._circuits is client._circuits
    assert view._on_fallback is client._on_fallback
    assert view._clock is client._clock
    assert view._allow_auth_fallback is True

    view._record_failure(0)
    assert client._circuits[0].failures == 1
    response = await view.create_chat_completion([])
    assert response.choices[0].message.content == "secondary"

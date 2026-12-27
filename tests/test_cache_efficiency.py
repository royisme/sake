import asyncio
from pathlib import Path
from typing import Any

import pytest

from sake.agent.runtime import RuntimeEvent, TapeEntry, TapeEntryKind
from sake.app.build import build_app_runtime
from sake.app.commands.cache import cache_view
from sake.app.commands.router import SlashCommandRouter
from sake.app.extensions.builtins.cache_efficiency import (
    CacheRecord,
    State,
    aggregate_records,
    extract_records,
    fold_entries,
    load_state,
    merge_models,
    render_report,
    save_state,
)
from sake.session import FileTapeStore


def _usage_entry(
    entry_id: int,
    *,
    prompt: int,
    cached: int | None = None,
    completion: int = 10,
    model: str = "m1",
    write: int | None = None,
) -> TapeEntry:
    details: dict[str, Any] = {}
    if cached is not None:
        details["cached_tokens"] = cached
    if write is not None:
        details["cache_write_tokens"] = write
    usage: dict[str, Any] = {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
    }
    if details:
        usage["prompt_tokens_details"] = details
    return TapeEntry(
        id=entry_id,
        kind=TapeEntryKind.USAGE,
        payload={"usage": usage, "model": model},
    )


def _event_entry(
    entry_id: int, event_type: str, data: dict[str, Any] | None = None
) -> TapeEntry:
    return TapeEntry(
        id=entry_id,
        kind=TapeEntryKind.EVENT,
        payload={"type": event_type, "data": data or {}},
    )


def _record(
    model: str,
    prompt: int,
    cached: int | None,
    *,
    completion: int = 10,
    write: int | None = None,
    latency_ms: float | None = None,
) -> CacheRecord:
    return CacheRecord(
        model=model,
        prompt_tokens=prompt,
        cached_tokens=cached,
        cache_write_tokens=write,
        completion_tokens=completion,
        latency_ms=latency_ms,
    )


def test_extract_records_uses_usage_and_enriches_latency_without_double_count() -> None:
    entries = [
        _event_entry(1, "trace.llm_call", {"latency_ms": 50.0}),
        _usage_entry(2, prompt=1000, cached=800),
        _event_entry(3, "trace.compaction", {}),
        _usage_entry(4, prompt=1200, cached=0),
        _event_entry(5, "trace.llm_call", {"latency_ms": 240.0}),
    ]

    records = extract_records(entries)

    assert len(records) == 2
    assert records[0].latency_ms == 50.0
    assert records[0].hit_ratio == pytest.approx(0.8)
    assert records[1].latency_ms == 240.0
    assert records[1].preceding_event == "trace.compaction"


def test_extract_records_missing_cached_is_unknown_not_zero() -> None:
    records = extract_records([_usage_entry(1, prompt=500, cached=None)])

    assert records[0].cached_tokens is None
    assert records[0].covered is False
    assert records[0].hit_ratio is None


def test_aggregate_hit_ratio_is_token_weighted_not_mean_of_ratios() -> None:
    records = [
        _record("m1", 100, 90),
        _record("m1", 10_000, 0),
    ]

    stats = aggregate_records(records)["m1"]

    # Token-weighted: 90/10100 ≈ 0.9%; a naive mean would claim 45%.
    assert stats.total_input == 10_100
    assert stats.cached_read == 90
    assert stats.cached_read / stats.total_input == pytest.approx(90 / 10_100)


def test_aggregate_steady_state_excludes_first_call_per_model() -> None:
    records = [
        _record("m1", 1000, 0),  # cold first call for m1
        _record("m1", 2000, 1500),
        _record("m2", 1000, 100),  # cold first call for m2
    ]

    models = aggregate_records(records)

    assert models["m1"].steady_input == 2000
    assert models["m1"].steady_cached == 1500
    assert models["m2"].steady_input == 0


def test_aggregate_coverage_and_write_semantics() -> None:
    records = [
        _record("m1", 1000, None),
        _record("m1", 1000, 500, write=200),
    ]

    stats = aggregate_records(records)["m1"]

    assert stats.calls == 2
    assert stats.covered_calls == 1
    assert stats.has_write_data is True
    assert stats.cache_write == 200


def test_aggregate_caps_cached_at_prompt() -> None:
    stats = aggregate_records([_record("m1", 100, 500)])["m1"]

    assert stats.cached_read == 100


def test_fold_entries_is_idempotent_and_sessions_do_not_wipe_each_other() -> None:
    entries = [_usage_entry(1, prompt=1000, cached=500)]
    state = fold_entries(State(), entries, session_id="s1")
    state = fold_entries(state, entries, session_id="s1")

    assert state.sessions["s1"].models["m1"].calls == 1
    assert state.sessions["s1"].cursor == 1

    # A new session gets its own bucket; s1's lifetime data survives.
    state = fold_entries(state, entries, session_id="s2")
    assert state.sessions["s2"].models["m1"].calls == 1
    assert state.sessions["s1"].models["m1"].calls == 1
    assert merge_models(state)["m1"].calls == 2
    assert merge_models(state)["m1"].cached_read == 1000


def test_state_roundtrip(tmp_path: Path) -> None:
    state = fold_entries(
        State(), [_usage_entry(1, prompt=100, cached=10)], session_id="s1"
    )
    path = tmp_path / "state.json"
    save_state(path, state)

    loaded = load_state(path)

    assert loaded.sessions["s1"].cursor == 1
    assert loaded.sessions["s1"].models["m1"].total_input == 100
    assert load_state(tmp_path / "missing.json").sessions == {}


def test_load_state_discards_corrupt_file(tmp_path: Path) -> None:
    path = tmp_path / "state.json"
    path.write_text('{"version": 2, "sessions": {"s1": {"cursor": "bogus"}}}')

    state = load_state(path)

    assert state.sessions == {}
    # Self-heals: folding over the corrupt file starts clean, not stuck.
    entries = [_usage_entry(1, prompt=100, cached=10)]
    state = fold_entries(state, entries, session_id="s1")
    assert state.sessions["s1"].models["m1"].calls == 1


def test_render_report_zero_coverage_message() -> None:
    models = aggregate_records([_record("m1", 1000, None)])

    text = render_report(models, scope="this session")

    assert "does not report cache usage" in text
    assert "coverage=0.0%" in text
    assert "write=n/a" in text


def test_render_report_spike_flag_after_compaction() -> None:
    records = [
        _record("m1", 5000, 4500),
        CacheRecord(
            model="m1",
            prompt_tokens=5000,
            cached_tokens=100,
            cache_write_tokens=None,
            completion_tokens=10,
            preceding_event="trace.compaction",
        ),
    ]

    text = render_report(
        aggregate_records(records), scope="this session", records=records
    )

    assert "cache break (after trace.compaction)" in text


def _seed_usage(runtime: Any, *, cached: int | None, prompt: int = 1000) -> None:
    details: dict[str, Any] = {}
    if cached is not None:
        details["cached_tokens"] = cached
    usage: dict[str, Any] = {"prompt_tokens": prompt, "completion_tokens": 5}
    if details:
        usage["prompt_tokens_details"] = details
    runtime.record.tape.append(
        TapeEntryKind.USAGE, {"usage": usage, "model": "stub-model"}
    )


@pytest.mark.asyncio
async def test_extension_folds_tape_on_loop_finish(tmp_path: Path) -> None:
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        trusted=False,
    )
    _seed_usage(runtime, cached=0)
    _seed_usage(runtime, cached=900)

    assert runtime.extension_manager is not None

    async def _settle() -> None:
        tasks = [
            task
            for ctx in runtime.extension_manager.contexts
            for task in list(ctx._tasks.values())
        ]
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    await runtime.session.bus.emit(
        RuntimeEvent(type="loop.finish", data={"status": "completed"})
    )
    await _settle()
    # Second finish must not double-count (cursor idempotency), and this
    # emit happens only after the first fold fully persisted.
    await runtime.session.bus.emit(
        RuntimeEvent(type="loop.finish", data={"status": "completed"})
    )
    await _settle()

    ctx = next(
        c for c in runtime.extension_manager.contexts if c.name == "cache_efficiency"
    )
    state = load_state(ctx.storage_dir / "cache_efficiency.json")
    assert merge_models(state)["stub-model"].calls == 2
    assert merge_models(state)["stub-model"].cached_read == 900

    view = cache_view(runtime)
    assert "stub-model" in view
    assert "steady-hit=90.0%" in view
    assert "stub-model" in cache_view(runtime, lifetime=True)


def test_cache_view_without_usage(tmp_path: Path) -> None:
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        trusted=False,
    )

    assert "No usage recorded" in cache_view(runtime)
    assert "No lifetime cache data" in cache_view(runtime, lifetime=True)


@pytest.mark.asyncio
async def test_cache_command_usage_validation(tmp_path: Path) -> None:
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        trusted=False,
    )
    router = SlashCommandRouter(runtime)

    bad = await router.run("/cache --bogus")
    assert bad.message.startswith("Usage: /cache")

    ok = await router.run("/cache")
    assert "No usage recorded" in ok.message


def test_write_only_record_counts_as_covered() -> None:
    records = extract_records([_usage_entry(1, prompt=1000, cached=None, write=950)])

    assert records[0].covered is True
    stats = aggregate_records(records)["m1"]
    assert stats.covered_calls == 1
    assert stats.cache_write == 950


def test_extract_records_ignores_nonfinite_and_error_latency() -> None:
    entries = [
        _event_entry(1, "trace.llm_call", {"latency_ms": 99.0, "is_error": True}),
        _usage_entry(2, prompt=1000, cached=float("inf")),  # type: ignore[arg-type]
        _event_entry(3, "runtime.context.build", {"tool_count": 12}),
        _event_entry(4, "runtime.context.build", {"tool_count": 14}),
        _usage_entry(5, prompt=1000, cached=100),
    ]

    records = extract_records(entries)

    assert records[0].latency_ms is None
    assert records[0].cached_tokens is None
    assert records[1].preceding_event == "tool set changed (12->14)"


def test_render_report_dollar_savings_for_priced_model() -> None:
    records = [_record("gpt-4o-mini", 10_000, 9_000, completion=100)]

    text = render_report(aggregate_records(records), scope="this session")

    assert "saved=$" in text


def test_render_report_states_the_anthropic_cache_write_premium() -> None:
    records = [_record("claude-sonnet-4-6", 1000, 0, completion=0, write=1000)]

    text = render_report(aggregate_records(records), scope="this session")

    assert "(-25.0%)" in text
    assert "1.25x the input rate on Anthropic models, 1.0x elsewhere" in text


def test_render_report_prefill_estimate_for_unpriced_model() -> None:
    # Prefill-dominated sample: uncached=2000 >= 500, completion <= uncached.
    records = [_record("local-x", 3000, 1000, completion=100, latency_ms=2000.0)]

    text = render_report(aggregate_records(records), scope="this session")

    assert "est. prefill saved=" in text


def test_fold_incremental_append_keeps_steady_state() -> None:
    first = [_usage_entry(1, prompt=1000, cached=0)]
    state = fold_entries(State(), first, session_id="s1")
    state = fold_entries(
        state, [*first, _usage_entry(2, prompt=2000, cached=1500)], session_id="s1"
    )

    stats = state.sessions["s1"].models["m1"]
    assert stats.calls == 2
    assert stats.steady_input == 2000
    assert stats.steady_cached == 1500


def test_anchor_mismatch_rebuilds_only_own_bucket() -> None:
    state = fold_entries(
        State(), [_usage_entry(1, prompt=1000, cached=100)], session_id="s1"
    )
    state = fold_entries(
        state, [_usage_entry(1, prompt=1000, cached=200)], session_id="s2"
    )
    rewritten = [
        _usage_entry(50, prompt=1000, cached=300),
        _usage_entry(51, prompt=1000, cached=400),
    ]
    state = fold_entries(state, rewritten, session_id="s1")

    assert state.sessions["s1"].models["m1"].calls == 2
    assert state.sessions["s1"].models["m1"].cached_read == 700
    assert state.sessions["s2"].models["m1"].calls == 1
    assert state.sessions["s2"].models["m1"].cached_read == 200


def test_user_entry_blocks_latency_backfill() -> None:
    entries = [
        _usage_entry(1, prompt=1000, cached=500),
        TapeEntry(
            id=2,
            kind=TapeEntryKind.USER,
            payload={"content": "next turn"},
        ),
        _event_entry(3, "trace.llm_call", {"latency_ms": 99.0}),
        _usage_entry(4, prompt=1000, cached=600),
    ]

    records = extract_records(entries)

    assert records[0].latency_ms is None
    assert records[1].latency_ms == 99.0


def test_unchanged_tool_count_does_not_override_break() -> None:
    entries = [
        _event_entry(1, "trace.compaction", {}),
        _event_entry(2, "runtime.context.build", {"tool_count": 12}),
        _event_entry(3, "runtime.context.build", {"tool_count": 12}),
        _usage_entry(4, prompt=1000, cached=10),
    ]

    records = extract_records(entries)

    assert records[0].preceding_event == "trace.compaction"


def test_contradictory_bucket_state_is_discarded() -> None:
    state = State.from_dict(
        {
            "version": 2,
            "sessions": {
                "s": {
                    "cursor": 0,
                    "anchor_id": None,
                    "records_seen": 1,
                    "models": {},
                }
            },
        }
    )

    assert state.sessions == {}


def test_trend_shows_only_last_20_calls() -> None:
    records = [_record("m1", 2000, 1000) for _ in range(25)]

    text = render_report(
        aggregate_records(records), scope="this session", records=records
    )

    assert "#25" in text
    assert "#5 prompt" not in text

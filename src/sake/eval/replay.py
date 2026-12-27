"""Layer A deterministic offline tape replay regressor (zero tokens, <5s)."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Sequence
from pathlib import Path

from sake.agent.runtime.surface import (
    PRUNE_PLACEHOLDER,
    find_balanced_cut_index,
    hydrate_prune_state,
    is_tool_pairing_balanced,
    project_provider_entries,
    project_provider_messages,
    resolve_compaction_source_ids,
    resolve_lineage,
)
from sake.agent.runtime.tape import InMemoryTape, TapeEntry, TapeEntryKind
from sake.eval.models import (
    ReplayReport,
    ReplayScenario,
    ReplayScenarioResult,
    recorded_served_models,
)
from sake.eval.taxonomy import FailureTaxonomy


def _resolve_active_leaf(
    entries: Sequence[TapeEntry], explicit_leaf: int | None
) -> int | None:
    if explicit_leaf is not None:
        return explicit_leaf
    return InMemoryTape(list(entries)).active_leaf_id


def _check_prune_contract(
    scenario: ReplayScenario,
    entries: Sequence[TapeEntry],
    projected: Sequence[TapeEntry],
    failures: list[str],
) -> None:
    exp = scenario.expectation
    h_before, h_protected = hydrate_prune_state(entries)
    if (
        exp.expected_pruned_before_id is not None
        and h_before != exp.expected_pruned_before_id
    ):
        failures.append(
            f"pruned_before_id={h_before} != {exp.expected_pruned_before_id}"
        )
    if exp.expected_protected_tools is not None:
        expected_set = set(exp.expected_protected_tools)
        if set(h_protected) != expected_set:
            failures.append(
                f"protected_tools={sorted(h_protected)} != {sorted(expected_set)}"
            )
    by_id = {e.id: e for e in projected}
    for eid in exp.expected_pruned_entry_ids:
        entry = by_id.get(eid)
        if entry is None:
            failures.append(f"pruned entry {eid} missing from projection")
        elif entry.payload.get("content") != PRUNE_PLACEHOLDER:
            failures.append(f"entry {eid} content was not pruned to placeholder")
    for eid in exp.expected_preserved_entry_ids:
        entry = by_id.get(eid)
        if entry is None:
            failures.append(f"preserved entry {eid} missing from projection")
        elif entry.payload.get("content") == PRUNE_PLACEHOLDER:
            failures.append(f"preserved entry {eid} unexpectedly pruned")


def _check_compaction_and_pairing(
    scenario: ReplayScenario,
    entries: Sequence[TapeEntry],
    active_leaf: int | None,
    projected: Sequence[TapeEntry],
    failures: list[str],
) -> None:
    exp = scenario.expectation
    if exp.expected_compaction_source_ids:
        ancestry = resolve_lineage(entries, active_leaf)
        by_id = {e.id: e for e in entries}
        for comp_id, expected_ids in exp.expected_compaction_source_ids.items():
            comp_entry = by_id.get(comp_id)
            if comp_entry is None or comp_entry.kind_value != TapeEntryKind.COMPACTION:
                failures.append(f"compaction entry {comp_id} missing")
                continue
            actual = resolve_compaction_source_ids(comp_entry, ancestry)
            if actual != expected_ids:
                failures.append(
                    f"compaction {comp_id} source_entry_ids={actual} != {expected_ids}"
                )
    if exp.expect_pairing_balanced is not None:
        balanced = is_tool_pairing_balanced(projected)
        if balanced != exp.expect_pairing_balanced:
            failures.append(
                f"is_tool_pairing_balanced={balanced} != {exp.expect_pairing_balanced}"
            )
    if exp.candidate_cut_index is not None:
        cut = find_balanced_cut_index(entries, exp.candidate_cut_index)
        if cut != exp.expected_balanced_cut_index:
            failures.append(
                f"find_balanced_cut_index={cut} != {exp.expected_balanced_cut_index}"
            )


def run_replay_scenario(
    scenario: ReplayScenario,
    *,
    taxonomy: FailureTaxonomy | None = None,
) -> ReplayScenarioResult:
    """Execute one offline deterministic tape replay scenario."""
    entries = [TapeEntry.model_validate(item) for item in scenario.entries]
    active_leaf = _resolve_active_leaf(entries, scenario.active_leaf_id)
    protected = frozenset(scenario.protected_tools)
    projected = project_provider_entries(
        entries,
        active_leaf,
        pruned_before_id=scenario.pruned_before_id,
        protected_tools=protected,
    )
    messages = project_provider_messages(
        entries,
        active_leaf,
        pruned_before_id=scenario.pruned_before_id,
        protected_tools=protected,
    )
    failures: list[str] = []
    exp = scenario.expectation
    projected_ids = [e.id for e in projected]
    if exp.expected_entry_ids is not None and projected_ids != exp.expected_entry_ids:
        failures.append(f"projected_ids={projected_ids} != {exp.expected_entry_ids}")
    roles = [str(m.role) for m in messages]
    if exp.expected_message_roles is not None and roles != exp.expected_message_roles:
        failures.append(f"roles={roles} != {exp.expected_message_roles}")
    if exp.expected_canonical_model is not None:
        actual = recorded_served_models(entries)
        if not actual or any(a != exp.expected_canonical_model for a in actual):
            failures.append(
                f"served_model={actual or 'missing'} != "
                f"expected_canonical_model={exp.expected_canonical_model}"
            )
    _check_prune_contract(scenario, entries, projected, failures)
    _check_compaction_and_pairing(scenario, entries, active_leaf, projected, failures)

    clf = taxonomy or FailureTaxonomy()
    tags = clf.classify_tape(entries, feedback_records=scenario.feedback)
    detected = sorted({tag.kind for tag in tags}, key=lambda k: k.value)
    if exp.expected_failure_kinds:
        expected_kinds = set(exp.expected_failure_kinds)
        if not expected_kinds.issubset(set(detected)):
            missing = sorted(k.value for k in (expected_kinds - set(detected)))
            failures.append(
                f"missing failure kinds: {missing}; got {[k.value for k in detected]}"
            )

    return ReplayScenarioResult(
        scenario_id=scenario.id,
        passed=not failures,
        failures=failures,
        projected_entry_ids=projected_ids,
        detected_failures=detected,
    )


def run_replay_suite(
    scenarios: Sequence[ReplayScenario],
    *,
    suite_name: str = "replay",
    taxonomy: FailureTaxonomy | None = None,
) -> ReplayReport:
    """Run a sequence of deterministic replay scenarios and aggregate a report."""
    started = time.perf_counter()
    clf = taxonomy or FailureTaxonomy()
    results = [run_replay_scenario(sc, taxonomy=clf) for sc in scenarios]
    passed = sum(1 for r in results if r.passed)
    duration_ms = (time.perf_counter() - started) * 1000.0
    return ReplayReport(
        suite_name=suite_name,
        total=len(results),
        passed=passed,
        failed=len(results) - passed,
        duration_ms=duration_ms,
        results=results,
    )


def _load_scenarios_sync(path: Path) -> tuple[str, list[ReplayScenario]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return path.stem, [ReplayScenario.model_validate(item) for item in raw]
    suite_name = str(raw.get("suite") or path.stem)
    cases = [ReplayScenario.model_validate(item) for item in raw.get("scenarios", [])]
    return suite_name, cases


async def run_replay_file(
    path: Path, *, taxonomy: FailureTaxonomy | None = None
) -> ReplayReport:
    """Load a JSON replay fixture file asynchronously and run all scenarios."""
    suite_name, scenarios = await asyncio.to_thread(_load_scenarios_sync, Path(path))
    return run_replay_suite(scenarios, suite_name=suite_name, taxonomy=taxonomy)

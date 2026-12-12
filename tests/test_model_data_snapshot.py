"""Tests for the bundled LiteLLM model snapshot (R1).

Covers the on-disk artifact (size cap, schema sanity, presence of
sake-relevant ids) and the sync script's pure helpers (deterministic
filter + render). The end-to-end network path is not exercised here —
``--check`` mode is the regression check for sync drift and is run as
part of the dev workflow, not pytest.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = REPO_ROOT / "src" / "sake" / "provider" / "model_data" / "litellm.json"
SOURCE_MD = REPO_ROOT / "src" / "sake" / "provider" / "model_data" / "SOURCE.md"
SCRIPT = REPO_ROOT / "scripts" / "sync_model_registry.py"


def _load_script_module():
    """Import ``scripts/sync_model_registry.py`` as a module for unit tests."""
    spec = importlib.util.spec_from_file_location("sync_model_registry", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["sync_model_registry"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def snapshot() -> dict[str, dict[str, object]]:
    return json.loads(SNAPSHOT.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def sync_module():
    return _load_script_module()


class TestSnapshotArtifact:
    """The on-disk JSON file the wheel ships."""

    def test_file_exists_and_parses(self) -> None:
        assert SNAPSHOT.is_file()
        data = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
        assert isinstance(data, dict)

    def test_size_under_cap(self) -> None:
        # Hard cap mirrors scripts/sync_model_registry.MAX_OUTPUT_BYTES;
        # if the upstream balloons, the sync script bails — this catches
        # the case where someone bypassed the script and committed a
        # bloated file.
        assert SNAPSHOT.stat().st_size < 200_000, (
            "snapshot exceeds 200KB cap; tighten provider allowlist or "
            "field set in scripts/sync_model_registry.py"
        )

    def test_entry_count_reasonable(self, snapshot: dict[str, object]) -> None:
        # An empty snapshot indicates a filter regression (likely a typo
        # in the provider allowlist). 100 is well below the ~430 we
        # expect from the current allowlist; flag the regression cleanly
        # without coupling the test to upstream's exact size.
        assert len(snapshot) >= 100

    def test_no_sample_spec(self, snapshot: dict[str, object]) -> None:
        # The upstream file uses ``sample_spec`` as a schema doc, not a
        # real model — the filter must drop it.
        assert "sample_spec" not in snapshot

    def test_every_entry_is_chat_mode(
        self, snapshot: dict[str, dict[str, object]]
    ) -> None:
        for model_id, entry in snapshot.items():
            assert entry.get("mode") == "chat", f"{model_id} is not chat mode"

    def test_provider_allowlist_enforced(
        self, snapshot: dict[str, dict[str, object]], sync_module
    ) -> None:
        for model_id, entry in snapshot.items():
            provider = entry.get("litellm_provider")
            assert provider in sync_module.PROVIDER_ALLOWLIST, (
                f"{model_id}: provider {provider!r} not in allowlist"
            )

    def test_only_kept_fields_present(
        self, snapshot: dict[str, dict[str, object]], sync_module
    ) -> None:
        for model_id, entry in snapshot.items():
            extras = set(entry) - sync_module.KEEP_FIELDS
            assert not extras, f"{model_id}: unexpected fields {extras}"

    def test_sake_referenced_models_present(self, snapshot: dict[str, object]) -> None:
        # Drift guard: these are upstream ids that R3/R4 will resolve to
        # against sake's registry. If upstream stops shipping one of
        # them, we want a loud test failure, not a silent UNKNOWN
        # regression downstream.
        #
        # Note (id mapping): LiteLLM uses provider-prefixed ids for
        # non-OpenAI providers (e.g. ``gemini/gemini-2.5-flash``,
        # ``anthropic/claude-opus-4-5``). sake's current registry uses
        # bare ids (``gemini-2.5-flash``, ``claude-opus-4-8``). The
        # override + alias layer landing in R3 is responsible for
        # bridging the two id spaces; this test asserts the upstream
        # half exists.
        for model_id in (
            "gpt-4o",
            "gpt-4o-mini",
            "gemini/gemini-2.5-flash",
            "gemini/gemini-2.5-pro",
        ):
            assert model_id in snapshot, (
                f"{model_id} dropped from upstream snapshot — re-pin or "
                "extend the override layer"
            )

    def test_gpt_4o_mini_shape(self, snapshot: dict[str, dict[str, object]]) -> None:
        # Lock the shape we depend on for at least one well-known model.
        entry = snapshot["gpt-4o-mini"]
        assert entry.get("max_input_tokens") == 128_000
        assert entry.get("max_output_tokens") == 16_384
        assert entry.get("litellm_provider") == "openai"
        assert entry.get("supports_function_calling") is True


class TestSourceMd:
    """The provenance file alongside the snapshot."""

    def test_source_md_exists(self) -> None:
        assert SOURCE_MD.is_file()

    def test_records_upstream_url(self) -> None:
        text = SOURCE_MD.read_text(encoding="utf-8")
        assert "raw.githubusercontent.com/BerriAI/litellm" in text

    def test_records_license(self) -> None:
        text = SOURCE_MD.read_text(encoding="utf-8")
        assert "MIT" in text

    def test_records_filter_summary(self) -> None:
        text = SOURCE_MD.read_text(encoding="utf-8")
        assert "Filter:" in text
        assert "mode=chat" in text


class TestFilterEntries:
    """``filter_entries`` is the deterministic core of the sync script."""

    def test_drops_sample_spec(self, sync_module) -> None:
        out = sync_module.filter_entries(
            {
                "sample_spec": {"mode": "chat", "litellm_provider": "openai"},
                "real": {"mode": "chat", "litellm_provider": "openai"},
            }
        )
        assert "sample_spec" not in out
        assert "real" in out

    def test_drops_non_chat_modes(self, sync_module) -> None:
        out = sync_module.filter_entries(
            {
                "embed": {"mode": "embedding", "litellm_provider": "openai"},
                "img": {"mode": "image_generation", "litellm_provider": "openai"},
                "chat": {"mode": "chat", "litellm_provider": "openai"},
            }
        )
        assert list(out) == ["chat"]

    def test_drops_unallowed_providers(self, sync_module) -> None:
        out = sync_module.filter_entries(
            {
                "bedrock-thing": {"mode": "chat", "litellm_provider": "bedrock"},
                "azure-thing": {"mode": "chat", "litellm_provider": "azure"},
                "ok": {"mode": "chat", "litellm_provider": "openai"},
            }
        )
        assert list(out) == ["ok"]

    def test_strips_unwanted_fields(self, sync_module) -> None:
        out = sync_module.filter_entries(
            {
                "m": {
                    "mode": "chat",
                    "litellm_provider": "openai",
                    "max_input_tokens": 128_000,
                    "supported_regions": ["us-west-2", "eu-west-1"],
                    "vector_store_cost_per_gb_per_day": 0.0,
                    "code_interpreter_cost_per_session": 0.0,
                },
            }
        )
        kept = out["m"]
        assert "max_input_tokens" in kept
        assert "supported_regions" not in kept
        assert "vector_store_cost_per_gb_per_day" not in kept
        assert "code_interpreter_cost_per_session" not in kept

    def test_skips_non_dict_entries(self, sync_module) -> None:
        # Defensive: the upstream JSON is hand-edited and could contain
        # garbage; the filter must not crash on a stray value.
        out = sync_module.filter_entries(
            {
                "broken": "not a dict",
                "ok": {"mode": "chat", "litellm_provider": "openai"},
            }
        )
        assert list(out) == ["ok"]


class TestRenderDeterminism:
    """Same input → byte-identical output. Required for clean PR diffs."""

    def test_render_is_deterministic(self, sync_module) -> None:
        sample = {
            "z-model": {"litellm_provider": "openai", "max_input_tokens": 1},
            "a-model": {"litellm_provider": "openai", "max_input_tokens": 2},
        }
        first = sync_module.render_json(sample)
        second = sync_module.render_json(sample)
        assert first == second

    def test_render_sorts_keys(self, sync_module) -> None:
        sample = {
            "z-model": {"litellm_provider": "openai", "max_input_tokens": 1},
            "a-model": {"litellm_provider": "openai", "max_input_tokens": 2},
        }
        text = sync_module.render_json(sample).decode("utf-8")
        # ``a-model`` must appear before ``z-model``.
        assert text.index('"a-model"') < text.index('"z-model"')

    def test_render_ends_with_newline(self, sync_module) -> None:
        sample = {"m": {"litellm_provider": "openai"}}
        assert sync_module.render_json(sample).endswith(b"\n")

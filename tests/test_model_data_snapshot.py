"""Tests for the bundled models.dev snapshot and its sync script helpers."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = REPO_ROOT / "src" / "sake" / "provider" / "model_data" / "models_dev.json"
SOURCE_MD = REPO_ROOT / "src" / "sake" / "provider" / "model_data" / "SOURCE.md"
SCRIPT = REPO_ROOT / "scripts" / "sync_model_registry.py"

KEEP_FIELDS = {
    "context",
    "output",
    "efforts",
    "vision",
    "provider_kind",
    "supports_function_calling",
    "supports_response_schema",
    "supports_reasoning",
    "supports_prompt_caching",
    "input_cost_per_token",
    "output_cost_per_token",
    "cache_read_input_token_cost",
}


def _load_script_module():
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
    def test_file_exists_and_parses(self) -> None:
        assert SNAPSHOT.is_file()
        data = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
        assert isinstance(data, dict)

    def test_size_under_cap(self, sync_module) -> None:
        assert SNAPSHOT.stat().st_size < sync_module.MAX_OUTPUT_BYTES

    def test_entry_count_reasonable(self, snapshot: dict[str, object]) -> None:
        assert len(snapshot) >= 400

    def test_only_kept_fields_present(
        self, snapshot: dict[str, dict[str, object]]
    ) -> None:
        for model_id, entry in snapshot.items():
            extras = set(entry) - KEEP_FIELDS
            assert not extras, f"{model_id}: unexpected fields {extras}"

    def test_provider_allowlist_enforced(
        self, snapshot: dict[str, dict[str, object]], sync_module
    ) -> None:
        allowed = set(sync_module.BARE_PROVIDERS) | set(sync_module.GATEWAY_PROVIDERS)
        for model_id, entry in snapshot.items():
            assert entry.get("provider_kind") in allowed, model_id

    def test_first_party_and_gateway_raw_ids(
        self, snapshot: dict[str, dict[str, object]]
    ) -> None:
        assert "claude-opus-4-8" in snapshot
        assert "gemini-2.5-pro" in snapshot
        # Gateway entries are keyed by the raw id the caller passes:
        # OpenRouter's own "openai/gpt-4o" and Groq's bare id.
        assert snapshot["openai/gpt-4o"]["provider_kind"] == "openrouter"
        assert snapshot["llama-3.3-70b-versatile"]["provider_kind"] == "groq"
        assert "openrouter/openai/gpt-4o" not in snapshot
        assert "groq/llama-3.3-70b-versatile" not in snapshot

    def test_only_tool_calling_chat_models_kept(
        self, snapshot: dict[str, dict[str, object]]
    ) -> None:
        for model_id, entry in snapshot.items():
            assert entry.get("supports_function_calling") is True, model_id

    def test_gpt_4o_mini_shape(self, snapshot: dict[str, dict[str, object]]) -> None:
        entry = snapshot["gpt-4o-mini"]
        assert entry.get("context") == 128_000
        assert entry.get("output") == 16_384
        assert entry.get("provider_kind") == "openai"
        assert entry.get("supports_function_calling") is True
        assert entry.get("vision") is True
        assert entry.get("input_cost_per_token") == pytest.approx(1.5e-07)

    def test_efforts_and_cost_conversion(
        self, snapshot: dict[str, dict[str, object]]
    ) -> None:
        opus = snapshot["claude-opus-4-6"]
        assert opus.get("efforts") == ["low", "medium", "high", "max"]
        assert opus.get("input_cost_per_token") == pytest.approx(5e-06)
        assert opus.get("cache_read_input_token_cost") == pytest.approx(5e-07)
        assert opus.get("supports_prompt_caching") is True
        assert "efforts" not in snapshot["gemini-2.5-pro"]


class TestSourceMd:
    def test_source_md_exists(self) -> None:
        assert SOURCE_MD.is_file()

    def test_records_upstream_url_and_license(self) -> None:
        text = SOURCE_MD.read_text(encoding="utf-8")
        assert "models.dev/api.json" in text
        assert "MIT" in text
        assert "Captured:" in text


class TestFilterModelsDevEntries:
    def test_gateway_raw_keying_and_tool_call_filter(self, sync_module) -> None:
        raw = {
            "anthropic": {
                "models": {
                    "claude-x": {
                        "limit": {"context": 100, "output": 10},
                        "tool_call": True,
                        "structured_output": False,
                        "reasoning": True,
                        "modalities": {"input": ["text", "image"]},
                        "cost": {"input": 1.5, "output": 7.5, "cache_read": 0.3},
                        "reasoning_options": [
                            {"type": "toggle"},
                            {"type": "effort", "values": ["low", "high"]},
                        ],
                    }
                }
            },
            "groq": {
                "models": {
                    "llama-y": {
                        "limit": {"context": 200, "output": 20},
                        "tool_call": False,
                        "reasoning": False,
                        "modalities": {"input": ["text"]},
                        "cost": {"input": 0.59},
                        "reasoning_options": [{"type": "budget_tokens", "min": 0}],
                    }
                }
            },
        }
        out = sync_module.filter_models_dev_entries(raw)
        assert set(out) == {"claude-x"}
        claude = out["claude-x"]
        assert claude["provider_kind"] == "anthropic"
        assert claude["context"] == 100
        assert claude["supports_function_calling"] is True
        assert claude["supports_response_schema"] is False
        assert claude["supports_reasoning"] is True
        assert claude["supports_prompt_caching"] is True
        assert claude["input_cost_per_token"] == pytest.approx(1.5e-06)
        assert claude["cache_read_input_token_cost"] == pytest.approx(3e-07)
        assert claude["vision"] is True
        assert claude["efforts"] == ["low", "high"]
        # The groq entry above has tool_call False, so it is filtered out
        # (embeddings/TTS/image-style entries never reach the snapshot).

    def test_gateway_keyed_by_raw_id_first_party_wins(self, sync_module) -> None:
        raw = {
            "anthropic": {
                "models": {
                    "shared": {"limit": {"context": 100}, "tool_call": True},
                }
            },
            "openrouter": {
                "models": {
                    "shared": {"limit": {"context": 999}, "tool_call": True},
                    "vendor/only-gateway": {
                        "limit": {"context": 50},
                        "tool_call": True,
                    },
                    "no-tools": {"limit": {"context": 10}, "tool_call": False},
                }
            },
            "groq": {"models": {"llama-y": {"tool_call": True}}},
        }
        out = sync_module.filter_models_dev_entries(raw)
        assert out["shared"]["provider_kind"] == "anthropic"
        assert out["shared"]["context"] == 100
        assert out["vendor/only-gateway"]["provider_kind"] == "openrouter"
        assert out["llama-y"]["provider_kind"] == "groq"
        assert "no-tools" not in out

    def test_skips_missing_providers_and_broken_entries(self, sync_module) -> None:
        out = sync_module.filter_models_dev_entries(
            {
                "anthropic": {
                    "models": {
                        "ok": {"limit": {"context": 1}, "tool_call": True},
                        "bad": "x",
                        "no-tool-flag": {"limit": {"context": 1}},
                    }
                },
                "openai": {"models": "nope"},
            }
        )
        assert list(out) == ["ok"]


class TestRenderDeterminism:
    def test_render_is_deterministic_and_compact(self, sync_module) -> None:
        sample = {
            "z-model": {"provider_kind": "openai", "context": 1},
            "a-model": {"provider_kind": "openai", "context": 2},
        }
        first = sync_module.render_models_dev_json(sample)
        second = sync_module.render_models_dev_json(sample)
        assert first == second
        text = first.decode("utf-8")
        assert text.index('"a-model"') < text.index('"z-model"')
        assert text.endswith("\n")
        assert ": " not in text

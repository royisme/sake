"""Tests for the layered model registry: models.dev data + overrides + aliases."""

from __future__ import annotations

import json
import logging
from unittest.mock import patch

from sake.provider import models_dev
from sake.provider.model_registry import (
    _OVERRIDES,
    UNKNOWN,
    ModelInfo,
    _load_models_dev,
    _merge,
    _models_dev_to_model_info,
    clamp_reasoning,
    known_model_ids,
    lookup,
    resolve_alias,
)


class TestLayeredLookup:
    def test_data_only_model(self) -> None:
        data = _load_models_dev()
        data_only = next(mid for mid in data if mid not in _OVERRIDES)
        info = lookup(data_only)
        assert info is not UNKNOWN
        assert (
            info.context_window is not None
            or info.supports_function_calling
            or info.input_cost_per_token is not None
        )

    def test_bare_values_flow_through(self) -> None:
        data = _load_models_dev()
        assert "gpt-4o" in data, "drift: gpt-4o dropped from upstream"
        info = lookup("gpt-4o")
        assert info.max_tokens == 16_384
        assert info.supports_function_calling is True
        assert info.provider_kind == "openai"

    def test_gateway_raw_ids(self) -> None:
        # Callers pass the raw configured id: OpenRouter models arrive as
        # "openai/gpt-4o", Groq models as bare ids.
        info = lookup("openai/gpt-4o")
        assert info.context_window == 128_000
        assert info.max_tokens == 16_384
        assert info.provider_kind == "openrouter"
        assert lookup("llama-3.3-70b-versatile").provider_kind == "groq"
        assert lookup("openrouter/openai/gpt-4o") is UNKNOWN

    def test_override_provider_label_preserves_models_dev_data(self) -> None:
        info = lookup("glm-4.6")
        assert info.provider_label == "zai"
        assert info.context_window == 202_752

    def test_models_dev_bare_ids(self) -> None:
        opus = lookup("claude-opus-5-5")
        assert opus.context_window == 1_000_000
        assert opus.max_tokens == 128_000
        assert opus.reasoning_efforts == ("low", "medium", "high", "xhigh", "max")
        assert lookup("claude-opus-4-8").context_window == 1_000_000
        assert lookup("claude-opus-4-8").max_tokens == 128_000
        assert lookup("gemini-2.5-pro").context_window == 1_048_576
        assert lookup("gemini-2.5-pro").max_tokens == 65_536
        glm = lookup("glm-5.1")
        assert glm.context_window == 202_752
        assert glm.max_tokens == 131_072
        assert glm.provider_label == "zai"
        assert "claude-opus-5-5" in known_model_ids()
        assert "glm-5.1" in known_model_ids()

    def test_unknown_model(self) -> None:
        assert lookup("totally-fake-model") is UNKNOWN
        assert lookup(None) is UNKNOWN
        assert lookup("") is UNKNOWN


class TestMerge:
    def test_merge_keeps_base_when_over_default(self) -> None:
        base = ModelInfo(context_window=128_000, max_tokens=16_384)
        out = _merge(base, ModelInfo())
        assert out == base

    def test_merge_takes_override_field(self) -> None:
        base = ModelInfo(context_window=128_000, max_tokens=16_384)
        over = ModelInfo(max_tokens=16_000)
        out = _merge(base, over)
        assert out.context_window == 128_000
        assert out.max_tokens == 16_000

    def test_merge_does_not_clobber_with_none(self) -> None:
        base = ModelInfo(context_window=128_000, supports_function_calling=True)
        over = ModelInfo(provider_label="zai")
        out = _merge(base, over)
        assert out.context_window == 128_000
        assert out.supports_function_calling is True
        assert out.provider_label == "zai"

    def test_merge_explicit_false_turns_capability_off(self) -> None:
        base = ModelInfo(supports_function_calling=True, supports_vision=True)
        out = _merge(base, ModelInfo(supports_vision=False))
        assert out.supports_vision is False
        assert out.supports_function_calling is True

    def test_merge_explicit_none_turns_limit_off(self) -> None:
        base = ModelInfo(max_tokens=16_384, context_window=128_000)
        out = _merge(base, ModelInfo(max_tokens=None))
        assert out.max_tokens is None
        assert out.context_window == 128_000


class TestOverrideCanDisableDataFacts:
    def test_override_sets_supports_false_over_data(self, monkeypatch) -> None:
        from sake.provider import model_registry

        assert _load_models_dev()["gpt-4o"].supports_function_calling is True
        monkeypatch.setitem(
            model_registry._OVERRIDES,
            "gpt-4o",
            ModelInfo(supports_function_calling=False),
        )
        assert lookup("gpt-4o").supports_function_calling is False

    def test_override_sets_max_tokens_none_over_data(self, monkeypatch) -> None:
        from sake.provider import model_registry

        assert _load_models_dev()["gpt-4o"].max_tokens is not None
        monkeypatch.setitem(
            model_registry._OVERRIDES, "gpt-4o", ModelInfo(max_tokens=None)
        )
        assert lookup("gpt-4o").max_tokens is None


class _FakeJoinpath:
    def __init__(self, text: str) -> None:
        self._text = text

    def read_text(self, *_args, **_kwargs) -> str:
        return self._text


class _FakeFiles:
    def __init__(self, text: str) -> None:
        self._text = text

    def joinpath(self, _name: str) -> _FakeJoinpath:
        return _FakeJoinpath(self._text)


class TestModelsDevLoaderFailSoft:
    def setup_method(self) -> None:
        models_dev.clear_models_dev_cache()

    def teardown_method(self) -> None:
        models_dev.clear_models_dev_cache()

    def test_missing_file(self, caplog) -> None:
        with patch.object(
            models_dev.resources,
            "files",
            side_effect=FileNotFoundError("no such file"),
        ):
            caplog.set_level(logging.WARNING)
            assert models_dev.load_models_dev() == {}
        assert any("not found" in r.message for r in caplog.records)

    def test_malformed_json(self, caplog) -> None:
        with patch.object(
            models_dev.resources, "files", return_value=_FakeFiles("not json {")
        ):
            caplog.set_level(logging.WARNING)
            assert models_dev.load_models_dev() == {}
        assert any("malformed" in r.message for r in caplog.records)

    def test_non_dict_root(self, caplog) -> None:
        with patch.object(
            models_dev.resources,
            "files",
            return_value=_FakeFiles(json.dumps([1, 2, 3])),
        ):
            caplog.set_level(logging.WARNING)
            assert models_dev.load_models_dev() == {}

    def test_skips_malformed_entries_keeps_others(self) -> None:
        payload = json.dumps(
            {
                "good": {
                    "provider_kind": "openai",
                    "context": 128_000,
                    "supports_function_calling": True,
                },
                "broken-string-entry": "not a dict",
                "another-good": {"provider_kind": "anthropic", "context": 200_000},
            }
        )
        with patch.object(
            models_dev.resources, "files", return_value=_FakeFiles(payload)
        ):
            data = models_dev.load_models_dev()

        assert "good" in data
        assert "another-good" in data
        assert "broken-string-entry" not in data


class TestModelsDevEntryToModelInfo:
    def test_drops_unknown_fields(self) -> None:
        info = _models_dev_to_model_info(
            {"context": 128_000, "irrelevant_field": "ignored"}
        )
        assert info is not None
        assert info.context_window == 128_000

    def test_returns_none_when_no_kept_fields(self) -> None:
        assert _models_dev_to_model_info({"irrelevant_field": "ignored"}) is None
        assert _models_dev_to_model_info({}) is None

    def test_field_type_guards(self) -> None:
        info = _models_dev_to_model_info(
            {"context": "huge", "provider_kind": "openai", "vision": "yes"}
        )
        assert info is not None
        assert info.context_window is None
        assert info.provider_kind == "openai"
        assert "supports_vision" not in info._explicit

    def test_maps_capabilities_and_costs(self) -> None:
        info = _models_dev_to_model_info(
            {
                "context": 100_000,
                "output": 4096,
                "provider_kind": "anthropic",
                "supports_function_calling": True,
                "supports_response_schema": False,
                "supports_reasoning": True,
                "supports_prompt_caching": True,
                "input_cost_per_token": 5e-06,
                "cache_read_input_token_cost": 5e-07,
                "vision": True,
                "efforts": ["low", "high"],
            }
        )
        assert info is not None
        assert info.max_tokens == 4096
        assert info.supports_response_schema is False
        assert info.supports_reasoning is True
        assert info.supports_prompt_caching is True
        assert info.input_cost_per_token == 5e-06
        assert info.cache_read_input_token_cost == 5e-07
        assert info.supports_vision is True
        assert info.reasoning_efforts == ("low", "high")


class TestKnownModelIds:
    def test_includes_overrides(self) -> None:
        ids = known_model_ids()
        for mid in ("claude-opus-4-8", "gpt-4o", "gemini-2.5-flash", "glm-5.1"):
            assert mid in ids

    def test_includes_data_ids(self) -> None:
        ids = known_model_ids()
        assert "deepseek-v4-pro" in ids
        assert "grok-4.7" in ids
        assert "openai/gpt-4o" in ids
        assert "openrouter/openai/gpt-4o" not in ids

    def test_sorted_no_duplicates(self) -> None:
        ids = known_model_ids()
        assert ids == sorted(ids)
        assert len(ids) == len(set(ids))


class TestAliases:
    def test_alias_round_trips_through_lookup(self) -> None:
        concrete = resolve_alias("opus")
        assert concrete == "claude-opus-4-8"
        info = lookup(concrete)
        assert info.context_window == 1_000_000

    def test_alias_passthrough(self) -> None:
        assert resolve_alias("nope") == "nope"
        assert resolve_alias("gpt-4o") == "gpt-4o"


class TestRegressionLock:
    def test_existing_curated_models_keep_values(self) -> None:
        expected = {
            "gpt-4o": (128_000, 16_384),
            "gpt-4o-mini": (128_000, 16_384),
            "gpt-5.5": (1_050_000, 128_000),
            "claude-opus-4-8": (1_000_000, 128_000),
            "gemini-2.5-flash": (1_048_576, 65_536),
            "gemini-2.5-pro": (1_048_576, 65_536),
            "glm-4.6": (202_752, 131_072),
            "glm-5": (202_752, 131_072),
            "glm-5.1": (202_752, 131_072),
        }
        for mid, (cw, mt) in expected.items():
            info = lookup(mid)
            assert info.context_window == cw, f"{mid} context_window drift"
            assert info.max_tokens == mt, f"{mid} max_tokens drift"

    def test_glm_provider_label_preserved(self) -> None:
        for mid in ("glm-4.6", "glm-5", "glm-5.1"):
            assert lookup(mid).provider_label == "zai"


class TestClampReasoning:
    def test_supported_level_passes_through(self) -> None:
        assert clamp_reasoning("claude-opus-5-5", "xhigh") == "xhigh"
        assert clamp_reasoning("claude-opus-4-6", "max") == "max"

    def test_unsupported_level_clamps_to_highest_below(self) -> None:
        assert clamp_reasoning("claude-opus-4-6", "xhigh") == "high"
        assert clamp_reasoning("gemini-3.1-pro-preview", "max") == "high"

    def test_level_below_all_supported_clamps_to_lowest(self) -> None:
        assert clamp_reasoning("claude-opus-4-6", "minimal") == "low"

    def test_unknown_model_passes_through(self) -> None:
        assert clamp_reasoning("totally-fake-model", "max") == "max"


def test_default_reasoning_is_low_for_reasoning_models_only() -> None:
    from sake.provider.model_registry import default_reasoning
    from sake.provider.types import ReasoningLevel

    assert default_reasoning("claude-opus-5-5") is ReasoningLevel.LOW
    assert default_reasoning("totally-fake-model") is ReasoningLevel.NONE
    assert default_reasoning(None) is ReasoningLevel.NONE

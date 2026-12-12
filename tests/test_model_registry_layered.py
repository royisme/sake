"""Tests for the R3 layered model registry: snapshot + overrides + aliases.

Covers:
- Layered lookup: snapshot data merged with override's non-default fields.
- Override precedence (provider_label='zai' on glm-* preserves snapshot).
- Snapshot-only model (gpt-4o-mini): hits snapshot, falls through.
- Override-only model (sake-private bare ids): no snapshot row, override
  carries everything.
- Unknown model: UNKNOWN, no exceptions.
- Fail-soft loader: missing file / malformed JSON / non-dict root → empty.
- ``known_model_ids()`` union of snapshot + overrides, sorted, no dupes.
- ``resolve_alias`` round-trip + alias + lookup.
- Drift sanity: every override key with a snapshot peer keeps its
  curated values (the regression lock R4 will lean on).
"""

from __future__ import annotations

import json
import logging
from unittest.mock import patch

from sake.provider import model_registry
from sake.provider.model_registry import (
    _OVERRIDES,
    UNKNOWN,
    ModelInfo,
    _entry_to_model_info,
    _load_snapshot,
    _merge,
    known_model_ids,
    lookup,
    resolve_alias,
)


class TestLayeredLookup:
    def test_snapshot_only_model(self) -> None:
        # gpt-5 is in both snapshot and overrides; pick a snapshot-only
        # model that we definitely don't override (the snapshot
        # carries ~430 ids, overrides only ~10).
        snap = _load_snapshot()
        snap_only = next(mid for mid in snap if mid not in _OVERRIDES)
        info = lookup(snap_only)
        assert info is not UNKNOWN
        # At minimum the snapshot must carry context_window or capabilities;
        # we don't assert exact values (upstream changes), just non-default.
        assert (
            info.context_window is not None
            or info.supports_function_calling
            or info.input_cost_per_token is not None
        )

    def test_override_only_model(self) -> None:
        # gemini-2.5-flash is a sake bare id; LiteLLM ships the
        # provider-prefixed ``gemini/gemini-2.5-flash`` instead, so the
        # bare id has no snapshot peer and the override carries the
        # whole record.
        snap = _load_snapshot()
        assert "gemini-2.5-flash" not in snap
        info = lookup("gemini-2.5-flash")
        assert info.context_window == 1_000_000
        assert info.max_tokens == 16_000

    def test_override_layers_over_snapshot(self) -> None:
        # gpt-4o is in the snapshot AND has an override that pins
        # max_tokens=16_000 (vs snapshot's 16_384). The override wins on
        # max_tokens; capability bits flow through from the snapshot.
        snap = _load_snapshot()
        assert "gpt-4o" in snap, "drift: gpt-4o dropped from upstream"
        info = lookup("gpt-4o")
        assert info.max_tokens == 16_000  # override wins
        # supports_function_calling is True in the snapshot but False in
        # the override (default) — the override is "default" here, so
        # snapshot wins.
        assert info.supports_function_calling is True

    def test_override_provider_label_preserves_snapshot_data(self) -> None:
        # glm-4.6 has an override with provider_label="zai" only; the
        # rest of the snapshot data (if present) must flow through.
        info = lookup("glm-4.6")
        assert info.provider_label == "zai"
        # context_window is set by the override (128_000); merge picks
        # the override since it's non-default.
        assert info.context_window == 128_000

    def test_unknown_model(self) -> None:
        assert lookup("totally-fake-model") is UNKNOWN
        assert lookup(None) is UNKNOWN
        assert lookup("") is UNKNOWN


class TestMerge:
    def test_merge_keeps_base_when_over_default(self) -> None:
        base = ModelInfo(context_window=128_000, max_tokens=16_384)
        out = _merge(base, ModelInfo())  # all defaults → no overrides
        assert out == base

    def test_merge_takes_override_field(self) -> None:
        base = ModelInfo(context_window=128_000, max_tokens=16_384)
        over = ModelInfo(max_tokens=16_000)  # override max_tokens only
        out = _merge(base, over)
        assert out.context_window == 128_000  # base preserved
        assert out.max_tokens == 16_000  # override won

    def test_merge_does_not_clobber_with_none(self) -> None:
        # An override that *omits* a field (default None) must NOT
        # overwrite the base's non-None value with None.
        base = ModelInfo(context_window=128_000, supports_function_calling=True)
        over = ModelInfo(provider_label="zai")  # other fields default
        out = _merge(base, over)
        assert out.context_window == 128_000
        assert out.supports_function_calling is True
        assert out.provider_label == "zai"

    def test_merge_explicit_false_turns_capability_off(self) -> None:
        # Passing the field default explicitly is still an override: it must
        # be able to turn a snapshot capability off.
        base = ModelInfo(supports_function_calling=True, supports_vision=True)
        out = _merge(base, ModelInfo(supports_vision=False))
        assert out.supports_vision is False
        assert out.supports_function_calling is True  # omitted → inherited

    def test_merge_explicit_none_turns_limit_off(self) -> None:
        base = ModelInfo(max_tokens=16_384, context_window=128_000)
        out = _merge(base, ModelInfo(max_tokens=None))
        assert out.max_tokens is None
        assert out.context_window == 128_000


class TestOverrideCanDisableSnapshotFacts:
    """The override layer must be able to turn a snapshot value off."""

    def test_override_sets_supports_false_over_snapshot(self, monkeypatch) -> None:
        assert _load_snapshot()["gpt-4o"].supports_function_calling is True
        monkeypatch.setitem(
            model_registry._OVERRIDES,
            "gpt-4o",
            ModelInfo(supports_function_calling=False),
        )
        assert lookup("gpt-4o").supports_function_calling is False

    def test_override_sets_max_tokens_none_over_snapshot(self, monkeypatch) -> None:
        assert _load_snapshot()["gpt-4o"].max_tokens is not None
        monkeypatch.setitem(
            model_registry._OVERRIDES, "gpt-4o", ModelInfo(max_tokens=None)
        )
        assert lookup("gpt-4o").max_tokens is None


class TestSnapshotLoaderFailSoft:
    def setup_method(self) -> None:
        # The loader is @cache'd; clear before each test so monkeypatched
        # behaviour actually takes effect.
        _load_snapshot.cache_clear()

    def teardown_method(self) -> None:
        _load_snapshot.cache_clear()

    def test_missing_file(self, caplog) -> None:
        with patch.object(
            model_registry.resources,
            "files",
            side_effect=FileNotFoundError("no such file"),
        ):
            caplog.set_level(logging.WARNING)
            assert _load_snapshot() == {}
        assert any("snapshot not found" in r.message for r in caplog.records)

    def test_malformed_json(self, caplog) -> None:
        # Patch the read_text path to return invalid JSON.
        class _Joinpath:
            def read_text(self, *_args, **_kwargs) -> str:
                return "not json {"

        class _Files:
            def joinpath(self, _name: str) -> _Joinpath:
                return _Joinpath()

        with patch.object(model_registry.resources, "files", return_value=_Files()):
            caplog.set_level(logging.WARNING)
            assert _load_snapshot() == {}
        assert any("malformed" in r.message for r in caplog.records)

    def test_non_dict_root(self, caplog) -> None:
        class _Joinpath:
            def read_text(self, *_args, **_kwargs) -> str:
                return json.dumps([1, 2, 3])

        class _Files:
            def joinpath(self, _name: str) -> _Joinpath:
                return _Joinpath()

        with patch.object(model_registry.resources, "files", return_value=_Files()):
            caplog.set_level(logging.WARNING)
            assert _load_snapshot() == {}

    def test_skips_malformed_entries_keeps_others(self) -> None:
        class _Joinpath:
            def read_text(self, *_args, **_kwargs) -> str:
                return json.dumps(
                    {
                        "good": {
                            "litellm_provider": "openai",
                            "max_input_tokens": 128_000,
                            "supports_function_calling": True,
                        },
                        "broken-string-entry": "not a dict",
                        "broken-bad-types": {
                            "litellm_provider": 42,  # wrong type
                            "max_input_tokens": "huge",  # wrong type
                        },
                        "another-good": {
                            "litellm_provider": "anthropic",
                            "max_input_tokens": 200_000,
                        },
                    }
                )

        class _Files:
            def joinpath(self, _name: str) -> _Joinpath:
                return _Joinpath()

        with patch.object(model_registry.resources, "files", return_value=_Files()):
            snap = _load_snapshot()

        assert "good" in snap
        assert "another-good" in snap
        assert snap["good"].context_window == 128_000
        assert snap["good"].supports_function_calling is True
        # "broken-bad-types" produces an entry with no usable fields
        # (both rejected) → returns None and is skipped.
        assert "broken-bad-types" not in snap
        assert "broken-string-entry" not in snap


class TestEntryToModelInfo:
    def test_drops_unknown_fields(self) -> None:
        info = _entry_to_model_info(
            {
                "max_input_tokens": 128_000,
                "irrelevant_field": "ignored",
                "supported_regions": ["us-west-2"],
            }
        )
        assert info is not None
        assert info.context_window == 128_000

    def test_returns_none_when_no_kept_fields(self) -> None:
        assert _entry_to_model_info({"irrelevant_field": "ignored"}) is None
        assert _entry_to_model_info({}) is None

    def test_field_type_guards(self) -> None:
        # Wrong type for context_window → field skipped, not crash.
        info = _entry_to_model_info(
            {"max_input_tokens": "huge", "litellm_provider": "openai"}
        )
        assert info is not None
        assert info.context_window is None  # rejected
        assert info.provider_kind == "openai"  # accepted


class TestKnownModelIds:
    def test_includes_overrides(self) -> None:
        ids = known_model_ids()
        for mid in ("claude-opus-4-8", "gpt-4o", "gemini-2.5-flash", "glm-5.1"):
            assert mid in ids

    def test_includes_snapshot_ids(self) -> None:
        ids = known_model_ids()
        # Pick a snapshot-only id we know LiteLLM ships.
        assert "deepseek-chat" in ids

    def test_sorted_no_duplicates(self) -> None:
        ids = known_model_ids()
        assert ids == sorted(ids)
        assert len(ids) == len(set(ids))


class TestAliases:
    def test_alias_round_trips_through_lookup(self) -> None:
        concrete = resolve_alias("opus")
        assert concrete == "claude-opus-4-8"
        info = lookup(concrete)
        assert info.context_window == 200_000

    def test_alias_passthrough(self) -> None:
        assert resolve_alias("nope") == "nope"
        assert resolve_alias("gpt-4o") == "gpt-4o"


class TestRegressionLock:
    """Existing values for the 11 hand-curated ids must not drift after R3.

    R4 will rely on this contract when it migrates the 5 consumers.
    """

    def test_existing_curated_models_keep_values(self) -> None:
        expected = {
            "gpt-4o": (128_000, 16_000),
            "gpt-4o-mini": (128_000, 16_000),
            "gpt-5": (400_000, 32_000),
            "claude-opus-4-8": (200_000, 16_000),
            "claude-sonnet-4-8": (200_000, 16_000),
            "gemini-2.5-flash": (1_000_000, 16_000),
            "gemini-2.5-pro": (2_000_000, 16_000),
            "glm-4.6": (128_000, None),
            "glm-5": (128_000, None),
            "glm-5.1": (128_000, None),
        }
        for mid, (cw, mt) in expected.items():
            info = lookup(mid)
            assert info.context_window == cw, f"{mid} context_window drift"
            assert info.max_tokens == mt, f"{mid} max_tokens drift"

    def test_glm_provider_label_preserved(self) -> None:
        for mid in ("glm-4.6", "glm-5", "glm-5.1"):
            assert lookup(mid).provider_label == "zai"

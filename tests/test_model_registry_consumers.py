"""R4 — model_registry consumer regression lock.

Locks the contract every consumer site relies on: for the 11 hand-curated
models, ``lookup`` returns the same ``(context_window, max_tokens,
default_reasoning)`` triple it did before R3. Also exercises R4's
statusbar-side enhancement: a snapshot-only model with a known
``provider_kind`` now renders with a label even without a manual
override.

Consumer call sites (verified by ``grep model_registry``):
- src/sake/agent/harness/session.py:272 — default_reasoning
- src/sake/agent/harness/session.py:279 — max_tokens
- src/sake/agent/harness/session.py:511 — context_window (compaction)
- src/sake/agent/harness/session.py:647 — context_window (status)
- src/sake/agent/harness/session.py:996, 1000 — sub-agent dispatch defaults
- src/sake/agent/harness/session.py:1022, 1024 — sub-agent alias resolve
- src/sake/app/commands/router.py:133 — known_model_ids() (R3, _MODELS removed)
- src/sake/app/commands/router.py:323 — context window for /model panel
- src/sake/app/tui/statusbar.py:26 — lookup + provider_label
"""

from __future__ import annotations

import pytest

from sake.provider.model_registry import lookup, provider_label

# Triples consumers depend on. (context_window, max_tokens, default_reasoning)
# This is the byte-for-byte contract R3's TestRegressionLock asserts; this
# test re-asserts it from the consumer's perspective so a future refactor
# of either consumer or the merge logic surfaces the breakage immediately.
_CURATED = {
    "gpt-4o": (128_000, 16_000, None),
    "gpt-4o-mini": (128_000, 16_000, None),
    "gpt-5": (400_000, 32_000, None),
    "claude-opus-4-8": (200_000, 16_000, None),
    "claude-sonnet-4-8": (200_000, 16_000, None),
    "gemini-2.5-flash": (1_000_000, 16_000, None),
    "gemini-2.5-pro": (2_000_000, 16_000, None),
    "glm-4.6": (128_000, None, None),
    "glm-5": (128_000, None, None),
    "glm-5.1": (128_000, None, None),
}


class TestSessionConsumerTriples:
    """Locks the (context, max_tokens, reasoning) reads in session.py."""

    @pytest.mark.parametrize("model_id,triple", list(_CURATED.items()))
    def test_curated_models_byte_for_byte(
        self, model_id: str, triple: tuple[int | None, int | None, object]
    ) -> None:
        info = lookup(model_id)
        cw, mt, dr = triple
        assert info.context_window == cw, f"{model_id} context_window drift"
        assert info.max_tokens == mt, f"{model_id} max_tokens drift"
        assert info.default_reasoning == dr, f"{model_id} default_reasoning drift"


class TestRouterContextView:
    """``/model`` panel reads ``context_window`` via the same lookup."""

    def test_known_model_ids_includes_curated(self) -> None:
        from sake.provider.model_registry import known_model_ids

        ids = known_model_ids()
        for model_id in _CURATED:
            assert model_id in ids, f"{model_id} missing from /model fallback list"

    def test_known_model_ids_includes_snapshot_entries(self) -> None:
        from sake.provider.model_registry import known_model_ids

        ids = known_model_ids()
        # Sanity that the snapshot half of the union is present too.
        assert "deepseek-chat" in ids
        assert "xai/grok-2" in ids


class TestStatusbarLabelChain:
    """The R4 second-tier label fallback: snapshot.provider_kind →
    _PROVIDER_LABELS without needing a manual override.

    Tests the ``build_status_data`` resolution directly via lookup +
    provider_label rather than spinning up a full AgentSession.
    """

    def test_glm_keeps_zai_brand_label(self) -> None:
        # glm-4.6 has an explicit override provider_label="zai" — the
        # statusbar's first-tier fallback wins, no change from before R4.
        info = lookup("glm-4.6")
        assert info.provider_label == "zai"

    def test_xai_model_falls_back_to_provider_kind_label(self) -> None:
        # xai/grok-2 has no override; the snapshot's provider_kind="xai"
        # now resolves through _PROVIDER_LABELS → "xai", giving the
        # statusbar a label it didn't have before R4.
        info = lookup("xai/grok-2")
        assert info.provider_label is None  # no manual override
        assert info.provider_kind == "xai"
        assert provider_label(info.provider_kind) == "xai"

    def test_deepseek_chat_falls_back_to_provider_kind(self) -> None:
        info = lookup("deepseek-chat")
        assert info.provider_label is None
        assert info.provider_kind == "deepseek"
        assert provider_label(info.provider_kind) == "deepseek"

    def test_unknown_model_yields_no_label(self) -> None:
        info = lookup("totally-fake-model")
        # Both tiers must come up empty for a model not in any layer.
        assert info.provider_label is None
        assert info.provider_kind is None
        assert provider_label(info.provider_kind) is None


class TestStatusbarBuildIntegration:
    """Smoke test that ``build_status_data`` actually wires the new
    fallback through, not just the lookup. Uses a minimal stand-in for
    AgentSession to avoid spinning up the full app stack."""

    def test_xai_snapshot_provider_kind_lights_up_statusbar_label(self) -> None:
        from pathlib import Path
        from types import SimpleNamespace

        from sake.app.tui.statusbar import build_status_data

        # Minimal stand-in: enough surface for build_status_data only.
        tape = SimpleNamespace(entries=[])
        meta = SimpleNamespace(cwd=Path.cwd(), id="t-1")
        record = SimpleNamespace(meta=meta, tape=tape)
        runtime = SimpleNamespace(
            record=record,
            model="xai/grok-2",
            profile="default",
            provider=None,  # no provider client → forces label via registry only
            estimate_context_tokens=lambda: 0,
        )

        data = build_status_data(runtime)  # type: ignore[arg-type]
        # The statusbar would render "(xai) xai/grok-2" — the label
        # comes from the snapshot's provider_kind, no manual wiring.
        assert data.provider_label == "xai"
        assert data.model == "xai/grok-2"

    def test_glm_override_label_still_wins(self) -> None:
        from pathlib import Path
        from types import SimpleNamespace

        from sake.app.tui.statusbar import build_status_data

        tape = SimpleNamespace(entries=[])
        meta = SimpleNamespace(cwd=Path.cwd(), id="t-1")
        record = SimpleNamespace(meta=meta, tape=tape)
        runtime = SimpleNamespace(
            record=record,
            model="glm-4.6",
            profile="default",
            provider=None,
            estimate_context_tokens=lambda: 0,
        )

        data = build_status_data(runtime)  # type: ignore[arg-type]
        assert data.provider_label == "zai"


class TestProviderClientLabelFallback:
    """Third-tier fallback: when override AND snapshot are absent, the
    provider client's METADATA.name resolves through provider_label.
    """

    def test_unknown_model_uses_client_label(self) -> None:
        from pathlib import Path
        from types import SimpleNamespace

        from sake.app.tui.statusbar import build_status_data

        tape = SimpleNamespace(entries=[])
        meta = SimpleNamespace(cwd=Path.cwd(), id="t-1")
        record = SimpleNamespace(meta=meta, tape=tape)
        provider = SimpleNamespace(METADATA=SimpleNamespace(name="openai"))
        runtime = SimpleNamespace(
            record=record,
            model="some-unsynced-model-id",
            profile="default",
            provider=provider,
            estimate_context_tokens=lambda: 0,
        )

        data = build_status_data(runtime)  # type: ignore[arg-type]
        # No override, no snapshot row → fall through to the client.
        assert data.provider_label == "openai"

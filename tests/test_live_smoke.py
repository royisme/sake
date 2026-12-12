"""Gated live smoke tests — real LLM round-trips, skipped without credentials.

This is the Phase-A exit bar: proof that the stack reaches a real backend
rather than a mock. Two layers:

* ``test_live_completion`` — provider layer only (``create_client`` → backend).
* ``test_live_tui_turn`` — the full TUI path: type a prompt into the running
  app, drive a real turn through the runtime, assert the reply renders.

Each case skips individually when its key env-var is unset, so CI and local
no-cred runs stay green. Run with a provider key exported::

    MINIMAX_API_KEY=sk-... uv run pytest tests/test_live_smoke.py -v

The per-provider ``base_url`` / model below are non-secret *values* copied from
``~/.omp/agent/models.yml`` — config, not an import (ponytail: rung 1; see the
"use config, don't import it" rule). The API key is always read from the
environment at run time and never committed.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from sake.app.build import build_app_runtime
from sake.app.tui import SakeApp
from sake.app.tui.widgets import AssistantMessageView
from sake.provider import ProviderClient, create_client
from sake.session import FileTapeStore

# MiniMax speaks the Anthropic message protocol, so the provider is
# ``anthropic`` with MiniMax's gateway as base_url; the SDK sends the key as
# both X-Api-Key and Bearer, which the gateway accepts. base_url/model are
# non-secret config copied from the omp profile; the key comes from the env.
MINIMAX = (
    "anthropic@MiniMax-M3",
    "https://api.minimaxi.com/anthropic",
    "MINIMAX_API_KEY",
)

LIVE_PROVIDERS = [
    pytest.param(*MINIMAX, id="minimax-m3"),
]


def _live_client_or_skip(spec: str, base_url: str, key_env: str) -> ProviderClient:
    """Build a live client for the provider, or skip when the key is unset."""
    api_key = os.environ.get(key_env)
    if not api_key:
        pytest.skip(f"{key_env} not set — live smoke skipped")
    return create_client(spec, api_key=api_key, base_url=base_url)


@pytest.mark.parametrize(("spec", "base_url", "key_env"), LIVE_PROVIDERS)
async def test_live_completion(spec: str, base_url: str, key_env: str) -> None:
    """Provider layer reaches a real backend and returns non-empty content."""
    client = _live_client_or_skip(spec, base_url, key_env)
    response = await client.create_chat_completion(
        [{"role": "user", "content": "Reply with exactly the word: ok"}],
        max_tokens=128,
    )

    text = (response.choices[0].message.content or "").strip()
    assert text, f"{spec} returned empty content"


async def test_live_tui_turn(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Full TUI path: submit a prompt, drive a real turn, assert it renders.

    Exercises TUI input → runtime → provider → real backend → transcript
    render, headlessly via Textual's Pilot. Skipped without MiniMax creds.
    """
    spec, base_url, key_env = MINIMAX
    client = _live_client_or_skip(spec, base_url, key_env)

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runtime = build_app_runtime(
        tmp_path,
        store=FileTapeStore(tmp_path / "sessions"),
        provider=client,
    )
    app = SakeApp(runtime=runtime)

    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.app.submit_text("Reply with exactly the word: ok")
        await pilot.pause()
        await pilot.pause()

        views = pilot.app.query(AssistantMessageView)
        assert any(v.text.strip() for v in views), "no assistant reply rendered"

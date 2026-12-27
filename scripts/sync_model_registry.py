#!/usr/bin/env python3
"""Regenerate ``src/sake/provider/model_data/models_dev.json`` from models.dev.

Usage::

    uv run python scripts/sync_model_registry.py            # write snapshot
    uv run python scripts/sync_model_registry.py --check    # exit 1 if drift

Why this exists
---------------
models.dev publishes ``api.json`` covering provider model catalogues with
context windows, output caps, capability bits, reasoning efforts, and
pricing. Sake's :mod:`sake.provider.model_registry` consumes a *filtered,
frozen* snapshot of that file: only tool-calling chat models, keyed by
raw model id for first-party and gateway providers alike (first-party
wins a collision, since every lookup caller passes the raw id a profile
configured). Filtering at sync time keeps load time dumb (one compact
JSON, parsed once).

The script is deterministic — the output is byte-identical given the same
upstream content. It writes ``model_data/SOURCE.md`` with the source URL,
capture timestamp, entry count, and size so a reviewer can diff snapshots
cleanly.

License
-------
models.dev is MIT-licensed; the redistributed snapshot retains attribution
through ``SOURCE.md``.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import sys
import urllib.request
from pathlib import Path

MODELS_DEV_URL = "https://models.dev/api.json"

# First-party providers sake routes to directly: bare model ids.
BARE_PROVIDERS: tuple[str, ...] = (
    "anthropic",
    "openai",
    "google",
    "zai",
    "deepseek",
    "xai",
    "mistral",
    "moonshotai",
)
# Gateway providers: keyed by raw model id, unless a first-party provider
# (processed first) or an earlier gateway already claimed that id.
GATEWAY_PROVIDERS: tuple[str, ...] = (
    "openrouter",
    "groq",
    "cerebras",
    "cohere",
    "perplexity",
)

OUT_MODELS_DEV_JSON = Path("src/sake/provider/model_data/models_dev.json")
OUT_SOURCE_MD = Path("src/sake/provider/model_data/SOURCE.md")

# Hard size cap so a future upstream explosion is caught immediately.
MAX_OUTPUT_BYTES = 400_000

_COST_FIELDS = (
    ("input", "input_cost_per_token"),
    ("output", "output_cost_per_token"),
    ("cache_read", "cache_read_input_token_cost"),
)
_CAPABILITY_FIELDS = (
    ("tool_call", "supports_function_calling"),
    ("structured_output", "supports_response_schema"),
    ("reasoning", "supports_reasoning"),
)


def _fetch(url: str, *, timeout: float = 30.0) -> bytes:
    """``urlopen`` with a UA so the upstream doesn't 403 anonymous calls."""
    req = urllib.request.Request(
        url, headers={"User-Agent": "sake-model-registry-sync"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def fetch_models_dev_json() -> dict[str, object]:
    raw = _fetch(MODELS_DEV_URL)
    return json.loads(raw)


def _filter_entry(entry: dict[str, object], provider: str) -> dict[str, object]:
    kept: dict[str, object] = {"provider_kind": provider}
    limit = entry.get("limit")
    if isinstance(limit, dict):
        for key in ("context", "output"):
            value = limit.get(key)
            if isinstance(value, int) and not isinstance(value, bool):
                kept[key] = value
    for src, dst in _CAPABILITY_FIELDS:
        if isinstance(entry.get(src), bool):
            kept[dst] = entry[src]
    cost = entry.get("cost")
    if isinstance(cost, dict):
        for src, dst in _COST_FIELDS:
            value = cost.get(src)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                kept[dst] = value / 1e6
    kept["supports_prompt_caching"] = isinstance(cost, dict) and "cache_read" in cost
    modalities = entry.get("modalities")
    inputs = modalities.get("input") if isinstance(modalities, dict) else None
    kept["vision"] = isinstance(inputs, list) and "image" in inputs
    options = entry.get("reasoning_options")
    if isinstance(options, list):
        for option in options:
            if not isinstance(option, dict) or option.get("type") != "effort":
                continue
            values = option.get("values")
            if (
                isinstance(values, list)
                and values
                and all(isinstance(v, str) for v in values)
            ):
                kept["efforts"] = list(values)
            break
    return kept


def filter_models_dev_entries(raw: dict[str, object]) -> dict[str, dict[str, object]]:
    """Flatten allowlisted models.dev providers to ``ModelInfo``-shaped entries.

    Only entries with ``tool_call`` true survive (embeddings, TTS, image,
    video, and the like are not chat models sake can route to). First-party
    providers are processed first, so a gateway entry whose raw id a
    first-party provider already claimed is dropped.
    """
    out: dict[str, dict[str, object]] = {}
    for provider in BARE_PROVIDERS + GATEWAY_PROVIDERS:
        prov = raw.get(provider)
        if not isinstance(prov, dict):
            continue
        models = prov.get("models")
        if not isinstance(models, dict):
            continue
        for model_id in sorted(models):
            if model_id in out:
                continue
            entry = models[model_id]
            if not isinstance(entry, dict) or entry.get("tool_call") is not True:
                continue
            out[model_id] = _filter_entry(entry, provider)
    return out


def render_models_dev_json(filtered: dict[str, dict[str, object]]) -> bytes:
    """Compact JSON with sorted keys and a trailing newline."""
    text = json.dumps(
        filtered, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return (text + "\n").encode("utf-8")


def render_source_md(captured_at: str, entry_count: int, size_bytes: int) -> bytes:
    providers = ", ".join(BARE_PROVIDERS + GATEWAY_PROVIDERS)
    body = f"""# Model registry data — provenance

This directory holds a frozen snapshot of models.dev's model catalogue,
used by :mod:`sake.provider.model_registry` to populate context windows,
output caps, reasoning efforts, capability bits, and pricing.

## Source

- Upstream URL: <{MODELS_DEV_URL}>
- Captured: `{captured_at}`
- Filter: providers ∈ {{{providers}}} (tool-calling chat models only;
  keyed by raw model id, first-party wins collisions)
- Entries: {entry_count}
- Size: {size_bytes} bytes

## License

models.dev is **MIT** licensed. MIT permits redistribution with
attribution; this `SOURCE.md` carries the attribution. The redistributed
file is a filtered subset (allowlisted providers, context/output limits,
capability bits, reasoning efforts, per-token costs) — a derivative work,
still permitted.

## Regenerating

```bash
uv run python scripts/sync_model_registry.py
```

The script is deterministic; re-running on identical upstream content
produces a byte-identical snapshot. CI / reviewers can diff snapshots
cleanly between PRs.
"""
    return body.encode("utf-8")


def _summarise(filtered: dict[str, dict[str, object]]) -> str:
    by_provider: dict[str, int] = {}
    for entry in filtered.values():
        provider = entry.get("provider_kind")
        if isinstance(provider, str):
            by_provider[provider] = by_provider.get(provider, 0) + 1
    rows = sorted(by_provider.items(), key=lambda kv: (-kv[1], kv[0]))
    return ", ".join(f"{p}={c}" for p, c in rows)


def main(argv: list[str] | None = None) -> int:
    description = (__doc__ or "Sync model registry").splitlines()[0]
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Exit 1 if the on-disk snapshot differs from a fresh fetch.",
    )
    parser.add_argument(
        "--root",
        default=".",
        help="Repo root (default: current directory).",
    )
    args = parser.parse_args(argv)

    root = Path(args.root).resolve()
    out_json = root / OUT_MODELS_DEV_JSON
    out_source = root / OUT_SOURCE_MD

    filtered = filter_models_dev_entries(fetch_models_dev_json())
    payload = render_models_dev_json(filtered)

    if len(payload) > MAX_OUTPUT_BYTES:
        print(
            f"ERROR: snapshot size {len(payload)} exceeds cap "
            f"{MAX_OUTPUT_BYTES}. Tighten the provider allowlist.",
            file=sys.stderr,
        )
        return 2

    if args.check:
        existing = out_json.read_bytes() if out_json.exists() else b""
        if existing == payload:
            print(
                f"snapshot up to date ({len(filtered)} entries, {len(payload)} bytes)"
            )
            return 0
        print(
            "snapshot drift: regenerate with "
            "`uv run python scripts/sync_model_registry.py`",
            file=sys.stderr,
        )
        return 1

    captured_at = _dt.datetime.now(_dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    source_md = render_source_md(captured_at, len(filtered), len(payload))

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_bytes(payload)
    out_source.write_bytes(source_md)

    print(
        f"wrote {out_json} "
        f"({len(filtered)} entries, {len(payload)} bytes)\n"
        f"by provider: {_summarise(filtered)}\n"
        f"wrote {out_source}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

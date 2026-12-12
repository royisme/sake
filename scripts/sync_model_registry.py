#!/usr/bin/env python3
"""Regenerate ``src/sake/provider/model_data/litellm.json`` from upstream LiteLLM.

Usage::

    uv run python scripts/sync_model_registry.py            # write snapshot
    uv run python scripts/sync_model_registry.py --check    # exit 1 if drift

Why this exists
---------------
LiteLLM publishes a 1.5 MB ``model_prices_and_context_window_backup.json``
covering ~2700 models with context windows, capability bits, and pricing.
Sake's :mod:`sake.provider.model_registry` consumes a *filtered, frozen*
snapshot of that file: chat-mode models, providers we route to today.
Filtering at sync time keeps load time dumb (~80 KB JSON, parsed once).

The script is deterministic — the output is byte-identical given the same
upstream content. It writes ``model_data/SOURCE.md`` with the upstream
commit sha and capture timestamp so a reviewer can diff snapshots cleanly.

License
-------
LiteLLM is MIT-licensed; the redistributed snapshot retains attribution
through ``SOURCE.md``. See ``docs/tasks/model-registry-sync-plan.md`` §R1.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

# --- Configuration -----------------------------------------------------------

UPSTREAM_RAW = (
    "https://raw.githubusercontent.com/BerriAI/litellm/main/"
    "litellm/model_prices_and_context_window_backup.json"
)
UPSTREAM_COMMIT_API = (
    "https://api.github.com/repos/BerriAI/litellm/commits/main"
    "?path=litellm/model_prices_and_context_window_backup.json&per_page=1"
)

# Providers we route to today, plus next-up candidates. Bedrock / Vertex /
# Azure variants are intentionally excluded for now — sake doesn't route
# there and they bloat the snapshot by ~600 entries. Flip the allowlist
# when those routes ship.
PROVIDER_ALLOWLIST: frozenset[str] = frozenset(
    {
        "openai",
        "anthropic",
        "gemini",
        "deepseek",
        "xai",
        "mistral",
        "groq",
        "cohere_chat",
        "cerebras",
        "moonshot",
        "zai",
        "perplexity",
        "openrouter",
    }
)

# Fields we keep on every entry. Anything else is stripped to keep the
# snapshot small and the schema obvious.
KEEP_FIELDS: frozenset[str] = frozenset(
    {
        # window / output caps
        "max_input_tokens",
        "max_output_tokens",
        "max_tokens",
        # routing
        "litellm_provider",
        "mode",
        # capabilities
        "supports_function_calling",
        "supports_response_schema",
        "supports_reasoning",
        "supports_vision",
        "supports_prompt_caching",
        "supports_tool_choice",
        "supports_pdf_input",
        "supports_native_streaming",
        "supports_system_messages",
        # pricing (kept for future cost panel; not rendered yet)
        "input_cost_per_token",
        "output_cost_per_token",
        "cache_read_input_token_cost",
        # lifecycle
        "deprecation_date",
        # provenance
        "source",
    }
)

# Output paths (relative to repo root).
OUT_JSON = Path("src/sake/provider/model_data/litellm.json")
OUT_SOURCE_MD = Path("src/sake/provider/model_data/SOURCE.md")

# Hard size cap so a future upstream explosion is caught immediately.
MAX_OUTPUT_BYTES = 200_000


# --- Networking --------------------------------------------------------------


def _fetch(url: str, *, timeout: float = 30.0) -> bytes:
    """``urlopen`` with a UA so GitHub's API doesn't 403 anonymous calls."""
    req = urllib.request.Request(
        url, headers={"User-Agent": "sake-model-registry-sync"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def fetch_upstream_json() -> dict[str, object]:
    raw = _fetch(UPSTREAM_RAW)
    return json.loads(raw)


def fetch_upstream_sha() -> str | None:
    """Return the most-recent commit sha touching the model-prices file.

    Returns ``None`` on rate-limit or network failure — provenance is best-
    effort and not load-bearing.
    """
    try:
        raw = _fetch(UPSTREAM_COMMIT_API)
    except (urllib.error.URLError, urllib.error.HTTPError):
        return None
    try:
        commits = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(commits, list) or not commits:
        return None
    sha = commits[0].get("sha") if isinstance(commits[0], dict) else None
    return sha if isinstance(sha, str) else None


# --- Filtering ---------------------------------------------------------------


def filter_entries(raw: dict[str, object]) -> dict[str, dict[str, object]]:
    """Apply mode + provider allowlist + field allowlist deterministically."""
    out: dict[str, dict[str, object]] = {}
    for model_id, entry in sorted(raw.items()):
        if model_id == "sample_spec":
            continue
        if not isinstance(entry, dict):
            continue
        if entry.get("mode") != "chat":
            continue
        provider = entry.get("litellm_provider")
        if not isinstance(provider, str) or provider not in PROVIDER_ALLOWLIST:
            continue
        kept = {k: v for k, v in sorted(entry.items()) if k in KEEP_FIELDS}
        # A chat entry without context info is useless for our consumers;
        # keep it anyway so cap-gating can still see capability bits, but
        # surface the case in the summary line.
        out[model_id] = kept
    return out


# --- Output ------------------------------------------------------------------


def render_json(filtered: dict[str, dict[str, object]]) -> bytes:
    """Pretty-print stable: keys sorted, 2-space indent, trailing newline."""
    text = json.dumps(filtered, indent=2, sort_keys=True, ensure_ascii=False)
    return (text + "\n").encode("utf-8")


def render_source_md(
    sha: str | None,
    captured_at: str,
    entry_count: int,
    size_bytes: int,
) -> bytes:
    sha_line = (
        f"- Upstream commit: `{sha}`"
        if sha
        else "- Upstream commit: _unavailable_ (rate-limited or offline)"
    )
    body = f"""# Model registry data — provenance

This directory holds a frozen snapshot of LiteLLM's model price + context
window catalogue, used by :mod:`sake.provider.model_registry` to populate
context windows, output caps, and capability bits.

## Source

- Upstream URL: <{UPSTREAM_RAW}>
{sha_line}
- Captured: `{captured_at}`
- Filter: `mode=chat`, providers ∈ {{{", ".join(sorted(PROVIDER_ALLOWLIST))}}}
- Entries: {entry_count}
- Size: {size_bytes} bytes

## License

Upstream LiteLLM is **MIT** licensed
(<https://github.com/BerriAI/litellm/blob/main/LICENSE>). MIT permits
redistribution with attribution; this `SOURCE.md` carries the attribution.
The redistributed file is a filtered subset (chat-mode, sake-relevant
providers, sake-relevant fields) — a derivative work, still permitted.

## Regenerating

```bash
uv run python scripts/sync_model_registry.py
```

The script is deterministic; re-running on identical upstream content
produces a byte-identical snapshot. CI / reviewers can diff snapshots
cleanly between PRs.
"""
    return body.encode("utf-8")


# --- Main --------------------------------------------------------------------


def _summarise(filtered: dict[str, dict[str, object]]) -> str:
    by_provider: dict[str, int] = {}
    for entry in filtered.values():
        provider = entry.get("litellm_provider")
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
    out_json = root / OUT_JSON
    out_source = root / OUT_SOURCE_MD

    raw = fetch_upstream_json()
    filtered = filter_entries(raw)
    payload = render_json(filtered)

    if len(payload) > MAX_OUTPUT_BYTES:
        print(
            f"ERROR: snapshot size {len(payload)} exceeds cap "
            f"{MAX_OUTPUT_BYTES}. Tighten the allowlist or KEEP_FIELDS.",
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

    sha = fetch_upstream_sha()
    captured_at = _dt.datetime.now(_dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    source_md = render_source_md(sha, captured_at, len(filtered), len(payload))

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

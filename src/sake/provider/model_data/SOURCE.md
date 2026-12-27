# Model registry data — provenance

This directory holds a frozen snapshot of models.dev's model catalogue,
used by :mod:`sake.provider.model_registry` to populate context windows,
output caps, reasoning efforts, capability bits, and pricing.

## Source

- Upstream URL: <https://models.dev/api.json>
- Captured: `2026-12-18T05:24:37Z`
- Filter: providers ∈ {anthropic, openai, google, zai, deepseek, xai, mistral, moonshotai, openrouter, groq, cerebras, cohere, perplexity} (tool-calling chat models only;
  keyed by raw model id, first-party wins collisions)
- Entries: 475
- Size: 163591 bytes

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

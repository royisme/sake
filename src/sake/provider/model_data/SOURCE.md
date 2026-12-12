# Model registry data — provenance

This directory holds a frozen snapshot of LiteLLM's model price + context
window catalogue, used by :mod:`sake.provider.model_registry` to populate
context windows, output caps, and capability bits.

## Source

- Upstream URL: <https://raw.githubusercontent.com/BerriAI/litellm/main/litellm/model_prices_and_context_window_backup.json>
- Upstream commit: _unavailable_ (rate-limited or offline)
- Captured: `2026-06-19T03:42:00Z`
- Filter: `mode=chat`, providers ∈ {anthropic, cerebras, cohere_chat, deepseek, gemini, groq, mistral, moonshot, openai, openrouter, perplexity, xai, zai}
- Entries: 430
- Size: 195939 bytes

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

# sake Architecture

`sake` splits provider transport, runtime state, loop control, harness policy, and frontends into bounded layers. `tests/test_architecture_boundaries.py` enforces import rules across layers. `tests/test_module_size.py` keeps every source module under 500 lines.

## Layer Map

```text
+-------------------------------------------------------------------+
| Entry Points: cli.py (TUI / Inline / serve ACP & Telegram / ui)   |
+-------------------------------------------------------------------+
| App & Server: sake.app (TUI, Inline, commands, extensions, build) |
|               sake.server (ACP, Telegram, Web Control Plane)      |
+-------------------------------------------------------------------+
| Capability & Host: sake.capability (runtime_factory, prompts,     |
|                    sandbox, MCP, compose)                         |
|                    sake.host (shared multi-session AgentHost)     |
+-------------------------------------------------------------------+
| Agent Core:                                                       |
|   sake.agent.harness   (AgentSession, run_flow, memory_flow,      |
|                         compaction_flow, context_budget,          |
|                         side_query, subagents, goals)             |
|   sake.agent.loop      (AgentLoop step cycle, steering/follow-up) |
|   sake.agent.runtime   (Tape, surface projection, ContextBuilder, |
|                         EventBus, tool executor, compaction)      |
|   sake.agent.memory    (FileMemoryStore, gate, index/zvec,        |
|                         provider, selector, candidates, dream)    |
|   sake.agent.tools     (ToolDefinition, ToolRegistry, built-ins)  |
+-------------------------------------------------------------------+
| Foundation: sake.provider (Anthropic, OpenAI, Google, streaming)  |
|             sake.session  (FileTapeStore, derived SQLite index)   |
|             sake.config / sake.auth / sake.roles / sake.redact    |
+-------------------------------------------------------------------+
```

### Layer Import Boundaries

- `sake.agent.memory` imports no module from `sake.agent.runtime`, `sake.agent.loop`, or `sake.agent.harness`. Shared secret redaction sits in the leaf module `sake.redact`.
- `sake.agent.runtime` imports no module from `sake.agent.memory`, `sake.agent.harness`, or `sake.app`. `ContextBuilder` receives memory attachments through an injected callback.
- `sake.server` imports no module from `sake.app`. `cli.py` injects app factories and command dispatchers at the composition root.
- `sake.agent.loop` stays provider-agnostic. It consumes `RuntimeContext` from `ContextBuilder` and delegates tool execution and event fan-out to `RuntimeSession`.

## Tape, Projection, and Context Assembly

1. **Append-only tape (`agent/runtime/tape.py`, `session/store.py`)**: Every user turn, assistant response, tool result, compaction record, usage record, label, and `RuntimeEvent` appends to a JSONL file under `~/.sake/projects/<encoded-workspace>/sessions/`. Branches (`/fork`), rewinds (`/rewind`), and compactions advance `active_leaf_id` without mutating earlier entries.
2. **Surface projection (`agent/runtime/surface.py`)**: `project_provider_entries()` resolves the active lineage from the latest `COMPACTION` entry forward, repairs tool-call and tool-result pairing, and applies sticky tool-output pruning. `entries_to_messages()` converts entries into provider `Message` objects and optionally prepends low-privilege `<memory-context>` attachments onto `USER` and `COMPACTION` entries. Compaction calls omit `memory_attachments`, so recalled memory never enters compaction summaries.
3. **Cache-stable system prompt (`agent/runtime/context.py`)**: `Role.SYSTEM` contains only `system_prompt`, `goal_context`, and `task_ledger_context`. `task_ledger_context` updates only at session build, compaction, pruning, `/reload`, or explicit `/task` commands. Model `task` tool calls do not mutate `Role.SYSTEM` mid-run. `RuntimeConfig` holds zero per-turn memory text, so provider prompt prefixes stay stable across turns.
4. **Context budget anchoring (`agent/harness/context_budget.py`)**: Token accounting anchors sent history to authoritative provider `USAGE` entries matched by `ContextBuilder.last_static_signature` and bounded per-usage attachment digests (`usage_attachments`, max 32 entries), then adds estimates for the unsent tail. Deleting, editing, or untrusting an attached lesson changes the digest and invalidates the old anchor immediately.

## Multi-Provider and Role Routing

`sake.roles` defines 9 role slots (`default`, `fast`, `thinking`, `subtask`, `plan`, `vision`, `commit`, `designer`, `advisor`) stored in `Prefs.role_models` and merged per-slot in `config.effective_prefs()`.

- Each slot stores a `<profile>@<model>` cross-provider spec or a model ID on the active profile.
- `agent/harness/side_query.py` executes untaped, single-shot completions with `allow_default_fallback=False` by default. When a slot such as `fast` is unset, `side_query` returns `None` before resolving any client. Unassigned slots make zero calls to the main model or test stubs.

## Three-Phase Memory System (`agent/memory/`)

Memory files live outside the workspace repository under `~/.sake/projects/<enc>/memory/` (project scope) and `~/.sake/memory/` (global scope).

```text
~/.sake/projects/<enc>/memory/
  lessons/<slug>.md        # Long-term curated lessons (frontmatter + one fact)
  candidates/<id>.md       # Isolated auto-extracted candidates (never auto-recalled)
  runs/<session_id>.jsonl  # Short-term run journals (explicit search only)
  MEMORY.md                # Derived slug-sorted lesson index
  .dream.json              # Last applied dream content signature
  .dream-pending.json      # Pending consolidation preview awaiting --apply
  index/zvec/              # Optional derived FTS collections (lessons-only + combined)
```

### Phase A: Cache-Safe Recall and Security Gate

- **Tape-anchored refs**: Before appending a `USER` entry (and when draining queued real user `follow-up` messages via `RecalledText`), `memory_flow.py` recalls up to 5 long-term lessons not already visible on the active lineage and stores ordered `{scope, slug, content_hash}` refs in the `USER` payload.
- **Frozen directory snapshot**: On the first visible `USER` entry, and onto a fresh `COMPACTION` entry whenever compaction drops earlier snapshots, Harness writes a sanitized `MEMORY.md` directory string (`memory_directory`). Projection replays that stored string without rescanning `lessons/`. Mid-session `memory_save` or `/memory add` calls never alter bytes of already-sent messages.
- **Read/write security gate (`agent/memory/gate.py`, `sake/redact.py`)**: Every persistence path strips invisible Unicode format and tag characters (`Cf`, `U+E0000` to `U+E007F`), rejects control characters and multiline metadata, neutralizes forged protocol tags (`<system-reminder>`, `<tool_call>`, `<memory-context>`, chat template sentinels), redacts secrets, enforces slug and `run_id` whitelists plus size caps, rejects symlinks, and commits under cross-process `fcntl.flock` with `os.replace` or `os.link`. Read-side sanitization covers automatic projection, frozen directories, and explicit `memory_search` tool results.
- **Local retrieval**: `KeywordMemoryIndex` tokenizes ASCII terms plus CJK unigrams and bigrams. Optional `ZvecMemoryIndex` keeps a separate lessons-only collection so appending short-term journals never triggers automatic-recall I/O or index rebuilds.

### Phase B: Opt-In Side-Channel Selector (`agent/memory/selector.py`)

- Active only when `Prefs.memory_selector is True`.
- Wraps automatic `recall_refs()` in `SelectorMemoryProvider` using `side_query(..., slot="fast", max_tokens=200, timeout_s=2.5, allow_default_fallback=False)`.
- Builds a deterministic, project-first, byte-stable manifest of up to 200 sanitized `scope:slug` entries with objectives and optional tags. Lesson bodies never enter the manifest. Excluded keys stay in the manifest and are filtered locally.
- Enforces strict `scope:slug` validation, honors conservative empty responses (`[]`), falls back to local recall on `None`, timeout, malformed JSON, unknown IDs, truncated-all-excluded manifests, or read errors, and re-checks live trust eligibility across every async boundary.

### Phase C: Background Extraction and Manual Consolidation

- **Isolated staging (`agent/memory/candidates.py`)**: Background extraction stages up to 3 candidates per completed turn under `candidates/` using idempotent `(session_id, entry_id, slug)` IDs and `os.link` create-only writes. Candidates stay out of automatic recall until a user runs `/memory review adopt <id>`.
- **Built-in extractor (`app/extensions/builtins/memory_extractor.py`)**: Active only when `Prefs.memory_extractor is True`. Captures only the sanitized latest non-`pre_stop` `USER` text (max 2,000 chars) and final `ASSISTANT` text (max 4,000 chars). Tool outputs, tool arguments, images, and recalled `<memory-context>` blocks are omitted. Enforces per-session in-flight guards, bounded anchor deduplication, and live trust checks before and after each `await`.
- **Manual consolidation (`agent/memory/dream.py`)**: `/memory dream` hashes sorted `(slug, semantic_content_hash)` pairs and skips LLM calls when unchanged from `.dream.json`. When changed (or with `--force`), it writes a validated `merge`/`rewrite`/`delete` preview to `.dream-pending.json`. `/memory dream --apply` re-verifies the content signature under the store lock before mutating lessons through `FileMemoryStore`.

## Security and Trust Model

- **Single state root**: All local state resides under `~/.sake/` (`0o700`, override with `SAKE_HOME`). `auth.json` is written atomically with `0o600`.
- **Canonical trust verification (`config.py`)**: `trust.json` records the resolved canonical workspace path. Missing, corrupt, or path-mismatched files return `None` (fail closed).
- **Live eligibility checks**: App-built sessions pass `trust_decision_fn` so automatic recall, projection, journal recording, selector queries, and background extraction all require `trusted is True and not internal` at runtime.
- **Scoped tool writes**: Model tools `memory_save` and `memory_forget` allow only `project` scope. `global` memory edits require explicit `/memory add --global` or `/memory forget --global` commands.
- **Workspace extensions**: `.sake/extensions/*.py` loads only when `trusted is True`. Untrusted workspaces skip code extensions and record a diagnostic.
- **Optional POSIX sandbox (`capability/sandbox.py`)**: Opt-in fail-closed filesystem and process confinement for tool execution.

## Frontends, Host, Swarm, and Evolve

- **TUI (`app/tui/`)**: Follows three contracts: append-only transcript writes via `TranscriptView.append()`, single composer focus ownership via `DockView.focus_input()`, and awaited async event sinks. Turn-end redraws use a fixed 1-row `#turn-status` slot, `layout=False` updates on fixed-height chrome, and a single `batch_update()` in `finish_turn_chrome()`.
- **Shared `AgentHost` (`sake.host`)**: Coordinates durable run lifecycles, message queues, and session ownership across TUI, Inline, ACP stdio, and Telegram channels (`sake.server`).
- **Swarm and Evolve (`sake.swarm`, `sake.evolve`)**: Runs multi-agent coordination in isolated git worktrees and gated self-iteration proposals whose Tier-1 lesson rollbacks rebuild `MEMORY.md` through `FileMemoryStore`.

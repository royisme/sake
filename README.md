# sake

`sake` is an asynchronous, multi-provider coding agent for the terminal. It combines a small core runtime with extensible built-in and workspace plugins.

## Overview

- **Dual frontends**: Run the full-screen Textual TUI (`sake`, default) with continuous transcript flow, tape-backed `Up`/`Down` input history, ghost prompt suggestions, and `Ctrl+B` background job detach. Run the zero-Textual primary-buffer inline CLI with `sake --inline` or `SAKE_UI=inline`.
- **Multi-provider and 9 role slots**: Connect Anthropic, OpenAI (Chat and Responses), OpenAI-compatible endpoints, and Google Gemini. Map distinct profiles and models to `default`, `fast`, `thinking`, `subtask`, `plan`, `vision`, `commit`, `designer`, and `advisor` via `/roles`.
- **Cache-safe, gated memory**: Keep `Role.SYSTEM` free of per-turn memory so provider prompt caches stay warm. Per-turn recall stores ordered `{scope, slug, content_hash}` refs on `USER` tape entries and projects them into `<memory-context>` blocks. Deleting, editing, or untrusting a lesson stops projection immediately. Frozen `MEMORY.md` directory snapshots anchor to the first visible `USER` entry and to `COMPACTION` entries after compaction. Every read and write passes through `agent/memory/gate.py` and `sake/redact.py`. Pure-Python ASCII and CJK keyword recall runs by default, with optional `zvec` FTS indexing. Opt-in `fast`-slot features add `memory_selector`, background `memory_extractor` staging into isolated `candidates/`, and signature-gated `/memory dream` consolidation.
- **Extensibility**: Add trusted Python extensions under `.sake/extensions/*.py`, built-in extensions under `src/sake/app/extensions/builtins/`, Markdown slash templates under `.sake/commands/*.md`, Agent Skills (`SKILL.md`), and stdio or HTTP MCP servers.
- **Sessions and servers**: Store append-only JSONL tapes under `~/.sake/projects/<workspace>/sessions/` with `/fork`, `/rewind`, `/undo`, layered compaction, subagents, swarm coordination, ACP stdio and Telegram channels (`sake serve`), and a local Web Control Plane (`sake ui`).
- **State isolation**: Keep credentials (`0o600`), canonical workspace trust records, sessions, and project/global memory under `~/.sake/` (`0o700`, override with `SAKE_HOME`). Workspaces stay free of runtime state.

## Requirements

- Python `>= 3.11`
- [`uv`](https://docs.astral.sh/uv/)

## Installation

### Global CLI install

```bash
git clone https://github.com/royisme/sake.git
cd sake
make install-global
```

Or install directly with `uv`:

```bash
uv tool install .
```

To enable the optional native `zvec` FTS backend:

```bash
uv tool install ".[recall]"
```

Verify from another directory:

```bash
sake --version
```

### Development install

```bash
uv sync --group dev
uv run sake --version
```

## Quick Start

1. Start `sake` inside a project directory:

   ```bash
   sake
   ```

2. Save a provider profile with `/login` inside the TUI, or from the shell:

   ```bash
   sake login anthropic -p anthropic
   ```

3. Assign a small, fast model to the `fast` role via `/roles` to unlock side-channel features:

   - Ghost prompt suggestions (`prompt_suggest`, active once `fast` is set)
   - Side-channel memory selection (`"memory_selector": true` in settings)
   - Background candidate extraction (`"memory_extractor": true` in settings)
   - Manual lesson consolidation (`/memory dream`)

4. Resume or switch frontends:

   ```bash
   sake --continue
   sake --resume <session-id>
   sake --inline
   ```

## CLI Commands

| Command | Action |
|---|---|
| `sake` | Start the full-screen Textual TUI (default) |
| `sake --inline` | Start the primary-buffer inline CLI |
| `sake --continue` / `--resume <id>` | Resume the latest or a specific session |
| `sake login <profile> -p <provider>` | Save credentials in `~/.sake/auth.json` (`0o600`) and pick a default model |
| `sake serve --channel acp` | Serve the Agent Client Protocol over stdio |
| `sake serve --channel telegram` | Serve the Telegram channel (configure with `sake telegram setup`) |
| `sake ui --port 8765` | Start the loopback Web Control Plane |
| `sake harness ...` | Run headless harness and replay evaluation commands |

## Slash Commands

| Command | Action |
|---|---|
| `/help` | Show grouped command reference |
| `/login`, `/provider`, `/model`, `/roles` | Manage profiles, active model, and role slots |
| `/context`, `/compact`, `/clear` | Inspect token breakdown, compact history, or start a new session |
| `/sessions`, `/fork`, `/rewind`, `/undo` | Switch, branch, and rewind append-only session tapes |
| `/memory` | Show project and global `MEMORY.md` indexes and index status |
| `/memory search <query>` | Search durable lessons and short-term run journals |
| `/memory add [--global] <slug> <fact>` | Save a durable lesson through the write gate |
| `/memory forget [--global] <slug>` | Delete a durable lesson |
| `/memory audit [--fix]` | Scan stored lessons for gate violations and optionally fix in place |
| `/memory review [adopt <id> \| discard <id>]` | Review, adopt, or discard isolated auto-extracted candidates |
| `/memory dream [--force \| --apply]` | Preview and apply signature-gated lesson consolidation |
| `/skills`, `/skill:<name>` | List, toggle, or invoke discovered skills |
| `/task`, `/goal`, `/compose` | Manage tasks, structured goals, and compose workflows |
| `/reload`, `/doctor` | Reload extensions and skills, or check local environment health |

## Documentation

- [Architecture Guide](docs/architecture.md): Layer boundaries, tape projection, model roles, cache-safe memory, and trust rules.
- [Extension & Plugin Guide](docs/extensions.md): Workspace extensions, built-in extensions, slash templates, Agent Skills, and MCP servers.

## Verification

```bash
uv run ruff check src/ tests/
uv run ruff format --check src/ tests/
uv run --with pyright pyright src/sake
uv run pytest
```

`pytest` enforces an 80% branch coverage gate (`pyproject.toml`), per-module line limits (`tests/test_module_size.py`), and layer import boundaries (`tests/test_architecture_boundaries.py`).

## License

[MIT](LICENSE)

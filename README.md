<p align="center">
  <img src="docs/assets/sake-hero.gif" width="880" alt="sake TUI: pixel sake pour, tool steps on todo-api, and a Tab-accepted ghost prompt suggestion">
</p>

<h1 align="center">sake</h1>

<p align="center">
  A terminal coding agent that keeps your prompt cache warm and your main model on task.
</p>

<p align="center">
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/python-3.11%2B-3776ab" alt="Python 3.11+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="MIT License"></a>
  <a href="docs/architecture.md"><img src="https://img.shields.io/badge/TUI-Textual-7aa2f7" alt="Textual TUI"></a>
</p>

<p align="center">
  <a href="#install">Install</a> ·
  <a href="#why-sake">Why sake</a> ·
  <a href="#what-it-looks-like">Screenshots</a> ·
  <a href="docs/architecture.md">Architecture</a> ·
  <a href="docs/extensions.md">Extend</a>
</p>

## Why sake

Most terminal agents get three things wrong. `sake` is built around fixing them.

**Memory that busts your cache.** Many agents paste recalled notes into the system prompt on every turn. The prefix shifts, the provider prompt cache misses, and you pay full price for the same 20k tokens again. `sake` never injects per-turn memory into `Role.SYSTEM`. Recalled lessons attach to the `USER` turn they belong to, pinned by `{scope, slug, content_hash}`, and the `MEMORY.md` directory freezes onto the first visible `USER` or `COMPACTION` entry. Every byte the model has already seen stays the same, and the status bar reports the session cache hit rate live. (`src/sake/agent/runtime/context.py`, `src/sake/app/tui/statusbar.py`, `tests/test_memory_projection_and_cache.py`, [docs/architecture.md](docs/architecture.md))

**A main model doing chores.** Predicting your next prompt, picking which lessons to recall, and extracting candidate notes do not need your most expensive model. `sake` routes those jobs to a `fast` role slot through an untaped one-shot channel (`side_query`). Leave `fast` empty and those features stay off with zero calls. Your main conversation context never sees them. (`src/sake/agent/harness/side_query.py`, `src/sake/app/extensions/builtins/prompt_suggest.py`)

**Memory you cannot trust.** An agent that writes directly to its own long-term memory can save a prompt injection and replay it across sessions. `sake` stages auto-extracted notes in an isolated `candidates/` folder that recall never reads. You promote or discard them explicitly with `/memory review`. Every read and write passes through one gate that strips invisible Unicode, neutralizes forged protocol tags, and redacts secrets. (`src/sake/agent/memory/gate.py`, `src/sake/redact.py`)

The codebase stays small enough to read. Every module under `src/sake/` stays below 500 lines, tests enforce the layer boundaries, and built-in features use the same Python extension API you do.

## Install

Requires Python 3.11+ and [`uv`](https://docs.astral.sh/uv/).

```bash
uv tool install git+https://github.com/royisme/sake
```

Or install from a local clone:

```bash
git clone https://github.com/royisme/sake.git
cd sake
make install-global
```

Add the `recall` extra (`uv tool install ".[recall]"`) for the native `zvec` full-text index. Without it, `sake` uses a pure-Python keyword index that handles English and CJK out of the box.

## 30-second start

```bash
cd your-project
sake          # opens the full-screen TUI
/login        # save an Anthropic, OpenAI, or Gemini profile
/roles        # optional: put a cheap model on the fast slot
```

With `fast` assigned, `sake` suggests your next prompt as grey ghost text (press `Tab` to accept) and can run opt-in memory selection (`"memory_selector": true`) and background candidate extraction (`"memory_extractor": true`). With `fast` unset, those side-channel features make zero model calls.

## What it looks like

### Mix providers by role

<p align="center">
  <img src="docs/assets/sake-roles.png" width="840" alt="sake /roles picker showing Anthropic on default, Gemini on fast, and OpenAI on thinking">
</p>

One session can combine Anthropic, OpenAI (Chat and Responses), OpenAI-compatible endpoints, and Google Gemini. Each active slot names a job:

| Role | Used for |
|---|---|
| `default` | Primary conversation and tool execution |
| `fast` | Ghost prompt suggestions, memory selection, candidate extraction, and `/memory dream` |
| `thinking` | Compaction summaries and structured goal verification |
| `<slot>` | Any role name referenced by a subagent's `model` field |

A target like `google@gemini-2.5-flash` assigns one role to Gemini while `default` stays on Anthropic. Transient provider failures cascade to fallback targets behind a circuit breaker (`src/sake/provider/fallback.py`).

### Memory you can audit

<p align="center">
  <img src="docs/assets/sake-memory.png" width="840" alt="sake /memory review listing staged candidates and /memory dream previewing a lesson merge">
</p>

All memory files live as plain Markdown under `~/.sake/projects/<workspace>/memory/` (never inside your git repository):

1. Background extraction stages candidates into `candidates/`, isolated from recall.
2. `/memory review adopt <id>` promotes vetted notes through the write gate.
3. `/memory dream` proposes deduplication and waits for `/memory dream --apply` with optimistic signature verification.
4. `/memory audit [--fix]` scans existing lessons for hidden characters, forged tags, or secret leaks.

### Follow the output

Scroll up while sake is working and the view stays where you put it. A pill at the bottom counts the lines that arrived since and previews the newest one. Click it, press `Ctrl+End`, or scroll back down to follow the output again; sending a prompt does the same.

### Search the web

`sake` can search (`web_search`) and read pages (`read_url`). Search uses [Tavily](https://tavily.com) and needs no key; set `TAVILY_API_KEY` for a higher limit. Queries go to Tavily, and pages are fetched straight from your machine. Turn both off with `/config set web_tools off`, then `/reload`. Add `--project` if this project has its own value.

### Select to copy

Drag over any text, or double-click a block, and it is on your clipboard when you release the button; the footer confirms it. This works over SSH and inside tmux too, if your terminal allows apps to set the clipboard. Turn it off with `/config set copy_on_select off` and press `Ctrl+C` to copy a selection instead.

### Talk instead of typing

Run `/voice setup` once to pick a speech service: OpenAI, Groq, Qwen, Cohere, a server on your machine, or a local command. Then press `Ctrl+G`, speak, and press it again.

The transcript lands at your cursor, then a model revises it in place. `/voice mode` picks how:

- `clean` (default) removes filler, applies your spoken corrections, and fixes misheard terms. It runs on the `fast` role, or your main model when `fast` is unset.
- `article` writes an article from what you said, on your main model. It may take a few minutes. Facts the model is unsure of are marked, and if one answer from you would change the piece, the question is at the end.

`/voice prompt clean` or `/voice prompt article` opens that mode's prompt in `$EDITOR`, and `/voice prompt reset <mode>` restores the default. `Ctrl+Z` brings back the original words, and nothing is sent until you press `Enter`. `/config` sets languages, vocabulary, the key, the model role for each mode, and whether the revision runs.

Audio goes only to the service you chose and is never saved by sake. Recording needs `sox`, `ffmpeg`, `alsa-utils`, or PulseAudio's `parec`. It uses the microphone of the machine sake runs on, so it does not work over SSH.

### Make the status line yours

`/statusline show model, branch and a context bar` has the model write a script and turn it on. `/statusline clear` brings the built-in one back. A script written for Claude Code's `statusLine` works too; see [docs/statusline.md](docs/statusline.md).

## Extend it in Python

Drop a `.py` file into `.sake/extensions/`. `sake` loads it in trusted workspaces and reloads it on `/reload`. Built-in ghost suggestions (`prompt_suggest.py`) and candidate extraction (`memory_extractor.py`) run on this exact API.

```python
from sake.agent.runtime.events import RuntimeEvent
from sake.app.extensions.models import ExtensionAPI


def setup(api: ExtensionAPI) -> None:
    ctx = api.context

    api.register_command("greet", "Summarize repo status for $ARGUMENTS.")

    def on_event(ev: RuntimeEvent) -> None:
        if ev.type == "loop.finish" and ev.data.get("status") == "completed":
            ctx.spawn("status-check", _check_async(ctx))

    api.on(RuntimeEvent, on_event)
```

Extensions receive `ctx.side_query()` for untaped `fast`-slot calls and `ctx.spawn()` for keyed background tasks cancelled automatically on `/reload`. See [docs/extensions.md](docs/extensions.md) for tools, slash templates, Agent Skills, and MCP servers.

## Run it anywhere

| Command | Mode |
|---|---|
| `sake` | Full-screen Textual TUI with continuous transcript, tape-backed `Up`/`Down` history, `Ctrl+R` prompt search, `!` shell commands, and `Ctrl+B` background jobs |
| `sake --inline` | Zero-Textual primary-buffer inline CLI (`SAKE_UI=inline`) |
| `sake serve --channel acp` | Agent Client Protocol over stdio for editor integration |
| `sake serve --channel telegram` | Telegram bot bridge (`sake telegram setup`) |
| `sake ui --port 8765` | Loopback Web Control Plane for sessions, logs, and settings |

Workspace state stays clean: credentials, trust records, JSONL session tapes, and memory live under `~/.sake/` (override with `SAKE_HOME`). Shell execution supports macOS Seatbelt and Linux Bubblewrap sandboxing (`src/sake/capability/sandbox/`). On Linux, Code Mode needs `bwrap` on PATH, user namespaces, and an x86_64 or aarch64 kernel.

## Architecture in one picture

```text
  app/ (TUI · inline CLI · ACP · Telegram · Web UI · extensions)
    -> capability/ (tools · skills · MCP · Seatbelt/Bubblewrap sandbox)
         -> agent/ (harness loop · append-only JSONL tape · cache-safe memory)
              -> provider/ (Anthropic · OpenAI Chat/Responses · Gemini · fallback)
  host/ (multi-session orchestration · background tasks · queue steering)
  redact.py · config.py · auth.py · roles.py  (shared leaf modules)
```

Full layer rules, tape projection invariants, and trust boundaries are documented in [docs/architecture.md](docs/architecture.md).

## Commands

| Command | Action |
|---|---|
| `/login`, `/model`, `/roles` | Configure provider profiles, switch active model, and assign role slots |
| `/sessions`, `/fork`, `/rewind` | Switch, branch, or rewind append-only session tapes |
| `/memory`, `/memory review`, `/memory dream` | Inspect `MEMORY.md`, adopt staged candidates, or preview lesson merges |
| `/config`, `/voice` | See and change settings, or set up voice input |
| `/context`, `/compact`, `/clear` | View token breakdown, compact history, or start a clean session |
| `/skills`, `/task`, `/goal` | Invoke Agent Skills and manage session tasks or structured goals |
| `/reload`, `/doctor`, `/help` | Reload extensions, inspect local setup health, or list all commands |

<details>
<summary>Full CLI and slash command reference</summary>

### CLI

| Command | Action |
|---|---|
| `sake` | Start the full-screen Textual TUI (default) |
| `sake --inline` | Start the primary-buffer inline CLI |
| `sake --continue` / `--resume <id>` | Resume the latest or a specific session (`sake` prints this command when you exit) |
| `sake login <profile> -p <provider>` | Save credentials in `~/.sake/auth.json` and choose a default model |
| `sake serve --channel acp` | Serve the Agent Client Protocol over stdio |
| `sake serve --channel telegram` | Serve the Telegram channel |
| `sake ui --port 8765` | Start the loopback Web Control Plane |
| `sake harness ...` | Run headless harness and replay evaluation commands |

### Slash commands

| Command | Action |
|---|---|
| `/help` | Show grouped command reference |
| `/login`, `/provider`, `/model`, `/roles` | Manage profiles, active model, and role slots |
| `/effort [low \| medium \| high \| xhigh \| max \| none \| auto \| status]` | Set how hard the model thinks, on a slider or by name |
| `/context`, `/compact`, `/clear` | Inspect token breakdown, compact history, or start a new session |
| `/sessions`, `/fork`, `/rewind`, `/undo` | Switch, branch, and rewind append-only session tapes |
| `/config [list \| get \| set \| unset]` | Browse, change, or reset settings globally or with `--project` |
| `/voice [setup \| use \| remove \| mode \| prompt \| on \| off \| retry \| status]` | Manage voice input and its speech services |
| `/statusline [<what to show> \| clear]` | Create or remove a custom status line |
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

</details>

## Hacking on sake

```bash
uv sync --group dev
uv run ruff check . && uv run ruff format --check .
uv run --with pyright pyright src/sake
uv run pytest
```

The suite runs in parallel. It enforces the 500-line per-module ceiling (`tests/test_module_size.py`) and architectural import boundaries (`tests/test_architecture_boundaries.py`). GitHub Actions also checks an 80% branch coverage floor; add `--cov=sake` to check it locally. Run `make demo` (requires `rsvg-convert` and `ffmpeg`) to regenerate the README GIF and screenshots directly from the real TUI using `scripts/capture_demo.py` and `docs/assets/demo-session.jsonl`.

## License

[MIT](LICENSE)

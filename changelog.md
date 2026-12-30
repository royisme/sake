# Changelog

All notable changes to `sake` are recorded here following [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

## [0.2.0] - 2026-12-30

- Show a pill over the transcript while you are scrolled up, with the number of new lines and a preview of the newest one. Click it or press `Ctrl+End` to jump to the latest output and follow it again. Sending a prompt does this too.
- Fix the TUI no longer following new output after `PgUp` or `PgDn` was pressed with nothing left to scroll.
- Copy text in the TUI as soon as you select it, with a confirmation in the footer. `Ctrl+C` copies while text is selected instead of interrupting or clearing the draft. Turn copy on select off with `/config set copy_on_select off`.
- Fix copying in terminals that ignore OSC 52, such as macOS Terminal, and copy to your own machine over SSH, including the code block `Copy` button.
- Fix tool output and reasoning folding or unfolding when you drag to select text in them.
- Match Claude Code's prompt keys. `Option/Alt+Enter` now inserts a newline instead of sending or queueing (queue with `Ctrl+Q`), and `Shift+Enter` works inside tmux with `extended-keys on`.
- Interrupt a turn with one `Esc` or `Ctrl+C`, keeping the draft. On an empty prompt, `Esc Esc` opens `/rewind`. `Ctrl+D` deletes the next character, or exits on a second press when the prompt is empty.
- Paste back text deleted with `Ctrl+U`, `Ctrl+K`, `Ctrl+W` or `Alt+D` using `Ctrl+Y` (`Alt+Y` for older text), move by word with `Alt+B/F` or `Alt+←/→`, stash the draft with `Ctrl+S`, and undo with `Ctrl+_`. Redo moves to `Ctrl+Shift+Z`.
- Reach prompts from earlier sessions in the same workspace with `Up` or `Ctrl+P`. Switching models moves to `Alt+P`.
- Collapse pastes of 4 or more lines, or more than 800 characters.

- Add a custom status line configured like Claude Code's: a `statusLine` command in `settings.json` reads session JSON on stdin and its output shows above the footer. `/statusline <what to show>` has the model write one, `/statusline clear` removes it, and `/config` edits it.
- Add voice input: `/voice setup` connects a speech service (OpenAI, Groq, Qwen, Cohere, a local server, or a local command), `Ctrl+G` records, and a second model pass cleans up the transcript in the prompt before you send it.
- Add `/voice mode`: `clean` tidies the transcript, and `article` writes an article from it on the main model. `/voice prompt` edits the prompt of either mode.
- Print the session title and its `sake --resume <id>` command in the terminal after the TUI or the inline CLI exits. The TUI used to show it only on the screen that closes, and the inline CLI cut the id short.
- Run the test suite in GitHub Actions on Python 3.11 to 3.14.
- Run the test suite in parallel by default and measure coverage in GitHub Actions only.
- Fix messages appearing twice when the TUI replays a session while another replay is still running.
- Fix sidebar task rows wrapping when a scrollbar appears late.
- Add `register_speech_service` to the extension API so a plugin can supply another speech service.
- Add `/config` to browse, change, and reset settings, showing whether each value is a default, global, or from the project.
- Write `settings.json` atomically so an interrupted save cannot corrupt it.
- Redesign the TUI input box: thin rules above and below instead of a frame, one footer line for mode, key hints, branch and context, and toasts at the top right so they no longer cover the draft. Messages such as "Press Esc again" now appear in the footer.
- Add input box keys: `Shift+Enter` and `\` + `Enter` for a newline, `Esc Esc` to clear a draft that `Up` brings back, and `Ctrl+R` to search prompts from this and earlier sessions. Pastes of 6 or more lines collapse to `[Pasted text #1 +29 lines]` and are sent in full.
- Add `!` shell mode to the TUI. The command runs through the `bash` tool without an approval prompt, and its output is added to the context without starting a model turn.
- Fix prompts that contain square-bracket tags such as `[/b]`: the message was not shown and the turn never started.
- Add footer states and composer methods for voice input.
- Add web access: `web_search` finds pages, without an API key or with `TAVILY_API_KEY` for a higher limit, and `read_url` returns a page's readable text in parts. Turn both off with `/config set web_tools off` and `/reload`.
- Let a workspace extension replace a built-in tool of the same name.
- Mark the selected row in every TUI menu with a pointer and a solid bar, and show the menu's keys in the footer. The old highlight only tinted the text, because its background color was always transparent.
- Rename `/reasoning` to `/effort` and make it a slider: Left and Right adjust, Enter saves the level for the current model, `s` applies it to this session only, and `max` always lasts one session. `/effort auto` resets it, `/effort status` shows it, and `/reasoning` still works.
- Offer only the effort levels the current model supports, and use the closest lower level when you ask for one it lacks.
- Add `Shift+Up` / `Shift+Down` (or `Ctrl+X` then `=` / `-`) to change the effort from the prompt for this session, show the level next to the model name, and accept `--effort` in `sake exec` alongside `--reasoning`.

- Make Code Mode work on Linux: a seccomp filter inside bubblewrap forbids subprocesses and further execs, and the worker now sees only the Python runtime instead of the whole filesystem.
- Name the actual Linux requirements when the Code Mode sandbox cannot start.

- Redraw the welcome art as liquid motion: an arcing pour that fills the cup, a tumbling cap with spray and mist, and a separate palette for light themes that follows `/theme`.

- Fix `SpillStore` session ID provider recursing into its own store during guarded tool execution.

- Add 125KiB image re-encoding and stepped context image budget eviction.
- Add `?q=` query support to `read` for vision-based image questions, jq-subset JSON/JSONL filtering, and read-only SQLite queries.
- Add loop guard redirect injection to recover from repeated failing tool calls.
- Align external read access boundaries with workspace trust via `confine_reads`.

- Document deferred designs for persistent sub-agent trajectories, LLM call interception, the turn-continuation hook, a standalone SDK facade, and the core/app dependency split in the architecture doc.
- Document the manual `/handoff` command alongside the automatic context-handoff overflow ladder.

- Add `/handoff <name> [summary]` and `/handoff list` to mark named phase boundaries on the session tape. Provider replay starts at the latest boundary, and `/rewind` can still reach earlier history.
- Update `ContextBuilder` to re-anchor runtime reminders when the visible context shrinks or a compaction or handoff boundary changes.
- Move the `/checkpoint`, `/rename` and `/fork` handlers into a new session-commands module.

- Fix spilled tool output artifacts being saved under the `default` directory by storing them in the active session's artifact directory.
- Pass the session ID to nested spill stores, such as those inside `run_code` and sub-agents, during a tool call.

- Move the `sake harness run` CLI from `capability/cli.py` to the top-level `sake/cli_harness_run.py`, so the capability layer no longer depends on Typer.
- Enforce a UI-free core: the provider, agent, session and capability packages can no longer import `textual`, `typer` or `prompt_toolkit`.
- Update the architecture and design docs to the new CLI location.

- Add in-page search and a formatted Markdown toggle (`f`) to the sidebar file preview, and make sidebar tab bars scroll horizontally without a scrollbar.
- Fix the turn status spinner so it shows an interrupted or failed state when a turn is cancelled or errors. Also avoid re-announcing success messages after switching sessions.
- Fix swarm member elapsed times to use wall-clock timestamps so they survive restarts, and stamp killed members with the kill time.

- Update `scripts/update-changelog` default model to `Gemini Hydrogen (Low)`
- Include commit logs, file stats, and per-file sampled diffs in `scripts/update-changelog` prompts
- Add `--max-bullets` option to `scripts/update-changelog` with defaults of 3 for staged and 8 for branch

- Add the TUI workspace sidebar with `F2` / `/sidebar [open|close]` and `F6` pane focus switching
- Add subagent lifecycle status tracking and `subagent.lifecycle` runtime events
- Update TUI design docs for the workspace sidebar, 12-state shinobi wait line, and single-row status bar
- Add the `sake-ink` (default) and `sake-paper` themes, keeping `sake-dark` and `sake-light` selectable through `/theme`.
- Cap assistant prose at 100 columns while code blocks and tables use the full transcript width; render headings bold without underlines and drop high-contrast inline-code and code-block backgrounds.
- Show a language label and a `Copy` button on labelled or longer code blocks, with compact spacing for short unlabelled output and honest `Copied` / `Copy failed` feedback.
- Move the input dock out of the transcript column so the composer, approval panel, and status bar always span the full window width.
- Simplify the session bar to project, session title, and short model name, and the status bar to state, branch, permission mode, context (`ctx 54%` or `ctx 107k`, omitted when unknown), and `F1 Help`.
- Hide the key-hint bar when idle and show only the keys that apply to the current state.
- Replace the action-line spinner with the 12-state shinobi motion set driven by real tool and turn events, with fixed glyph columns, a right-side `Tasks N/M` / `Agents N` summary, and ASCII, no-motion, and `NO_COLOR` fallbacks.
- Add Tasks, Agents, Changes, and Files groups to the workspace sidebar, with read-only tabs for Markdown, source, JSON/YAML, Git diff, shell output, task, and agent details, a `+` content picker, and in-preview `/` search.
- Guard sidebar previews against paths outside the workspace, symlink escapes, sensitive files, and non-regular files; redact secrets in previews, diffs, and shell output; run Git read-only without rewriting the index or running external diff tools.

- Persist `/mcp enable` and `/mcp disable` toggles to the config file that defines the server, with an atomic write that keeps symlinks and file permissions.
- Remove session-scoped MCP enable overrides, so toggles survive restarts and no longer reset when the session changes.
- Reject toggles for servers from untrusted project configs, and report a write failure without changing loaded servers.

- Add `/mcp enable` and `/mcp disable` to toggle MCP servers per session, with overrides kept across `/mcp reload` and reset when the active session changes.
- Pass each direct-mode MCP tool's original `inputSchema` through as its parameters, and hash-truncate tool names over 64 characters.
- Fix Code Mode discovery to show the registry-assigned activate and call names for servers that aren't connected yet.

- Fix MCP request timeouts to cancel only the timed-out request with `notifications/cancelled` instead of killing the server process.
- Add `notifications/progress` support so `tools/call` requests that report progress extend their timeout window.
- Extract the stdio JSON-RPC transport into `jsonrpc_stdio.py` and close the LSP client when startup fails.

- Retry transient provider stream failures after partial text, thinking, or tool-call output, and commit only the completed response to the tape.
- Show a retry notice in the inline, TUI, and ACP clients, and keep output from the failed attempt separate from the retry.

- Add TUI support for pasted or dropped file paths: images attach as before, and other existing files insert as `@path` mentions.
- A paste is routed as files only when every token is an existing file; any other paste stays plain text.

- Add MCP result conversion for images, embedded resources, and structured content, and pass images through direct and FS tool outputs.
- Add `${VAR}` environment expansion, `timeout` and `streamable-http` config aliases, and per-entry config error reporting. Reject legacy `sse` servers.
- Add `tools/list` pagination, stdio `ping` replies, and HTTP session re-initialization and retry after a 404.

- Re-encode images whose base64 payload exceeds 4.5 MB as JPEG at decreasing quality, with transparency composited onto white, to stay under Anthropic's 5 MB per-image limit.
- Restrict the model registry snapshot to tool-calling chat models and key entries by raw model id, with first-party providers winning collisions over gateways.
- Update the stored image media type and file extension when re-encoding changes the format to JPEG.

- Send explicit reasoning-off requests (`none` effort, zero thinking budget, `disabled` thinking) on models whose registry entries support it, and request visible reasoning summaries for Anthropic, Google, and OpenAI models so long reasoning keeps the stream alive.
- Classify Z.ai code 1308, OpenCode Go/free usage limits, ChatGPT subscription sharing limits, and Google AI Ultra allowance errors as non-retryable quota errors.
- Clamp the Anthropic legacy thinking budget to leave 1024 answer tokens, and omit `reasoning_effort` on non-OpenAI hosts when the model's supported efforts are unknown.

- Add `startup_timeout_seconds` to MCP server config, cap `timeout_seconds` at 3600s, and apply per-request timeouts to stdio and HTTP transports for `initialize`, `tools/list` and `tools/call`.
- Add a `timeout_resolver` to tool definitions so MCP tool timeouts come from server config, and `timeout_seconds` arguments can no longer raise them.
- Update MCP timeout errors to include the server name, and to say that a timed-out stdio server restarts on next use.

- Auto-title new sessions from the first user message, and derive titles for existing untitled sessions in the session list and index.
- Name forks of untitled sessions `Fork of <first message>`, and never overwrite titles set with `/rename`.
- Fix session picker and dock picker rendering of titles that contain Rich markup characters.

- Downscale stored PNG, JPEG, and WebP image attachments to a maximum 1536 px long edge to cap visual token usage.
- Offload clipboard paste and image read downscaling to a background thread.

- Update subagent dispatch and working-style guidelines in `AGENTS.md`, `CLAUDE.md`, and `docs/PROCESS.md` to clarify direct work versus delegation
- Require user approval before destructive data deletion, history rewrites, or reinstalling `sake` in `CLAUDE.md`

- Replace LiteLLM model registry snapshot with models.dev data.
- Add `xhigh` and `max` reasoning effort levels with per-model effort clamping.
- Default reasoning-capable models to `low` reasoning effort when unset.

- Update system, compose, and swarm prompts with clearer tool boundaries, git safety rules, and reply-based user questions
- Bump `anthropic`, `google-genai`, and `openai` dependency minimum versions
- Update design docs to match current provider, subagent, and swarm behavior

- Add progress-based streaming timeouts (`stream_first_timeout=180s`, `stream_idle_timeout=90s`), deterministic stream cleanup, and `sake exec` `--stream-first-timeout` / `--stream-idle-timeout` flags across all four providers.
- Reject truncated provider streams missing protocol terminal markers as retryable connection errors, freeze post-terminal content while collecting trailing usage, and allow retries after thinking-only stalls before committed output.
- Fix `httpx`/`httpx2` and mid-stream HTTP 200 error normalization, unread streaming response handling, timeout config validation, Anthropic timeout forwarding, Google millisecond timeout conversion, and `FallbackProviderClient` / `OpenAIAutoClient` retry and route-caching edges.

- Harden tool execution and harness reliability with separated outer cancel-grace timeouts, bounded subprocess I/O with incremental `SecretQuoteTracker` redaction, bash exit-on-shell handling, and lossless CRLF/BOM file editing across local and SSH backends.
- Normalize OpenAI Chat reasoning aliases (`reasoning_content`/`reasoning`/`reasoning_text`) with ATIF `reasoning_tokens` export, unify `RuntimeSession.set_config` sync, and gate `exit_plan_mode` on interactive plan-approval capability.

- Fix Pyright type errors, Gemini thinking token accounting, and inline/PTY reliability; split `policy.py` and `mcp_manager.py` under the module size limit and land Wave 9 P2/P3 backlog fixes.

- Harden Seatbelt sandbox by denying IPC/signals outside the sandbox and pinning ancestors of unreadable paths
- Isolate PID namespaces and remount unreadable directory placeholders read-only in bwrap
- Improve sandbox denial diagnostics for pinned ancestors, read allowlists, and Rust `os error 1`

- Fix empty responses truncated at the output token limit and incomplete provider responses (OpenAI Responses): end the turn with a clear `PROVIDER_ERROR` instead of finishing silently.
- Fix TUI and inline replay to show recorded response errors once, keeping the turn failed so the prompt can be retried.
- Fix Anthropic output-cap resolution to respect per-model and non-streaming SDK limits and to clamp the thinking budget below the cap.

- Document Code Mode limits, execution receipts, result channels, and the fail-closed rule for `only` mode and unsandboxed runs.
- Document MCP discovery from `run_code`, Context Mode dual-channel handling of `run_code` output, and `/fork` lineage diagnosis.
- Add an Evaluation section for Code Mode and Context Mode benchmarks, and add the Wave 9 plan doc.

- Add `cache_efficiency` builtin extension and `/cache` command (`--all` for lifetime) to report prompt-cache hit ratios, coverage, and estimated cost or prefill time savings
- Capture `cache_write_tokens` end-to-end across provider converters, telemetry, and session index with total-input prompt semantics

- Add mid-turn compaction between provider steps with a thrashing guard and a fourth within-turn overflow recovery rung
- Add `compact_mode` (`sake`, `codex`, `claude`) with mode-specific compaction triggers, prompts, and modified-file restoration
- Support optional `focus` text in `/compact [focus]` to guide LLM summarization

- Contain unexpected errors in the TUI and inline frontends so interactive sessions keep running instead of exiting
- Record automatic compaction failures as `compaction.failed` events and continue turns uncompacted

- Enforce permission modes across headless, custom-policy, and swarm worker runtimes with approval re-checks and session tape replay
- Display the effective permission mode in the inline status bar and redact file payloads from inline tool detail arguments
- Document permission mode and UX enforcement rules in `coding-agent-ux-gaps.md`

- Add permission modes (`auto`, `plan`, `accept_edits`, `ask`) with `/mode` command and `Shift+Tab` cycling
- Add colored diff rendering for file edits and writes
- Add `?` shortcuts modal, `@` file mention completion, terminal title updates, and compact narrow-screen status/welcome views

- Update coding-agent UX gap analysis to track open gaps against Claude Code

- Translate the prompt optimizer design doc to English and align it with the Section 12 evaluation plan.
- Replace periodic background corpus updates, versioned proposals, and seed corpus with on-demand `/prompt-opt corpus` building and one-step undo.

- Fix agent loop cancellation and settlement to emit unique terminal events and propagate timeouts cleanly
- Remove redundant harness stream-retry reruns and disable SDK retries on managed loop providers
- Add bounded retries and pending failure tracking to `scripts/update-changelog`

- Add design document for the Prompt Optimizer built-in extension, covering per-prompt rewriting, send-gate preview, and periodic corpus updates.

- Fix TUI mouse scrolling and bracketed-paste modes on PTY reattach by reasserting input modes on focus and viewport clear
- Fix TUI stream reveal to avoid duplicating chunks on mid-write cancellation and to preserve buffered or late-arriving text during flush
- Fix inline renderer preview tail slicing and live-resume detection when text is held in the reveal buffer

- Add streamed-text reveal pacing to the inline frontend, respecting `SAKE_NO_MOTION` and `TERM=dumb`
- Share `RevealBuffer` and `motion_disabled()` across TUI and inline frontends with a 48-grapheme pending cap
- Flush TUI reveal buffer on `thinking_start` and re-queue failed stream writes without dropping text

- Add opt-in Code Mode (`/codemode [off|on|only|status]`, `Prefs.codemode`, `SAKE_CODEMODE`) running `run_code` in a fail-closed OS-sandboxed Python worker with audited `ToolExecutor.dispatch_nested`, FIFO read-group/write barriers, union wait-time budgeting, strict JSON-RPC framing, live-registry API discovery, branch-scoped tape-folded `store()`/`load()`, `ActivityGroupView` nested-call rendering, and mandatory one-time approval for unsandboxed fallback.
- Add opt-in Context Mode (`/context-mode [off|on|stats|purge]`, `Prefs.context_mode`, `SAKE_CONTEXT_MODE`) with a single-thread SQLite FTS5 dual-index (`porter unicode61` + `trigram` + short-token `instr`) store, redacted `<= 1200 B` `AfterToolCall` pointer summaries with SHA-256 spill integrity verification, `ctx_index`/`ctx_search`/`ctx_stats`/`ctx_purge` tools, and trust/profile/internal-session enforcement.

- Support nullable `max_steps` (`None` for unlimited, removing the 200 cap) with interactive sessions defaulting to unlimited and unattended runs capped at 60.
- Add atomic pending-queue snapshots, `requeue_pending` restoration on `MAX_STEPS` or cancellation, and editable queue recall with `Ctrl+Q`/`Alt+Enter` follow-up keys in the TUI.

## [0.1.0] - 2026-12-11

- Initial public release of `sake`.
- Dual terminal frontends: full-screen Textual TUI (continuous transcript stream, single focus owner, tape-backed input history, ghost prompt suggestions, `Ctrl+B` background job detach, batched turn finish) and primary-buffer inline CLI (`--inline`).
- Multi-provider client support (Anthropic, OpenAI Chat and Responses, OpenAI-compatible endpoints, Google Gemini) with 9-slot cross-provider model roles (`/roles`) and untaped `side_query`.
- Cache-safe three-phase memory system (`agent/memory/`): tape-anchored `memory_refs`, frozen `MEMORY.md` snapshots, unified read/write security gate and leaf secret redaction, cross-process store locking, CJK keyword fallback with optional `zvec` FTS, opt-in `SelectorMemoryProvider`, isolated `candidates/` background extraction (`memory_extractor` and `/memory review`), and signature-gated manual `/memory dream`.
- Extension architecture: trusted workspace Python extensions (`.sake/extensions/*.py`), built-in extensions, Markdown slash command templates, Agent Skills (`SKILL.md`), and stdio/HTTP MCP servers.
- Append-only JSONL session tapes under `~/.sake/` (`0o700`), canonical workspace trust verification, ACP stdio and Telegram channels (`sake serve`), local Web Control Plane (`sake ui`), subagents, swarm, and gated self-iteration (`evolve`).
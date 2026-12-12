# Changelog

All notable changes to `sake` are recorded here following [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [0.1.0] - 2026-12-11

- Initial public release of `sake`.
- Dual terminal frontends: full-screen Textual TUI (continuous transcript stream, single focus owner, tape-backed input history, ghost prompt suggestions, `Ctrl+B` background job detach, batched turn finish) and primary-buffer inline CLI (`--inline`).
- Multi-provider client support (Anthropic, OpenAI Chat and Responses, OpenAI-compatible endpoints, Google Gemini) with 9-slot cross-provider model roles (`/roles`) and untaped `side_query`.
- Cache-safe three-phase memory system (`agent/memory/`): tape-anchored `memory_refs`, frozen `MEMORY.md` snapshots, unified read/write security gate and leaf secret redaction, cross-process store locking, CJK keyword fallback with optional `zvec` FTS, opt-in `SelectorMemoryProvider`, isolated `candidates/` background extraction (`memory_extractor` and `/memory review`), and signature-gated manual `/memory dream`.
- Extension architecture: trusted workspace Python extensions (`.sake/extensions/*.py`), built-in extensions, Markdown slash command templates, Agent Skills (`SKILL.md`), and stdio/HTTP MCP servers.
- Append-only JSONL session tapes under `~/.sake/` (`0o700`), canonical workspace trust verification, ACP stdio and Telegram channels (`sake serve`), local Web Control Plane (`sake ui`), subagents, swarm, and gated self-iteration (`evolve`).

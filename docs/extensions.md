# Extension and Plugin Guide

`sake` keeps its core loop small and exposes typed extension primitives for optional UX, tools, commands, and background automation.

## Extension Surfaces

| Surface | Location | Trust Required | Use Case |
|---|---|---|---|
| Code-module extensions | `<workspace>/.sake/extensions/*.py` | Yes (`trusted=True`) | Custom tools, slash commands, event hooks, side queries, custom providers, custom `Operations` |
| Built-in extensions | `src/sake/app/extensions/builtins/` | Built into app (self-gated) | First-party optional UX and automation (`prompt_suggest`, `memory_extractor`) |
| Slash command templates | `<workspace>/.sake/commands/*.md` | No (text expansion only) | Reusable prompt templates with `$ARGUMENTS` and `$1`..`$9` |
| Agent Skills | `.sake/skills/`, `.claude/skills/`, `.agents/skills/`, `~/.sake/skills/` | No (on-demand Markdown) | Domain playbooks loaded via `/skill:<name>` or the `skill` tool |
| MCP servers | Workspace or user MCP configuration | Per trust and approval policy | External stdio or HTTP tool servers |

## 1. Writing a Python Extension

Place a `.py` file under `<workspace>/.sake/extensions/` (for example `.sake/extensions/my_plugin.py`) that defines `setup(api: ExtensionAPI)`.

Workspace extensions load automatically in trusted workspaces and reload on `/reload`. Untrusted workspaces skip them and record an `UntrustedWorkspace` diagnostic.

### Minimal Example

```python
from pydantic import BaseModel
from sake.agent.runtime.events import RuntimeEvent
from sake.agent.tools.types import (
    ToolDefinition,
    ToolOutput,
    ToolPermission,
    ToolSideEffect,
)
from sake.app.extensions.models import ExtensionAPI


class PingInput(BaseModel):
    message: str


def setup(api: ExtensionAPI) -> None:
    ctx = api.context

    async def ping(data: PingInput, context=None) -> ToolOutput:
        return ToolOutput(content=f"pong: {data.message}")

    api.register_tool(
        ToolDefinition(
            name="ping",
            description="Echo a message back to the model.",
            input_model=PingInput,
            handler=ping,
            side_effect=ToolSideEffect.NONE,
            permission=ToolPermission.READ_WORKSPACE,
        )
    )

    api.register_command(
        "greet",
        "Write a concise status summary for $ARGUMENTS.",
        description="Summarize status for a topic.",
    )

    def on_event(ev: RuntimeEvent) -> None:
        if ev.type == "loop.finish" and ev.data.get("status") == "completed":
            ctx.spawn("my-bg-job", _background_work())

    async def _background_work() -> None:
        pass

    api.on(RuntimeEvent, on_event)
```

### `ExtensionAPI` Reference

Defined in `src/sake/app/extensions/models.py`:

| Method | Signature | Behavior |
|---|---|---|
| `register_tool` | `register_tool(tool: ToolDefinition) -> None` | Adds a tool to `ToolRegistry`, subject to profile allowlists and approval policies. |
| `register_command` | `register_command(name: str, body: str, *, description: str = "") -> None` | Registers a text-expansion slash command (`$ARGUMENTS`, `$1`..`$9`). |
| `on` | `on(event_type: type \| None, handler: EventHandler) -> None` | Subscribes to `EventBus` events (`RuntimeEvent` or custom typed UI events). Offload I/O or LLM work with `ctx.spawn()`. |
| `register_provider` | `register_provider(name: str, provider: type[ProviderClient] \| str) -> None` | Registers a custom `ProviderClient` class or lazy `"module:Class"` path on `ProviderClientFactory`. |
| `use_operations` | `use_operations(operations: Operations) -> None` | Replaces the file and shell `Operations` backend. |

### `ExtensionContext` Reference

Accessible via `api.context`:

| Member | Behavior |
|---|---|
| `ctx.name` / `ctx.workspace` | Extension name and resolved workspace `Path`. |
| `ctx.storage_dir` | Lazily created state directory (`<ws>/.sake/extensions/.state/<name>` for workspace extensions; `~/.sake/projects/<enc>/extensions/<name>` for built-ins). |
| `ctx.active` / `ctx.assert_active()` | Indicates whether this extension generation is active; raises `RuntimeError` after `/reload` deactivation. |
| `ctx.runtime` / `ctx.session_id` | Active `AgentSession` and session ID (asserts `active`). |
| `await ctx.side_query(prompt, *, slot="fast", max_tokens=48, timeout_s=8.0, reasoning=ReasoningLevel.NONE, allow_default_fallback=False)` | Runs an untaped, single-shot completion against a role slot. Returns `None` when the slot is unset (unless `allow_default_fallback=True`), on timeout, or on provider error. Never writes to the tape. |
| `ctx.spawn(key: str, coro)` | Runs a managed background `asyncio.Task` under `key`. Calling `spawn` with the same `key` cancels any unfinished task under that key. Uncaught task exceptions are logged without crashing the app. |
| `ctx.cancel(key: str)` | Cancels an active background task by key. |
| `await ctx.emit(event)` | Publishes a typed non-`RuntimeEvent` object onto `EventBus`. Passing a `RuntimeEvent` raises `TypeError`, because `RuntimeEvent` instances persist to the tape. |
| `ctx.has_listener(event_type)` | Reports whether a subscriber is listening for `event_type`, so extensions can skip work when no UI consumes the event. |

### Lifecycle and Safety Rules

- **Reload and deactivation**: On `/reload`, `ExtensionManager.reload()` calls `context.deactivate()` on every previous context, cancels all spawned tasks, and marks old contexts inactive before loading the new generation.
- **Durable background work**: `ctx.spawn(key, coro)` cancels any prior task sharing `key`. Extensions performing durable work (such as `memory_extractor`) track active sessions in an in-flight `set[str]` and skip overlapping triggers instead of overwriting a running key.
- **Trust checks across awaits**: Built-in extensions load even in untrusted workspaces, and users can revoke trust at any time. Check `auto_memory_eligible(rt)` (or an equivalent trust predicate) before and after every `await` prior to sending data off-machine or writing state.

## 2. Built-In Extensions

Built-in extensions live in `src/sake/app/extensions/builtins/` and register in `BUILTIN_EXTENSIONS` (`src/sake/app/extensions/builtins/__init__.py`). They use the same `setup(api)` contract as workspace extensions:

- `prompt_suggest` (`builtins/prompt_suggest.py`): Listens for `loop.finish(completed)`, checks `ctx.has_listener(PromptSuggestion)`, cancels stale predictions on `loop.start`, calls `ctx.side_query(...)`, and emits a non-tape `PromptSuggestion(session_id, anchor, text)` event for the TUI composer.
- `memory_extractor` (`builtins/memory_extractor.py`): Opt-in via `Prefs.memory_extractor=True`. Extracts up to 3 lessons from sanitized user and assistant text via `ctx.side_query(..., slot="fast", allow_default_fallback=False)` and stages them into `<project_memory>/candidates/`. Tool outputs, images, and recalled memory are omitted.

## 3. Custom Slash Command Templates (`.sake/commands/*.md`)

Create `<workspace>/.sake/commands/<name>.md` with optional frontmatter:

```markdown
---
description: Review staged git changes for regressions
---

Inspect `git diff --staged` and list correctness bugs, missing tests, or edge cases related to $ARGUMENTS.
```

Running `/review auth flow` expands `$ARGUMENTS` to `auth flow` (positional `$1`..`$9` work as well). Expansion performs plain text substitution with no shell evaluation.

## 4. Agent Skills (`SKILL.md`)

Skills are discovered in low-to-high precedence order from:

1. Global roots: `~/.claude/skills`, `~/.agents/skills`, `~/.agent/skills`, `~/.sake/skills` (override with `SAKE_GLOBAL_SKILLS`).
2. Paths listed in `Prefs.skill_paths`.
3. Workspace roots: `<ws>/.claude/skills`, `<ws>/.agents/skills`, `<ws>/.sake/skills`.

Place each skill at `<root>/<skill-name>/SKILL.md`:

```markdown
---
name: release-checklist
description: Verify tests, formatting, and wheel packaging before tagging a release.
disable-model-invocation: false
---

1. Run `uv run ruff check src/ tests/`.
2. Run `uv run pytest`.
3. Build the wheel with `uv build --wheel`.
```

Only `name` and `description` appear in the prompt catalog. The full body loads on demand via `/skill:<name>` or the `skill` tool. Set `disable-model-invocation: true` to limit a skill to explicit user `/skill:<name>` calls.

## 5. MCP Servers

`sake` connects to stdio and HTTP Model Context Protocol (MCP) servers and registers their tools through `ToolRegistry` and the approval policy pipeline. Configure servers in project or user settings and manage connections with `/mcp`.

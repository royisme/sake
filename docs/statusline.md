# Custom status line

`sake` can run a command of yours and show what it prints in a row above the footer. The setting and the input follow [Claude Code's status line](https://code.claude.com/docs/en/statusline), so most scripts written for it work unchanged.

## Set it up

Describe it and let the model write the script:

```text
/statusline show the model, git branch and a context bar
```

Or write a script yourself, for example `~/.sake/statusline.sh`:

```bash
#!/bin/bash
input=$(cat)
model=$(jq -r '.model.display_name' <<<"$input")
branch=$(jq -r '.sake.git_branch // "-"' <<<"$input")
pct=$(jq -r '.context_window.used_percentage // 0' <<<"$input")
printf '\033[36m%s\033[0m  %s  %s%% context\n' "$model" "$branch" "$pct"
```

Make it executable with `chmod +x`, then point `~/.sake/settings.json` at it:

```json
{
  "statusLine": {
    "type": "command",
    "command": "~/.sake/statusline.sh"
  }
}
```

`sake` notices the saved file within a second. It writes the key back as `status_line`; both spellings are read.

| Setting | `/config` key | Meaning |
|---|---|---|
| `command` | `status_line.command` | Script path or shell command, run in the workspace |
| `padding` | `status_line.padding` | Extra columns on each side, 0 by default |
| `refreshInterval` | `status_line.refresh_interval` | Also run every N seconds, 1 or more. Use it for clocks |

`/config set --project status_line.command <command>` sets one for this project only. Project settings live in `~/.sake/projects/`, never in the repository, so a cloned repository cannot bring its own command.

`/statusline` shows the command in use. `/statusline clear` removes it.

## When it runs

The command runs when the session opens and when something it can show changes: a reply, the model, the permission mode, the git branch, the turn state, or the terminal size. Changes within 300 ms are grouped, and a new run stops one that is still going. It runs only in trusted folders.

## Output

- Each printed line is a row, up to 10.
- ANSI colors and OSC 8 links work.
- `COLUMNS` and `LINES` hold the terminal size. Keep lines 4 columns narrower than `COLUMNS`, or they end in `…`.
- While the line shows, the footer leaves out its own branch and context figures.
- If the command prints nothing, the row is hidden. If it also fails, the row shows the exit code and the last line of stderr.

## Input

The command reads one JSON object on stdin.

| Field | Meaning |
|---|---|
| `model.id`, `model.display_name` | Current model |
| `effort.level` | Reasoning level. Absent when reasoning is off |
| `thinking.enabled` | Whether reasoning is on |
| `cwd`, `workspace.current_dir`, `workspace.project_dir` | Folders |
| `session_id`, `session_name`, `transcript_path`, `version` | Session and sake version |
| `cost.total_cost_usd` | Estimated session cost |
| `cost.total_duration_ms` | Time since this session was opened in this window |
| `context_window.used_percentage`, `.remaining_percentage` | Whole numbers. `null` before the first message or when the context limit is unknown |
| `context_window.total_input_tokens` | Estimated tokens in context |
| `context_window.total_output_tokens` | Output tokens of the last model call |
| `context_window.context_window_size` | Context limit, `null` when unknown |
| `context_window.current_usage` | Last call: `input_tokens`, `output_tokens`, `cache_creation_input_tokens`, `cache_read_input_tokens`. `null` before the first call and after a compaction |
| `exceeds_200k_tokens` | Whether the context holds over 200,000 tokens |
| `sake.git_branch`, `sake.git_dirty` | Git state of the workspace |
| `sake.provider`, `sake.profile` | Provider name and saved profile |
| `sake.permission_mode`, `sake.mode_badge`, `sake.turn_state` | What sake is doing |
| `sake.background_jobs` | Running background jobs |
| `sake.session_input_tokens`, `sake.session_output_tokens`, `sake.cache_hit_percentage` | Session totals |

`sake` does not send Claude Code's `rate_limits`, `prompt_cache`, `pr`, `vim`, `agent`, `worktree`, `workspace.repo`, `cost.total_api_duration_ms`, or `cost.total_lines_*`. Read those with a fallback such as `// empty`.

Try a script without opening sake:

```bash
echo '{"model":{"display_name":"test"},"context_window":{"used_percentage":25}}' | ~/.sake/statusline.sh
```

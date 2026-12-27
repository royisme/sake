# Sake on Harbor

`SakeInstalledAgent` runs `sake exec` inside a Harbor task container and
writes a redacted ATIF-v1.8 `agent/trajectory.json` plus `sake/report.json`
and `sake/session.jsonl`. The core `sake` package has no Harbor dependency;
Harbor is only needed on the host that launches trials.

## Cost / token accounting

- Sake `prompt_tokens` already includes cached and cache-write tokens, so
  ATIF `total_prompt_tokens` and Harbor `n_input_tokens` use reported input
  as-is; `n_cache_tokens` is the cached/read subset reported separately.
- `cost_usd` is only populated when every call is priced
  (`cost_complete=true`). Otherwise it is `null` and the partial sums live in
  `final_metrics.extra.usage_by_source`. A missing `report.json` (rebuilt
  from tape) is always incomplete with a null total.

## Build the wheel

The wheel must be built from a commit that includes Slice 1 (`sake exec`);
the installed agent runs that CLI inside the container, so a wheel built from
an older commit fails because `sake exec` is missing.

```bash
make build          # -> dist/sake-<version>-py3-none-any.whl
ls dist/sake-*.whl  # pin the exact file; stale wheels must not be guessed
```

Pass the pinned wheel explicitly so a trial is bound to the exact build:

```bash
export SAKE_WHEEL="$PWD/dist/sake-<version>-py3-none-any.whl"
```

The agent uploads `wheel_path` (or the sole `dist/sake-*.whl`) into the
container and installs it with `uv tool install --python 3.12` (never an
editable install). With several wheels in `dist/` and no `wheel_path` the
agent refuses to guess.

## Local Docker (Kiri or Colima)

With **Kiri** (`docker context kiri`, default on macOS hosts running Kiri.app):

```bash
docker info         # confirm Server: Kiri is reachable
```

Pass `--ek auto_mounting=true` to `harbor run` when using Kiri so Harbor
bind-mounts `/logs/agent` and `/logs/verifier` directly instead of calling
`docker cp <cid>:/logs/<dir>/.` (Kiri v0.2.1 keeps the source directory name
on `/.` copies, which double-nests downloaded logs). To reach a host-local
proxy such as Magpie from inside containers, pass
`--base-url http://host.docker.internal:<port>/v1`.

With **Colima**:

```bash
colima start --cpu 4 --memory 12 --disk 80
docker info         # daemon reachable before launching trials
```

## Import path

Harbor imports the agent by module path, so the checkout root must be on
`PYTHONPATH` for every `harbor run` below:

```bash
export PYTHONPATH="$PWD"
harbor agent schema integrations.harbor.sake_agent:SakeInstalledAgent
```

## Run a one-task smoke trial

Pick one provider key and export it on the host; Harbor forwards it into the
container under the provider's canonical environment name.

```bash
export OPENAI_API_KEY=...            # or ANTHROPIC_API_KEY / GOOGLE_API_KEY
PYTHONPATH="$PWD" harbor run -d terminal-bench/terminal-bench-2-1 \
  -a integrations.harbor.sake_agent:SakeInstalledAgent \
  -m openai/<model> \
  --effort medium \
  -l 1 \
  --ak wheel_path="$SAKE_WHEEL" \
  --ak timeout_seconds=1800 \
  --ak codemode=off --ak context_mode=off
```

`-l 1` caps the smoke run at one task; never run the unfiltered dataset
as a smoke test.

## Frozen task selections (shared by all agents)

The same task selections are used for Sake, Pi and OpenCode. Effort is pinned
with `--effort medium` on every run. Harbor matches `-i` with `fnmatch` against
the full `org/task` name, so every filter carries the `terminal-bench/` prefix.
Sake's `timeout_seconds` is set just below each task's own limit to leave
teardown grace before Harbor's hard task timeout; Pi and OpenCode use the task
limit directly.

TB 2.1 canary — exactly these 10 tasks, frozen here:

```bash
CANARY_INCLUDES=(
  -i terminal-bench/adaptive-rejection-sampler
  -i terminal-bench/cancel-async-tasks
  -i terminal-bench/configure-git-webserver
  -i terminal-bench/crack-7z-hash
  -i terminal-bench/db-wal-recovery
  -i terminal-bench/fix-git
  -i terminal-bench/git-multibranch
  -i terminal-bench/log-summary-date-ranges
  -i terminal-bench/openssl-selfsigned-cert
  -i terminal-bench/regex-log
)
CANARY_900S_INCLUDES=(
  -i terminal-bench/adaptive-rejection-sampler
  -i terminal-bench/cancel-async-tasks
  -i terminal-bench/configure-git-webserver
  -i terminal-bench/db-wal-recovery
  -i terminal-bench/fix-git
  -i terminal-bench/git-multibranch
  -i terminal-bench/log-summary-date-ranges
  -i terminal-bench/openssl-selfsigned-cert
  -i terminal-bench/regex-log
)
```

All ten canary tasks allow 900 s except `crack-7z-hash`, which allows 1800 s.
Sake is therefore launched in two groups with timeouts below those limits
(840 s and 1740 s) so a timed-out run still writes its report before Harbor
kills the trial:

```bash
PYTHONPATH="$PWD" harbor run -d terminal-bench/terminal-bench-2-1 \
  "${CANARY_900S_INCLUDES[@]}" \
  -a integrations.harbor.sake_agent:SakeInstalledAgent \
  -m openai/<model> --effort medium \
  --ak wheel_path="$SAKE_WHEEL" \
  --ak timeout_seconds=840 \
  --ak codemode=off --ak context_mode=off

PYTHONPATH="$PWD" harbor run -d terminal-bench/terminal-bench-2-1 \
  -i terminal-bench/crack-7z-hash \
  -a integrations.harbor.sake_agent:SakeInstalledAgent \
  -m openai/<model> --effort medium \
  --ak wheel_path="$SAKE_WHEEL" \
  --ak timeout_seconds=1740 \
  --ak codemode=off --ak context_mode=off

harbor run -d terminal-bench/terminal-bench-2-1 \
  "${CANARY_INCLUDES[@]}" -a pi       -m openai/<model> --effort medium
harbor run -d terminal-bench/terminal-bench-2-1 \
  "${CANARY_INCLUDES[@]}" -a opencode -m openai/<model> --effort medium
```

TB 4.1 CPU milestone (held-out, after the 2.1 canary is green) — use the
`terminal-bench/terminal-bench-cpu-only` dataset (the 63 CPU-only tasks of the
66-task TB 4.1 dataset). All 63 tasks allow 28800 s, so Sake uses
`timeout_seconds=28500` to leave teardown grace:

```bash
PYTHONPATH="$PWD" harbor run -d terminal-bench/terminal-bench-cpu-only \
  -a integrations.harbor.sake_agent:SakeInstalledAgent \
  -m openai/<model> --effort medium \
  --ak wheel_path="$SAKE_WHEEL" \
  --ak timeout_seconds=28500 \
  --ak codemode=off --ak context_mode=off

harbor run -d terminal-bench/terminal-bench-cpu-only \
  -a pi       -m openai/<model> --effort medium
harbor run -d terminal-bench/terminal-bench-cpu-only \
  -a opencode -m openai/<model> --effort medium
```

## Validate the trajectory

After a trial, validate the synced ATIF file with Harbor's real validator,
using the Harbor tool interpreter (the project venv has no Harbor):

```bash
HARBOR_PYTHON="$(uv tool dir)/harbor/bin/python"
"$HARBOR_PYTHON" -m harbor.utils.trajectory_validator \
  <jobs-dir>/<job>/<trial>/agent/trajectory.json
# or: Trajectory.model_validate_json(path.read_text())
```

Notes:

- Harbor model names use `provider/model`; the adapter maps them to Sake
  `provider@model` (`openai`, `openai-responses`, `anthropic`, `google`
  via `gemini`/`google`). Incompatible provider/format pairs and other
  providers fail before launch.
- `--base-url` (Harbor) is forwarded as the provider base-url env var.
- Optional agent kwargs: `wheel_path`, `tools` (comma-separated allowlist),
  `max_steps`. Defaults: `codemode=off`, `context_mode=off`,
  `timeout_seconds=1800`.

Checklist before a paid run: wheel built from a commit that includes Slice 1
(`sake exec`) and pinned via `wheel_path`, provider key exported,
`PYTHONPATH="$PWD"`, `--effort` and timeout pinned (Sake `timeout_seconds`
below each task's limit), task selection explicit (smoke `-l 1`, canary 10
`terminal-bench/...` filters, TB 4.1 CPU dataset
`terminal-bench/terminal-bench-cpu-only`), Colima daemon up (`docker info`),
and one single-task smoke trial whose `trajectory.json` validates and whose
`report.json` cost reconciles.

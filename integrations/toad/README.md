# Using sake as a Toad agent (ACP)

[Toad](https://github.com/batrachianai/toad) is a terminal UI that speaks the Agent Client Protocol (ACP). `sake serve` exposes ACP over stdio, so Toad can drive `sake` without custom client code.

```text
toad  --ACP/stdio-->  sake serve  -->  AgentHost / Runtime
(TUI client)          (this repo)      cwd selects the workspace
```

## 1. Install Toad

```bash
uv tool install batrachian-toad
```

## 2. Make `sake serve` Reachable

Toad spawns `run_command` (`sake serve`), so `sake` must be on `PATH` in Toad's environment. Install `sake` globally:

```bash
uv tool install --from /path/to/sake sake
```

Alternatively, edit `run_command` in `sake.toml` to use an absolute invocation such as `run_command."*" = "uv run --project /path/to/sake sake serve"`.

Configure a provider once with `sake login <profile> ...` or `/login` inside the TUI.

## 3. Register the Descriptor with Toad

Toad loads agent descriptors from `toad/data/agents/`. Copy `sake.toml` into that directory from the Python environment where Toad is installed:

```bash
python - <<'PY'
import shutil
from importlib.resources import files
dst = files("toad.data").joinpath("agents")
shutil.copy("integrations/toad/sake.toml", str(dst))
print("installed to", dst)
PY
```

## 4. Launch

```bash
toad -a sake
```

You can also run `toad` and select `sake` from the picker. The directory Toad opens is passed as the ACP `cwd` and selects the workspace profile. Assistant text and reasoning stream live.

## Verified Protocol Surface

Toad reads `sake.toml` and `sake serve` handles `initialize`, `session/new`, `session/prompt` (streaming), and `session/cancel`. See [Architecture Guide](../../docs/architecture.md) for server and host details.

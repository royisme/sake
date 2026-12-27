"""Harbor installed agent that runs ``sake exec`` inside the task container."""

from __future__ import annotations

import json
import os
import shlex
import tempfile
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from typing import Any, override

from pydantic import Field

from harbor.agents.agent_auth_resolution import (
    ModelConnectionSpec,
    ResolvedModelConnection,
    require_api_key_for_default_endpoint,
    with_canonical_provider_envs,
)
from harbor.agents.capabilities import AgentCapabilities
from harbor.agents.installed.base import BaseInstalledAgent, with_prompt_template
from harbor.agents.options import InstalledAgentOptions
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext, ModelUsage
from harbor.models.model_api_format import ModelApiFormat
from harbor.models.trial.paths import EnvironmentPaths

try:
    from integrations.harbor.atif import (
        parse_tape,
        per_model_usage,
        rebuild_summary_from_tape,
        tape_to_trajectory,
        to_sake_model_spec,
        write_trajectory,
    )
except ImportError:  # direct module load (no package context)
    from atif import (  # type: ignore[no-redef]
        parse_tape,
        per_model_usage,
        rebuild_summary_from_tape,
        tape_to_trajectory,
        to_sake_model_spec,
        write_trajectory,
    )

_PROVIDER_KEY_ENV = {
    "openai": "OPENAI_API_KEY",
    "openai-responses": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "google": "GOOGLE_API_KEY",
}
_PROVIDER_BASE_URL_ENV = {
    "openai": "OPENAI_BASE_URL",
    "openai-responses": "OPENAI_BASE_URL",
    "anthropic": "ANTHROPIC_BASE_URL",
    "google": "GOOGLE_BASE_URL",
}
_SECRET_ENV_NAMES = (
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GOOGLE_API_KEY",
    "GEMINI_API_KEY",
)
_PROVIDER_KEY_CANDIDATES = {
    "openai": ("OPENAI_API_KEY",),
    "openai-responses": ("OPENAI_API_KEY",),
    "anthropic": ("ANTHROPIC_API_KEY",),
    "google": ("GOOGLE_API_KEY", "GEMINI_API_KEY", "GOOGLE_GENERATIVE_AI_API_KEY"),
}
_ALL_KEY_CANDIDATES = tuple(
    dict.fromkeys(name for names in _PROVIDER_KEY_CANDIDATES.values() for name in names)
)


def pick_wheel(candidates: list[Path]) -> Path:
    """Return the sole wheel candidate, refusing ambiguous auto-selection."""
    if not candidates:
        raise FileNotFoundError(
            "no sake wheel found: build one with `make build` "
            "(creates dist/sake-*.whl) or pass wheel_path"
        )
    if len(candidates) > 1:
        names = ", ".join(sorted(p.name for p in candidates))
        raise ValueError(
            f"multiple sake wheels found ({names}): refusing to guess; "
            "pass an explicit wheel_path"
        )
    return candidates[0].resolve()


class SakeOptions(InstalledAgentOptions):
    """User-facing options for the Sake Harbor agent."""

    wheel_path: str | None = Field(
        default=None, description="Path to a built sake wheel."
    )
    tools: str | None = Field(
        default=None, description="Comma-separated tool allowlist."
    )
    timeout_seconds: int | None = Field(
        default=1800, ge=1, description="`sake exec` wall-clock timeout in seconds."
    )
    max_steps: int | None = Field(
        default=None, ge=1, description="Maximum main-loop steps."
    )
    codemode: str = Field(default="off", description="`sake exec` --codemode value.")
    context_mode: str = Field(
        default="off", description="`sake exec` --context-mode value."
    )


class SakeInstalledAgent(BaseInstalledAgent):
    """Run Sake via ``sake exec`` and emit an ATIF-v1.8 trajectory."""

    capabilities = AgentCapabilities(base_url=True, reasoning_effort=True, atif=True)
    MODEL_CONNECTION = ModelConnectionSpec(
        supported_api_formats=[
            ModelApiFormat.OPENAI_CHAT_COMPLETIONS,
            ModelApiFormat.OPENAI_RESPONSES,
            ModelApiFormat.ANTHROPIC_MESSAGES,
            ModelApiFormat.GOOGLE_GENERATE_CONTENT,
        ],
        default_api_format_by_provider={
            "gemini": ModelApiFormat.GOOGLE_GENERATE_CONTENT,
            "google": ModelApiFormat.GOOGLE_GENERATE_CONTENT,
        },
        default_provider=None,
    )
    options_model = SakeOptions
    options: SakeOptions

    @staticmethod
    @override
    def name() -> str:
        return "sake"

    @classmethod
    @override
    def check_model_credentials(
        cls,
        connection: ResolvedModelConnection,
        *,
        kwargs: dict[str, Any],
        env: Mapping[str, str],
        explicit_env: Mapping[str, str] | None = None,
    ) -> None:
        provider = connection.provider
        model_id = connection.model_id
        if provider and model_id:
            fmt = (
                connection.model_api_format.value
                if connection.model_api_format is not None
                else None
            )
            to_sake_model_spec(f"{provider}/{model_id}", api_format=fmt)
        require_api_key_for_default_endpoint(connection, cls.name())

    @override
    def get_version_command(self) -> str | None:
        return 'export PATH="$HOME/.local/bin:$PATH"; sake --version'

    def _sake_dir(self) -> PurePosixPath:
        root = self.environment_logs_dir or EnvironmentPaths().agent_dir
        return root / "sake"

    def _resolve_wheel(self) -> Path:
        if self.options.wheel_path:
            return Path(self.options.wheel_path).expanduser().resolve()
        repo_root = Path(__file__).resolve().parents[2]
        candidates = sorted((repo_root / "dist").glob("sake-*.whl"))
        if not candidates:
            candidates = sorted((Path.cwd() / "dist").glob("sake-*.whl"))
        return pick_wheel(candidates)

    def _model_spec_and_env(self) -> tuple[str, dict[str, str], str | None]:
        if not self.model_name:
            raise ValueError("Model name must be in the format provider/model_name")
        api_format = (
            self._model_api_format.value if self._model_api_format is not None else None
        )
        spec = to_sake_model_spec(self.model_name, api_format=api_format)
        provider = spec.split("@", 1)[0]
        access = with_canonical_provider_envs(self.model_connection)
        raw_env = dict(access.env)
        base_url = access.execution_base_url or access.user_supplied_base_url
        if base_url is None and self.options.base_url:
            base_url = self.options.base_url
        api_key = access.api_key
        if api_key is None:
            for name in _PROVIDER_KEY_CANDIDATES[provider]:
                value = (
                    raw_env.get(name)
                    or self._extra_env.get(name)
                    or os.environ.get(name)
                )
                if value:
                    api_key = value
                    break
        env: dict[str, str] = {}
        if api_key:
            env[_PROVIDER_KEY_ENV[provider]] = api_key
        elif base_url is None:
            raise ValueError(
                f"no API key available for provider {provider!r}: set "
                f"{_PROVIDER_KEY_ENV[provider]} "
                "(or pass --base-url for a keyless endpoint)"
            )
        if provider == "google":
            for name in (
                "GOOGLE_APPLICATION_CREDENTIALS",
                "GOOGLE_CLOUD_PROJECT",
                "GOOGLE_CLOUD_LOCATION",
            ):
                if raw_env.get(name):
                    env[name] = raw_env[name]
        if base_url:
            env[_PROVIDER_BASE_URL_ENV[provider]] = base_url
        return spec, env, base_url

    @override
    async def install(self, environment: BaseEnvironment) -> None:
        wheel = self._resolve_wheel()
        await self.ensure_system_dependencies(environment, ("curl",))
        sake_dir = self._sake_dir()
        remote_wheel = (sake_dir / wheel.name).as_posix()
        await self.exec_as_agent(
            environment,
            command=f"mkdir -p {shlex.quote(sake_dir.as_posix())}",
        )
        await environment.upload_file(wheel, remote_wheel)
        await self.exec_as_root(
            environment,
            command=f"chmod a+r {shlex.quote(remote_wheel)}",
        )
        await self.exec_as_agent(
            environment,
            command=(
                "set -euo pipefail; "
                "command -v uv >/dev/null 2>&1 || "
                "curl -LsSf https://astral.sh/uv/install.sh | sh; "
                'if [ -f "$HOME/.local/bin/env" ]; then . "$HOME/.local/bin/env"; fi; '
                f"uv tool install --python 3.12 --force {shlex.quote(remote_wheel)} && "
                'export PATH="$HOME/.local/bin:$PATH"; sake --version'
            ),
        )

    @override
    @with_prompt_template
    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        spec, connection_env, base_url = self._model_spec_and_env()
        sake_dir = self._sake_dir()
        prompt_path = sake_dir / "prompt.txt"
        report_path = sake_dir / "report.json"
        tape_path = sake_dir / "session.jsonl"
        home = sake_dir / "sake-home"
        skills = sake_dir / "empty-skills"
        artifacts = sake_dir / "sake-artifacts"
        for directory in (sake_dir, home, skills, artifacts):
            await self.exec_as_agent(
                environment,
                command=f"mkdir -p {shlex.quote(directory.as_posix())}",
            )
        with tempfile.TemporaryDirectory(prefix="harbor-sake-prompt-") as temp_dir:
            local_prompt = Path(temp_dir) / "prompt.txt"
            local_prompt.write_text(instruction, encoding="utf-8")
            await environment.upload_file(local_prompt, prompt_path.as_posix())
        await self.exec_as_root(
            environment,
            command=f"chmod a+r {shlex.quote(prompt_path.as_posix())}",
        )
        env: dict[str, str] = {
            **connection_env,
            "SAKE_HOME": home.as_posix(),
            "SAKE_GLOBAL_SKILLS": skills.as_posix(),
            "SAKE_ARTIFACT_DIR": artifacts.as_posix(),
        }
        args = [
            "sake",
            "exec",
            "--prompt-file",
            prompt_path.as_posix(),
            "--model",
            spec,
        ]
        if base_url:
            args += ["--base-url", base_url]
        if self.options.reasoning_effort:
            args += ["--reasoning", self.options.reasoning_effort]
        if self.options.tools:
            args += ["--tools", self.options.tools]
        if self.options.max_steps is not None:
            args += ["--max-steps", str(self.options.max_steps)]
        args += [
            "--codemode",
            self.options.codemode,
            "--context-mode",
            self.options.context_mode,
        ]
        if self.options.timeout_seconds is not None:
            args += ["--timeout", str(self.options.timeout_seconds)]
        args += [
            "--report-out",
            report_path.as_posix(),
            "--tape-out",
            tape_path.as_posix(),
        ]
        log_path = (sake_dir / "sake-exec.txt").as_posix()
        command = (
            'export PATH="$HOME/.local/bin:$PATH"; '
            "unset SAKE_GLOBAL_MEMORY SAKE_MAX_STEPS; "
            f"{shlex.join(args)} 2>&1 | tee {shlex.quote(log_path)}"
        )
        await self.exec_as_agent(environment, command=command, env=env)

    def _secrets(self) -> list[str]:
        values: list[str] = []

        def add(value: Any) -> None:
            if isinstance(value, str) and value and value not in values:
                values.append(value)

        sources: list[Mapping[str, str]] = []
        try:
            add(self.model_connection.api_key)
            sources.append(self.model_connection.env)
        except Exception:
            pass
        try:
            access = with_canonical_provider_envs(self.model_connection)
            add(access.api_key)
            sources.append(access.env)
        except Exception:
            pass
        try:
            spec, forwarded_env, _base_url = self._model_spec_and_env()
            provider = spec.split("@", 1)[0]
            add(forwarded_env.get(_PROVIDER_KEY_ENV.get(provider, "")))
        except Exception:
            pass
        names = set(_SECRET_ENV_NAMES) | set(_ALL_KEY_CANDIDATES)
        names.add("GOOGLE_GENERATIVE_AI_API_KEY")
        extra_env = getattr(self, "_extra_env", None)
        if isinstance(extra_env, Mapping):
            sources.append(extra_env)
        sources.append(os.environ)
        for source in sources:
            for name in names:
                add(source.get(name))
        return values

    @override
    def populate_context_post_run(self, context: AgentContext) -> None:
        sake_dir = self.logs_dir / "sake"
        tape_path = sake_dir / "session.jsonl"
        report_path = sake_dir / "report.json"
        report: dict[str, Any] | None = None
        if report_path.exists():
            try:
                loaded = json.loads(report_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    report = loaded
            except (OSError, json.JSONDecodeError):
                report = None
        if report is not None:
            summary = report
        elif tape_path.exists():
            summary = rebuild_summary_from_tape(tape_path)
        else:
            context.metadata = {
                "exit_reason": "missing",
                "cost_complete": False,
                "modes": {},
            }
            return
        trajectory = tape_to_trajectory(
            tape_path if tape_path.exists() else None,
            report,
            model_name=summary.get("model")
            if isinstance(summary.get("model"), str)
            else None,
            sake_version=(
                summary.get("sake_version")
                if isinstance(summary.get("sake_version"), str)
                else None
            ),
            reasoning_effort=self.options.reasoning_effort
            if self.options is not None
            else None,
            secrets=self._secrets(),
        )
        try:
            write_trajectory(self.logs_dir / "trajectory.json", trajectory)
        except OSError as exc:
            self.logger.debug(f"Failed to write Sake trajectory: {exc}")
        usage = summary.get("usage") if isinstance(summary.get("usage"), dict) else {}
        total_input = total_cache_read = total_cache_write = total_output = 0
        for bucket in usage.values():
            if not isinstance(bucket, dict):
                continue
            total_input += int(bucket.get("input") or 0)
            total_cache_read += int(bucket.get("cache_read") or 0)
            total_cache_write += int(bucket.get("cache_write") or 0)
            total_output += int(bucket.get("output") or 0)
        cost_complete = bool(summary.get("cost_complete"))
        cost = summary.get("cost_usd") if cost_complete else None
        context.n_input_tokens = total_input
        context.n_cache_tokens = total_cache_read
        context.n_output_tokens = total_output
        context.cost_usd = float(cost) if isinstance(cost, int | float) else None
        entries: list[dict[str, Any]] = []
        if tape_path.exists():
            _meta, entries, _partial = parse_tape(tape_path)
        by_model = summary.get("usage_by_model")
        if not isinstance(by_model, dict) or report is not None:
            by_model = per_model_usage(
                entries,
                summary,
                report_present=report is not None,
            )
        if isinstance(by_model, dict) and by_model:
            context.model_usage = {
                model: ModelUsage(
                    n_input_tokens=int(bucket.get("input") or 0),
                    n_cache_tokens=int(bucket.get("cache_read") or 0),
                    n_output_tokens=int(bucket.get("output") or 0),
                    cost_usd=float(bucket["cost_usd"])
                    if cost_complete and bucket.get("cost_complete")
                    else None,
                )
                for model, bucket in by_model.items()
                if isinstance(bucket, dict)
            } or None
        context.metadata = {
            "exit_reason": summary.get("exit_reason"),
            "cost_complete": cost_complete,
            "modes": summary.get("modes") or {},
            "sake_version": summary.get("sake_version"),
            "partial_tape": bool(
                trajectory.get("final_metrics", {}).get("extra", {}).get("partial_tape")
            ),
            "cache_write_tokens": total_cache_write,
            "usage_by_source": usage,
        }

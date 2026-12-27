"""Local Operations backend for core tools."""

from __future__ import annotations

import asyncio
import shlex
from contextlib import suppress
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from sake.agent.tools.types import ToolContext, ToolExecutionError, ToolOutput
from sake.capability.jobs import LocalJobManager
from sake.capability.sandbox import (
    ElevationHook,
    ElevationRequest,
    SandboxBackend,
    SandboxDenial,
    SandboxDeniedError,
    SandboxError,
    SandboxOutcome,
    SandboxPolicy,
    SandboxStatus,
    resolve_sandbox_backend,
)
from sake.capability.tools.bash import BashDetach, bash_tool
from sake.capability.tools.io import (
    ActiveModelFn,
    ImageQuestionFn,
    edit_tool,
    read_tool,
    write_tool,
)
from sake.capability.tools.read_query import strip_read_selector
from sake.capability.tools.schemas import BashInput, EditInput, ReadInput, WriteInput
from sake.capability.tools.shell import resolve_shell
from sake.capability.tools.utils import coerce_input, resolve_path

_OUTPUT_STREAMS = ("stdout", "stderr")


class LocalOperations:
    """Local filesystem and process backend for the core tools.

    ``bash`` runs unisolated unless ``sandbox_policy`` is given. With a policy
    the command runs inside an OS sandbox and a refusal surfaces as a
    :class:`~sake.agent.tools.types.ToolExecutionError` whose
    ``metadata["sandbox"]`` is a :class:`~sake.capability.sandbox.SandboxOutcome`.
    When ``elevation_hook`` approves, the refused command instead runs
    unsandboxed exactly once, and the outcome records the refusal it answered.
    An injected ``sandbox_backend`` is used as given and is never probed.
    """

    def __init__(
        self,
        workspace: Path | str | None = None,
        *,
        sandbox_policy: SandboxPolicy | None = None,
        sandbox_backend: SandboxBackend | None = None,
        elevation_hook: ElevationHook | None = None,
        job_manager: LocalJobManager | None = None,
        job_owner_id: str = "default",
        image_question_fn: ImageQuestionFn | None = None,
        active_model_fn: ActiveModelFn | None = None,
    ) -> None:
        self.root = Path(workspace) if workspace is not None else Path.cwd()
        self._sandbox_policy = sandbox_policy
        self._sandbox_backend = sandbox_backend
        self._elevation_hook = elevation_hook
        self._resolved_backend: SandboxBackend | None = None
        self._job_manager = job_manager
        self._job_owner_id = job_owner_id
        self._image_question_fn = image_question_fn
        self._active_model_fn = active_model_fn
        self._active_detach_events: list[asyncio.Event] = []

    def bind_vision_delegate(
        self,
        *,
        image_question_fn: ImageQuestionFn | None = None,
        active_model_fn: ActiveModelFn | None = None,
    ) -> None:
        """Attach runtime vision callbacks after the owning AgentSession exists."""
        self._image_question_fn = image_question_fn
        self._active_model_fn = active_model_fn

    def background_active_bash(self) -> bool:
        """Signal the latest running foreground bash command to detach to jobs."""
        if self._job_manager is None:
            return False
        for event in reversed(self._active_detach_events):
            if not event.is_set():
                event.set()
                return True
        return False

    async def _run_bash(
        self,
        data: BashInput,
        context: ToolContext | None,
        *,
        display_cmd: str | None = None,
    ) -> ToolOutput:
        manager = self._job_manager
        if manager is None:
            return await bash_tool(data, context=context)
        event = asyncio.Event()
        self._active_detach_events.append(event)

        async def _adopt(
            proc: asyncio.subprocess.Process, cmd: str, initial: bytes
        ) -> Any:
            return await manager.adopt(
                proc,
                display_cmd or cmd,
                owner_id=self._job_owner_id,
                initial_output=initial,
            )

        try:
            return await bash_tool(
                data,
                context=context,
                detach=BashDetach(event=event, adopt=_adopt),
            )
        finally:
            with suppress(ValueError):
                self._active_detach_events.remove(event)

    async def read(self, input_data: BaseModel) -> ToolOutput:
        data = coerce_input(input_data, ReadInput)
        raw = data.path
        base = strip_read_selector(raw, root=self.root)
        suffix = raw[len(base) :]
        resolved = f"{resolve_path(self.root, base)}{suffix}"
        return await read_tool(
            data.model_copy(update={"path": resolved}),
            image_question_fn=self._image_question_fn,
            active_model_fn=self._active_model_fn,
        )

    async def write(self, input_data: BaseModel) -> ToolOutput:
        data = coerce_input(input_data, WriteInput)
        return await write_tool(
            data.model_copy(update={"path": resolve_path(self.root, data.path)})
        )

    async def edit(self, input_data: BaseModel) -> ToolOutput:
        data = coerce_input(input_data, EditInput)
        return await edit_tool(
            data.model_copy(update={"path": resolve_path(self.root, data.path)})
        )

    async def bash(
        self,
        input_data: BaseModel,
        context: ToolContext | None = None,
    ) -> ToolOutput:
        data = coerce_input(input_data, BashInput)
        cwd = resolve_path(self.root, data.cwd) if data.cwd else str(self.root)
        data = data.model_copy(update={"cwd": cwd})
        if self._sandbox_policy is None:
            return await self._run_bash(data, context)
        return await self._bash_sandboxed(data, self._sandbox_policy, context)

    async def _bash_sandboxed(
        self,
        data: BashInput,
        policy: SandboxPolicy,
        context: ToolContext | None,
    ) -> ToolOutput:
        backend: SandboxBackend | None = None
        try:
            if policy.needs_isolation:
                backend = await self._resolve_backend(policy)
                if backend is not None:
                    return await self._run_isolated(data, policy, backend, context)
            return _tagged(
                await self._run_bash(data, context),
                data,
                policy,
                None,
                "unsandboxed",
                None,
            )
        except SandboxError as exc:
            return await self._escalate(data, policy, backend, exc.denial, context)

    async def _run_isolated(
        self,
        data: BashInput,
        policy: SandboxPolicy,
        backend: SandboxBackend,
        context: ToolContext | None,
    ) -> ToolOutput:
        wrapped = await backend.wrap([resolve_shell(), "-c", data.cmd], policy)
        isolated = data.model_copy(update={"cmd": shlex.join(wrapped)})
        output = await self._run_bash(isolated, context, display_cmd=data.cmd)
        if output.metadata.get("background"):
            return _tagged(output, data, policy, backend, "sandboxed", None)
        denial = await _diagnose(
            backend, output, policy, cwd=Path(data.cwd) if data.cwd else None
        )
        if denial is not None:
            raise SandboxDeniedError(denial)
        return _tagged(output, data, policy, backend, "sandboxed", None)

    async def _escalate(
        self,
        data: BashInput,
        policy: SandboxPolicy,
        backend: SandboxBackend | None,
        denial: SandboxDenial,
        context: ToolContext | None,
    ) -> ToolOutput:
        # One bare run of the same command, only on an explicit yes. It repeats
        # whatever the refused attempt already completed inside the sandbox.
        hook = self._elevation_hook
        approved = hook is not None and await hook(
            ElevationRequest(command=data.cmd, denial=denial)
        )
        if not approved:
            raise ToolExecutionError(
                denial.summary,
                metadata={"sandbox": _outcome(policy, backend, "denied", denial)},
            )
        return _tagged(
            await self._run_bash(data, context),
            data,
            policy,
            backend,
            "elevated",
            denial,
        )

    async def _resolve_backend(self, policy: SandboxPolicy) -> SandboxBackend | None:
        if self._sandbox_backend is not None:
            return self._sandbox_backend
        if self._resolved_backend is None:
            self._resolved_backend = await resolve_sandbox_backend(policy)
        return self._resolved_backend


async def _diagnose(
    backend: SandboxBackend,
    output: ToolOutput,
    policy: SandboxPolicy,
    *,
    cwd: Path | None = None,
) -> SandboxDenial | None:
    exit_code = output.metadata.get("exit_code")
    if exit_code in (0, None):
        return None
    transcript = "\n".join(
        str(output.metadata.get(stream, "")) for stream in _OUTPUT_STREAMS
    )
    return await backend.diagnose(
        transcript, returncode=exit_code, policy=policy, cwd=cwd
    )


def _outcome(
    policy: SandboxPolicy,
    backend: SandboxBackend | None,
    status: SandboxStatus,
    denial: SandboxDenial | None,
) -> dict[str, object]:
    outcome = SandboxOutcome(
        mode=policy.mode,
        status=status,
        backend=backend.name if backend is not None else None,
        denial=denial,
    )
    return outcome.model_dump(mode="json")


def _tagged(
    output: ToolOutput,
    data: BashInput,
    policy: SandboxPolicy,
    backend: SandboxBackend | None,
    status: SandboxStatus,
    denial: SandboxDenial | None,
) -> ToolOutput:
    metadata = {
        **output.metadata,
        "cmd": data.cmd,
        "sandbox": _outcome(policy, backend, status, denial),
    }
    return output.model_copy(update={"metadata": metadata})

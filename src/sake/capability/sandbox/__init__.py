"""OS-level command sandboxing: policy, backends, and denial diagnosis."""

from sake.capability.sandbox.base import (
    PROBE_COMMAND,
    ProbeResult,
    SandboxBackend,
    SandboxOutcome,
    SandboxRunner,
    SandboxStatus,
    platform_backends,
    resolve_sandbox_backend,
    run_probe,
)
from sake.capability.sandbox.bwrap import BwrapBackend, build_bwrap_args
from sake.capability.sandbox.diagnostics import bwrap_denial, seatbelt_denial
from sake.capability.sandbox.policy import (
    NO_BACKEND,
    SANDBOX_DENIED,
    ElevationHook,
    ElevationRequest,
    SandboxDenial,
    SandboxDenialKind,
    SandboxDeniedError,
    SandboxError,
    SandboxMode,
    SandboxPolicy,
    SandboxUnavailableError,
)
from sake.capability.sandbox.seatbelt import (
    SeatbeltBackend,
    build_seatbelt_profile,
)

__all__ = [
    "NO_BACKEND",
    "PROBE_COMMAND",
    "SANDBOX_DENIED",
    "BwrapBackend",
    "ElevationHook",
    "ElevationRequest",
    "ProbeResult",
    "SandboxBackend",
    "SandboxDenial",
    "SandboxDenialKind",
    "SandboxDeniedError",
    "SandboxError",
    "SandboxMode",
    "SandboxOutcome",
    "SandboxPolicy",
    "SandboxRunner",
    "SandboxStatus",
    "SandboxUnavailableError",
    "SeatbeltBackend",
    "build_bwrap_args",
    "build_seatbelt_profile",
    "bwrap_denial",
    "platform_backends",
    "resolve_sandbox_backend",
    "run_probe",
    "seatbelt_denial",
]

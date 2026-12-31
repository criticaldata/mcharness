"""MIT Critical Data Harness (mcharness).

General-purpose five-wall benchmark isolation, fail-closed DUA/egress
enforcement, host-side OpenAI-compatible interception, token-level
prompt-injection separation, verified hardware routing, and reproducible
provenance for LLM and clinical AI evaluations.

See ``mcharness.runner`` for project-agnostic execution (``run_command_isolated``)
and ``mcharness.judgemaxxing`` / ``mcharness.h5b`` for the worked-out
``criticaldata/judgemaxxing`` benchmark integration.
"""

from __future__ import annotations

from mcharness.config import (
    DatasetTier,
    IsolationProfile,
    MountSpec,
    NetworkPolicy,
    SandboxBackend,
    settings_fingerprint,
)
from mcharness.hardware import (
    HARDWARE_FLEET,
    HardwareProfile,
    get_hardware_profile,
    require_orcd_host_for_tier,
    select_hardware_for_arm,
    validate_hardware_for_run,
)
from mcharness.provenance import (
    scan_export_file,
    scan_for_phi_and_ids,
    verify_gate0_no_future,
    write_id_free_json,
)
from mcharness.proxy import (
    HostInterceptionProxy,
    InterceptionRequest,
    InterceptionResponse,
    TraceRecord,
)
from mcharness.renderer import ChannelItem, InjectionSafeRenderer, RenderedTurn
from mcharness.runner import build_generic_profile, run_command_isolated
from mcharness.sandbox import SandboxExecResult, SandboxRunner

__version__ = "0.1.0.post4"

__all__ = [
    "__version__",
    "ChannelItem",
    "DatasetTier",
    "HARDWARE_FLEET",
    "HardwareProfile",
    "HostInterceptionProxy",
    "InjectionSafeRenderer",
    "InterceptionRequest",
    "InterceptionResponse",
    "IsolationProfile",
    "MountSpec",
    "NetworkPolicy",
    "RenderedTurn",
    "SandboxBackend",
    "SandboxExecResult",
    "SandboxRunner",
    "TraceRecord",
    "build_generic_profile",
    "get_hardware_profile",
    "require_orcd_host_for_tier",
    "run_command_isolated",
    "scan_export_file",
    "scan_for_phi_and_ids",
    "select_hardware_for_arm",
    "settings_fingerprint",
    "validate_hardware_for_run",
    "verify_gate0_no_future",
    "write_id_free_json",
]

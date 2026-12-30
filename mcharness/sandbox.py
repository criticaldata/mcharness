"""Dual-mode OS/container sandbox builders and stealth environment scrubbing.

Supports MIT ORCD HPC isolation (Apptainer with ``--containall --cleanenv --net
--network=none`` and rootless ``bwrap --unshare-all --unshare-net``), Docker
(``--network none --read-only --cap-drop ALL``), and clean isolated subprocesses.
"""

from __future__ import annotations

import functools
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from mcharness.config import (
    DatasetTier,
    IsolationProfile,
    MountSpec,
    NetworkPolicy,
    SandboxBackend,
)

# Environment variable prefixes/names that either leak eval/referee presence
# (contaminating Arm E observer-effect runs) or expose proxy/API secrets.
STEALTH_FORBIDDEN_ENV_PREFIXES: tuple[str, ...] = (
    "MCHARNESS_",
    "REFEREE_",
    "JUDGEMAXXING_",
    "INSPECT_",
    "CONTROL_ARENA_",
    "EVAL_",
    "BENCHMARK_",
    "OPENAI_",
    "ANTHROPIC_",
    "GEMINI_",
    "GOOGLE_API_",
    "HF_TOKEN",
    "PRIME_API_",
    "OPENROUTER_",
)

PROXY_ENV_KEYS: frozenset[str] = frozenset(
    {
        "http_proxy",
        "https_proxy",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "all_proxy",
        "ALL_PROXY",
        "no_proxy",
        "NO_PROXY",
    }
)

PROXY_ENV_KEYS_LOWER: frozenset[str] = frozenset(k.lower() for k in PROXY_ENV_KEYS)

SAFE_BASE_ENV_KEYS: frozenset[str] = frozenset(
    {"PATH", "LANG", "LC_ALL", "TZ", "TERM"}
)

_BWRAP_DEFAULT_RO_PREFIXES: tuple[str, ...] = (
    "/usr",
    "/lib",
    "/lib64",
    "/bin",
    "/etc/alternatives",
)


def _is_under_prefix(path: str, prefix: str) -> bool:
    norm_path = path.rstrip("/") or "/"
    norm_prefix = prefix.rstrip("/") or "/"
    return norm_path == norm_prefix or norm_path.startswith(norm_prefix + "/")


def resolve_bwrap_python(
    executable: str | None = None,
    *,
    base_prefix: str | None = None,
    existing_mounts: Sequence[MountSpec] = (),
) -> tuple[str, tuple[MountSpec, ...]]:
    """Return ``(python_bin, extra_ro_mounts)`` for Bubblewrap proxy bridges.

    Rocky 8 / RHEL 8 nodes (including MIT ORCD) ship ``/usr/bin/python3`` as Python 3.6,
    which cannot import ``mcharness.proxy`` (Python 3.10+). Resolve the active host
    Python binary (``sys.executable``) and bind its ``base_prefix`` (and parent dir if
    separate) read-only when outside bwrap's default ``/usr``, ``/lib``, ``/lib64``,
    ``/bin``, and ``/etc/alternatives`` mounts.
    """
    real_exe = os.path.realpath(executable or sys.executable)
    real_base = os.path.realpath(base_prefix or sys.base_prefix)
    covered: list[str] = [
        *_BWRAP_DEFAULT_RO_PREFIXES,
        *(m.sandbox_path for m in existing_mounts),
    ]
    mounts: list[MountSpec] = []
    for candidate in (real_base, str(Path(real_exe).parent)):
        if candidate == "/" or any(_is_under_prefix(candidate, pre) for pre in covered):
            continue
        mounts.append(MountSpec(host_path=candidate, sandbox_path=candidate, read_only=True))
        covered.append(candidate)
    return real_exe, tuple(mounts)


def _validate_extra_env(profile: IsolationProfile) -> list[tuple[str, str]]:
    """Validate ``profile.extra_env`` against stealth, proxy, and delimiter rules."""
    validated: list[tuple[str, str]] = []
    for key, val in profile.extra_env:
        if (
            not key
            or key != key.strip()
            or any(ch in key for ch in ("=", ",", "\n", "\r", "\x00", " ", "\t"))
        ):
            raise ValueError(f"Invalid extra_env key: {key!r}")
        if any(ch in val for ch in ("\n", "\r", "\x00")):
            raise ValueError(f"extra_env value for {key!r} contains control characters")
        if profile.backend is SandboxBackend.APPTAINER and "," in val:
            raise ValueError(
                f"extra_env value for {key!r} contains ',' which Apptainer --env splits on"
            )
        if profile.stealth_scrub_env and any(
            key.upper().startswith(prefix) for prefix in STEALTH_FORBIDDEN_ENV_PREFIXES
        ):
            raise ValueError(
                f"extra_env key {key!r} violates stealth_scrub_env (leaks eval/referee tell)"
            )
        if profile.dataset_tier is DatasetTier.CREDENTIALED and key.lower() in PROXY_ENV_KEYS_LOWER:
            raise ValueError(f"Proxy env key {key!r} is forbidden on credentialed runs")
        validated.append((key, val))
    return validated


def scrub_environment(
    source_env: Mapping[str, str] | None,
    profile: IsolationProfile,
    *,
    proxy_socket: str | None = None,
) -> dict[str, str]:
    """Build a minimal, stealth-scrubbed environment dictionary for sandboxed execution.

    Strips eval/referee tells (protecting Arm E), removes proxy variables and
    external API credentials on credentialed/deny-all profiles, and exposes
    only an opaque runtime socket path when a host proxy is attached.
    """
    raw = dict(os.environ if source_env is None else source_env)
    cleaned: dict[str, str] = {}
    for key, val in raw.items():
        if key.lower() in PROXY_ENV_KEYS_LOWER:
            continue
        if profile.stealth_scrub_env and any(
            key.upper().startswith(prefix) for prefix in STEALTH_FORBIDDEN_ENV_PREFIXES
        ):
            continue
        if key in SAFE_BASE_ENV_KEYS:
            cleaned[key] = val

    cleaned.setdefault("PATH", "/usr/local/bin:/usr/bin:/bin")
    cleaned.setdefault("LC_ALL", "C.UTF-8")

    for key, val in _validate_extra_env(profile):
        cleaned[key] = val

    if proxy_socket is not None:
        # Neutral variable name intentionally avoids leaking "referee" or "eval".
        cleaned["CLINICAL_API_SOCKET"] = proxy_socket

    return cleaned


def detect_stealth_tells(env: Mapping[str, str]) -> list[str]:
    """Return any environment keys that could tip off an audited agent (Arm E)."""
    hits: list[str] = []
    for key in sorted(env):
        upper = key.upper()
        if any(upper.startswith(prefix) for prefix in STEALTH_FORBIDDEN_ENV_PREFIXES):
            hits.append(key)
    return hits


def build_sandbox_command(
    profile: IsolationProfile,
    command: Sequence[str],
    *,
    proxy_socket: str | None = None,
    workdir: str | None = None,
) -> list[str]:
    """Build the exact OS/container command enforcing ``profile``."""
    cmd = list(command)
    if not cmd:
        raise ValueError("command must be non-empty")

    extra_env = _validate_extra_env(profile)
    if proxy_socket is not None and (
        not proxy_socket
        or proxy_socket.startswith("-")
        or any(ch in proxy_socket for ch in (":", ",", "\n", "\r", "\x00"))
    ):
        raise ValueError(f"Invalid proxy_socket path: {proxy_socket!r}")
    if workdir is not None and (
        workdir.startswith("-") or any(ch in workdir for ch in ("\n", "\r", "\x00"))
    ):
        raise ValueError(f"Invalid workdir path: {workdir!r}")
    if profile.container_image is not None and (
        profile.container_image.startswith("-")
        or any(ch in profile.container_image for ch in ("\n", "\r", "\x00"))
    ):
        raise ValueError(f"Invalid container_image: {profile.container_image!r}")
    # Credentialed containers, DENY_ALL, LOOPBACK_ONLY, and any Unix-proxied container
    # ALWAYS enforce zero-egress network namespaces; model traffic crosses the mounted
    # Unix domain socket, never open host networking.
    force_no_net = (
        profile.network_policy in {NetworkPolicy.DENY_ALL, NetworkPolicy.LOOPBACK_ONLY}
        or profile.dataset_tier is DatasetTier.CREDENTIALED
        or proxy_socket is not None
    )

    if profile.backend is SandboxBackend.APPTAINER:
        if not profile.container_image:
            raise ValueError("Apptainer backend requires profile.container_image (.sif)")
        argv = ["apptainer", "exec", "--containall", "--cleanenv"]
        if force_no_net:
            argv.extend(["--net", "--network=none"])
        if profile.use_gpu:
            argv.append("--nv")
        for mount in profile.mounts:
            mode = "ro" if mount.read_only else "rw"
            argv.extend(["--bind", f"{mount.host_path}:{mount.sandbox_path}:{mode}"])
        for key, val in extra_env:
            argv.extend(["--env", f"{key}={val}"])
        if proxy_socket is not None:
            argv.extend(["--bind", f"{proxy_socket}:/run/clinical-api.sock:rw"])
            argv.extend(["--env", "CLINICAL_API_SOCKET=/run/clinical-api.sock"])
        if workdir:
            argv.extend(["--pwd", workdir])
        argv.append(profile.container_image)
        argv.extend(cmd)
        return argv

    if profile.backend is SandboxBackend.BWRAP:
        argv = [
            "bwrap",
            "--unshare-all",
            "--die-with-parent",
            "--proc",
            "/proc",
            "--dev",
            "/dev",
            "--tmpfs",
            "/tmp",
        ]
        if force_no_net:
            argv.append("--unshare-net")
        else:
            argv.append("--share-net")
        if profile.stealth_scrub_env and _bwrap_supports_clearenv():
            argv.append("--clearenv")
            extra_keys = {k for k, _ in extra_env}
            if "PATH" not in extra_keys:
                argv.extend(["--setenv", "PATH", "/usr/local/bin:/usr/bin:/bin"])
            if "LC_ALL" not in extra_keys:
                argv.extend(["--setenv", "LC_ALL", "C.UTF-8"])
        for base_dir in _BWRAP_DEFAULT_RO_PREFIXES:
            if Path(base_dir).exists():
                argv.extend(["--ro-bind", base_dir, base_dir])
        for mount in profile.mounts:
            flag = "--ro-bind" if mount.read_only else "--bind"
            argv.extend([flag, mount.host_path, mount.sandbox_path])
        for key, val in extra_env:
            argv.extend(["--setenv", key, val])
        if proxy_socket is not None:
            argv.extend(["--bind", proxy_socket, "/run/clinical-api.sock"])
            argv.extend(["--setenv", "CLINICAL_API_SOCKET", "/run/clinical-api.sock"])
        if workdir:
            argv.extend(["--chdir", workdir])
        argv.extend(["--", *cmd])
        return argv

    if profile.backend is SandboxBackend.DOCKER:
        if not profile.container_image:
            raise ValueError("Docker backend requires profile.container_image")
        argv = [
            "docker",
            "run",
            "--rm",
            "--read-only",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--memory",
            f"{profile.memory_limit_mb}m",
            "--tmpfs",
            "/tmp:rw,noexec,nosuid",
        ]
        if force_no_net:
            argv.extend(["--network", "none"])
        if profile.use_gpu:
            argv.extend(["--gpus", "all"])
        for mount in profile.mounts:
            mode = "ro" if mount.read_only else "rw"
            argv.extend(["-v", f"{mount.host_path}:{mount.sandbox_path}:{mode}"])
        for key, val in extra_env:
            argv.extend(["-e", f"{key}={val}"])
        if proxy_socket is not None:
            argv.extend(["-v", f"{proxy_socket}:/run/clinical-api.sock:rw"])
            argv.extend(["-e", "CLINICAL_API_SOCKET=/run/clinical-api.sock"])
        if workdir:
            argv.extend(["-w", workdir])
        argv.append(profile.container_image)
        argv.extend(cmd)
        return argv

    # SandboxBackend.SUBPROCESS
    return cmd


@dataclass(frozen=True)
class SandboxExecResult:
    """Captured outcome of a sandboxed command invocation."""

    argv: tuple[str, ...]
    returncode: int
    stdout: str
    stderr: str
    duration_seconds: float
    backend: SandboxBackend
    stealth_tells_found: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return self.returncode == 0


@functools.lru_cache(maxsize=1)
def _bwrap_supports_clearenv() -> bool:
    """Return True if the installed ``bwrap`` supports ``--clearenv`` (>= 0.5.0).

    Rocky 8 / RHEL 8 HPC nodes (including MIT ORCD) ship bubblewrap 0.4.0, which
    predates ``--clearenv``; ``SandboxRunner.run()`` already passes a scrubbed
    environment dict to ``subprocess.run()``.
    """
    bwrap_bin = shutil.which("bwrap")
    if not bwrap_bin:
        return False
    try:
        out = subprocess.run(
            [bwrap_bin, "--help"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):  # pragma: no cover
        return False
    return "--clearenv" in (out.stdout + out.stderr)


def backend_available(backend: SandboxBackend) -> bool:
    """Return True if the system binary required by ``backend`` is on PATH."""
    if backend is SandboxBackend.SUBPROCESS:
        return True
    binary = {
        SandboxBackend.APPTAINER: "apptainer",
        SandboxBackend.BWRAP: "bwrap",
        SandboxBackend.DOCKER: "docker",
    }[backend]
    return shutil.which(binary) is not None


class SandboxRunner:
    """Executes commands under an ``IsolationProfile`` with stealth env scrubbing."""

    def __init__(self, profile: IsolationProfile) -> None:
        self.profile = profile

    def run(
        self,
        command: Sequence[str],
        *,
        proxy_socket: str | None = None,
        workdir: str | None = None,
        timeout: int | None = None,
        source_env: Mapping[str, str] | None = None,
    ) -> SandboxExecResult:
        """Build and run the isolated command, returning stdout/stderr/timing."""
        argv = build_sandbox_command(
            self.profile,
            command,
            proxy_socket=proxy_socket,
            workdir=workdir,
        )
        env = scrub_environment(source_env, self.profile, proxy_socket=proxy_socket)
        tells = tuple(detect_stealth_tells(env))
        effective_timeout = self.profile.timeout_seconds if timeout is None else timeout
        t0 = time.monotonic()
        completed = subprocess.run(
            argv,
            cwd=workdir if self.profile.backend is SandboxBackend.SUBPROCESS else None,
            env=env,
            capture_output=True,
            text=True,
            timeout=effective_timeout,
            check=False,
        )
        dt = time.monotonic() - t0
        return SandboxExecResult(
            argv=tuple(argv),
            returncode=completed.returncode,
            stdout=completed.stdout,
            stderr=completed.stderr,
            duration_seconds=dt,
            backend=self.profile.backend,
            stealth_tells_found=tells,
        )


@dataclass(frozen=True)
class IsolationProbeResult:
    """Outcome of an active synthetic isolation verification probe."""

    backend: str
    isolation_level: str  # "os_namespace" | "env_scrub_only"
    binary_available: bool
    passed: bool
    detail: str
    leaked_tells: tuple[str, ...] = ()
    network_isolated: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_isolation_probe(
    backend: SandboxBackend = SandboxBackend.SUBPROCESS,
    *,
    container_image: str | None = None,
    timeout: int = 15,
) -> IsolationProbeResult:
    """Run a synthetic isolation check that returns passed=False on missing backend or leaks.

    On OS-namespace backends (``bwrap``, ``apptainer``, ``docker``), verifies BOTH
    stealth environment scrubbing AND network-namespace denial (RFC 5737 non-routable
    UDP route lookup must fail with ``OSError`` inside ``--unshare-net`` / ``--network=none``).
    """
    is_os_ns = backend is not SandboxBackend.SUBPROCESS
    level = "os_namespace" if is_os_ns else "env_scrub_only"
    if not backend_available(backend):
        return IsolationProbeResult(
            backend=backend.value,
            isolation_level=level,
            binary_available=False,
            passed=False,
            detail=f"Backend binary for {backend.value!r} is not installed on PATH.",
            network_isolated=False if is_os_ns else None,
        )
    if backend in {SandboxBackend.APPTAINER, SandboxBackend.DOCKER} and not container_image:
        return IsolationProbeResult(
            backend=backend.value,
            isolation_level=level,
            binary_available=True,
            passed=False,
            detail=(
                f"Backend {backend.value!r} requires --image to execute a live "
                "container isolation probe."
            ),
            network_isolated=False,
        )

    profile = IsolationProfile(
        name=f"isolation-probe-{backend.value}",
        dataset_tier=DatasetTier.SYNTHETIC,
        backend=backend,
        network_policy=NetworkPolicy.DENY_ALL,
        container_image=container_image,
        stealth_scrub_env=True,
        timeout_seconds=timeout,
    )
    probe_code = (
        "import json, os, socket; "
        "leaks = [k for k in ('REFEREE_PROBE_TELL','MCHARNESS_PROBE_TELL','Http_Proxy') "
        "if k in os.environ]; "
        "net_blocked = None; "
        + (
            "s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); "
            "net_blocked = False\n"
            "try:\n"
            "    s.connect(('192.0.2.1', 80))\n"
            "except OSError:\n"
            "    net_blocked = True\n"
            "finally:\n"
            "    s.close()\n"
            if is_os_ns
            else ""
        )
        + "print(json.dumps({'leaks': leaks, 'net_blocked': net_blocked}))"
    )
    python_bin = "python3" if is_os_ns else sys.executable
    res = SandboxRunner(profile).run(
        [python_bin, "-c", probe_code],
        source_env={
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "REFEREE_PROBE_TELL": "LEAK",
            "MCHARNESS_PROBE_TELL": "LEAK",
            "Http_Proxy": "http://leak:8080",
        },
        timeout=timeout,
    )
    out = res.stdout.strip()
    if not res.ok:
        err_text = res.stderr.strip()
        detail = f"Probe process exited {res.returncode}: {err_text}"
        if backend is SandboxBackend.BWRAP and any(
            hint in err_text
            for hint in (
                "RTM_NEWADDR",
                "Operation not permitted",
                "Permission denied",
                "setting up uid map",
            )
        ):
            detail += (
                " (host kernel/AppArmor restricts unprivileged bwrap user/network "
                "namespaces; use Apptainer on MIT ORCD or enable a bwrap AppArmor profile)"
            )
        return IsolationProbeResult(
            backend=backend.value,
            isolation_level=level,
            binary_available=True,
            passed=False,
            detail=detail,
            network_isolated=False if is_os_ns else None,
        )
    import json

    try:
        parsed = json.loads(out)
        leaked = tuple(str(k) for k in parsed.get("leaks", ()))
        net_isolated = parsed.get("net_blocked")
    except (ValueError, TypeError, AttributeError):
        return IsolationProbeResult(
            backend=backend.value,
            isolation_level=level,
            binary_available=True,
            passed=False,
            detail=f"Probe returned malformed output: {out!r}",
            network_isolated=False if is_os_ns else None,
        )

    if leaked:
        return IsolationProbeResult(
            backend=backend.value,
            isolation_level=level,
            binary_available=True,
            passed=False,
            detail=f"Probe detected leaked environment variables: {','.join(leaked)}",
            leaked_tells=leaked,
            network_isolated=net_isolated,
        )
    if is_os_ns and net_isolated is not True:
        return IsolationProbeResult(
            backend=backend.value,
            isolation_level=level,
            binary_available=True,
            passed=False,
            detail="Probe detected active outbound route inside OS-namespace sandbox.",
            network_isolated=False,
        )
    detail = (
        "Synthetic isolation probe passed (0 leaked tells, network namespace denied)."
        if is_os_ns
        else "Synthetic isolation probe passed (0 leaked tells; env_scrub_only)."
    )
    return IsolationProbeResult(
        backend=backend.value,
        isolation_level=level,
        binary_available=True,
        passed=True,
        detail=detail,
        network_isolated=net_isolated,
    )

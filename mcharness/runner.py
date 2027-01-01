"""Project-agnostic isolated benchmark runner built on mcharness core primitives.

Use ``run_command_isolated()`` (or the ``mcharness run`` CLI subcommand) to run
any LLM evaluation, agent harness, or script under five-wall isolation without
coupling to a specific benchmark repository.
"""

from __future__ import annotations

import os
import secrets
import shlex
import tempfile
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from mcharness.config import (
    DatasetTier,
    IsolationProfile,
    MountSpec,
    NetworkPolicy,
    SandboxBackend,
    settings_fingerprint,
)
from mcharness.hardware import (
    get_hardware_profile,
    require_orcd_host_for_tier,
    validate_hardware_for_run,
)
from mcharness.provenance import (
    ExecutionMetadata,
    compute_container_digest,
    resolve_git_sha,
    write_id_free_json,
)
from mcharness.proxy import HostInterceptionProxy, make_openai_http_upstream
from mcharness.sandbox import (
    _BWRAP_BASE_DIRS,
    SandboxExecResult,
    SandboxRunner,
    _path_covered_by_roots,
    resolve_bridge_python_for_backend,
)


def build_generic_profile(
    *,
    name: str = "mcharness-run",
    tier: DatasetTier = DatasetTier.SYNTHETIC,
    backend: SandboxBackend | None = None,
    hardware: str | None = None,
    container_image: str | None = None,
    mounts: Sequence[MountSpec] = (),
    extra_env: Sequence[tuple[str, str]] = (),
    timeout_seconds: int = 3600,
    allow_remote_api: bool = False,
    allowed_hosts: Sequence[str] = (),
    capture_logprobs: bool = True,
) -> IsolationProfile:
    """Build and validate a project-agnostic ``IsolationProfile``.

    Enforces fail-closed hardware and DUA tier rules:
    - ``DatasetTier.CREDENTIALED`` defaults to ``SandboxBackend.APPTAINER``,
      forbids remote egress, and refuses non-institutional hardware profiles.
    - ``DatasetTier.OPEN_ACCESS`` and ``DatasetTier.SYNTHETIC`` default to
      ``SandboxBackend.SUBPROCESS`` unless a container backend is requested.
    """
    if hardware is not None:
        hw = get_hardware_profile(hardware)
        validate_hardware_for_run(hw, dataset_tier=tier)

    effective_backend = backend or (
        SandboxBackend.APPTAINER if tier is DatasetTier.CREDENTIALED else SandboxBackend.SUBPROCESS
    )
    policy = NetworkPolicy.ALLOWLIST if allow_remote_api else NetworkPolicy.DENY_ALL
    return IsolationProfile(
        name=name,
        dataset_tier=tier,
        backend=effective_backend,
        network_policy=policy,
        allow_remote_patient_data=(allow_remote_api and tier is DatasetTier.OPEN_ACCESS),
        allowed_hosts=tuple(allowed_hosts) if allow_remote_api else (),
        container_image=container_image,
        mounts=tuple(mounts),
        extra_env=tuple(extra_env),
        timeout_seconds=timeout_seconds,
        capture_logprobs=capture_logprobs,
    )


def _rewrite_proxy_args(
    command: Sequence[str],
    *,
    upstream_url: str,
    proxy_url: str,
) -> list[str]:
    """Substitute ``{proxy_url}`` placeholders or matching ``upstream_url`` args."""
    rewritten: list[str] = []
    for token in command:
        if "{proxy_url}" in token:
            rewritten.append(token.replace("{proxy_url}", proxy_url))
        elif token == upstream_url:
            rewritten.append(proxy_url)
        else:
            rewritten.append(token)
    return rewritten


def run_command_isolated(
    command: Sequence[str],
    *,
    name: str = "mcharness-run",
    tier: DatasetTier = DatasetTier.SYNTHETIC,
    backend: SandboxBackend | None = None,
    hardware: str | None = None,
    container_image: str | None = None,
    mounts: Sequence[MountSpec] = (),
    workdir: str | None = None,
    timeout: int = 300,
    allow_remote_api: bool = False,
    allowed_hosts: Sequence[str] = (),
    with_proxy: bool = False,
    anthropic_messages: bool = False,
    upstream_url: str | None = None,
    proxy_port: int = 18080,
    top_logprobs: int = 5,
    return_token_ids: bool = False,
    trace_out: str | Path | None = None,
    cache_path: str | Path | None = None,
    cache_tag: str | None = None,
    meta_out: str | Path | None = None,
) -> tuple[SandboxExecResult, ExecutionMetadata]:
    """Run an arbitrary command under mcharness isolation with optional proxy & provenance.

    When ``with_proxy=True``, starts a host-side ``HostInterceptionProxy`` in front of
    ``upstream_url`` (loopback HTTP on ``subprocess``; Unix socket + in-sandbox loopback
    bridge on container backends), replaces any ``{proxy_url}`` placeholder or literal
    ``upstream_url`` in ``command``, and exposes ``LOCAL_API_BASE_URL`` inside the
    stealth-scrubbed environment.
    """
    cmd_list = [str(part) for part in command]
    if not cmd_list:
        raise ValueError("run_command_isolated requires a non-empty command")

    effective_mounts = list(mounts)
    resolved_backend = backend or (
        SandboxBackend.APPTAINER if tier is DatasetTier.CREDENTIALED else SandboxBackend.SUBPROCESS
    )
    if workdir and resolved_backend is SandboxBackend.BWRAP:
        workdir_abs = os.path.abspath(workdir)
        if Path(workdir_abs).exists():
            covered = [*_BWRAP_BASE_DIRS, *(m.sandbox_path for m in effective_mounts)]
            if not _path_covered_by_roots(workdir_abs, covered):
                effective_mounts.append(
                    MountSpec(host_path=workdir_abs, sandbox_path=workdir_abs, read_only=True)
                )

    profile = build_generic_profile(
        name=name,
        tier=tier,
        backend=backend,
        hardware=hardware,
        container_image=container_image,
        mounts=effective_mounts,
        timeout_seconds=timeout,
        allow_remote_api=allow_remote_api,
        allowed_hosts=allowed_hosts,
        capture_logprobs=(top_logprobs > 0),
    )

    if anthropic_messages and not with_proxy:
        raise ValueError("anthropic_messages requires --with-proxy")

    if with_proxy:
        if not upstream_url:
            raise ValueError("--with-proxy requires --upstream <URL>")
        if isinstance(proxy_port, bool) or not isinstance(proxy_port, int) or not (
            0 <= proxy_port <= 65535
        ):
            raise ValueError(f"proxy_port must be an integer in 0..65535, got {proxy_port!r}")
        profile.validate_endpoint(upstream_url)
        if profile.backend is not SandboxBackend.SUBPROCESS and profile.mounts:
            mounted_host_roots = [os.path.realpath(m.host_path) for m in profile.mounts]
            for label, artifact in (("cache_path", cache_path), ("trace_out", trace_out)):
                if artifact is not None:
                    art_real = os.path.realpath(str(artifact))
                    if _path_covered_by_roots(art_real, mounted_host_roots):
                        raise ValueError(
                            f"Host proxy {label} ({artifact}) must reside outside "
                            "sandbox-mounted directories so evaluated code cannot read host logs."
                        )

    require_orcd_host_for_tier(tier)
    if tier is DatasetTier.CREDENTIALED and profile.backend is SandboxBackend.SUBPROCESS:
        raise PermissionError(
            "Credentialed clinical datasets forbid unisolated SUBPROCESS execution; "
            "use Apptainer, Bubblewrap, or Docker with zero egress."
        )

    if with_proxy:
        assert upstream_url is not None
        client_token = "local_" + secrets.token_urlsafe(32) if anthropic_messages else None

        def proxy_env(proxy_url: str) -> tuple[tuple[str, str], ...]:
            env = (*profile.extra_env, ("LOCAL_API_BASE_URL", proxy_url))
            if client_token is not None:
                env += (
                    ("ANTHROPIC_BASE_URL", proxy_url.removesuffix("/v1")),
                    ("ANTHROPIC_API_KEY", client_token),
                )
            return env

        upstream_fn = make_openai_http_upstream(
            upstream_url,
            inject_top_logprobs=top_logprobs or None,
            inject_return_token_ids=return_token_ids,
        )
        with HostInterceptionProxy(
            profile,
            upstream=upstream_fn,
            cache_path=cache_path,
            cache_scope={
                "inject_top_logprobs": top_logprobs or None,
                "inject_return_token_ids": bool(return_token_ids),
            },
            cache_tag=cache_tag,
        ) as proxy:
            if profile.backend is SandboxBackend.SUBPROCESS:
                bind_port = proxy_port if proxy_port >= 0 else 0
                host, bound_port = proxy.start_http_server(
                    "127.0.0.1",
                    bind_port,
                    upstream_base_url=upstream_url,
                    trace_out=trace_out,
                    inject_top_logprobs=top_logprobs or None,
                    inject_return_token_ids=return_token_ids,
                    client_auth_token=client_token,
                )
                proxy_url = f"http://{host}:{bound_port}/v1"
                proxied_cmd = _rewrite_proxy_args(
                    cmd_list, upstream_url=upstream_url, proxy_url=proxy_url
                )
                run_profile = replace(
                    profile,
                    extra_env=proxy_env(proxy_url),
                )
                result = SandboxRunner(run_profile).run(
                    proxied_cmd, workdir=workdir, timeout=timeout
                )
            else:
                mcharness_root = str(Path(__file__).resolve().parents[1])
                bridge_port = proxy_port if proxy_port > 0 else 18080
                proxy_url = f"http://127.0.0.1:{bridge_port}/v1"
                with tempfile.TemporaryDirectory(prefix="clinical_proxy_") as tmpdir:
                    host_sock = Path(tmpdir) / "clinical-api.sock"
                    proxy.start_unix_http_server(
                        host_sock,
                        upstream_base_url=upstream_url,
                        trace_out=trace_out,
                        inject_top_logprobs=top_logprobs or None,
                        inject_return_token_ids=return_token_ids,
                        client_auth_token=client_token,
                    )
                    proxied_cmd = _rewrite_proxy_args(
                        cmd_list, upstream_url=upstream_url, proxy_url=proxy_url
                    )
                    quoted_cmd = " ".join(shlex.quote(arg) for arg in proxied_cmd)
                    bridge_py, bridge_mounts = resolve_bridge_python_for_backend(
                        profile.backend, profile.mounts
                    )
                    quoted_bridge_py = shlex.quote(bridge_py)
                    bridge_script = (
                        "export PYTHONPATH=/opt/runtime_bridge${PYTHONPATH:+:$PYTHONPATH}; "
                        f"{quoted_bridge_py} -m mcharness.proxy "
                        "--bridge-socket /run/clinical-api/clinical-api.sock "
                        f"--port {bridge_port} & "
                        "BRIDGE_PID=$!; "
                        'trap \'kill "$BRIDGE_PID" 2>/dev/null || true\' EXIT; '
                        f'{quoted_bridge_py} -c "import socket, sys, time\n'
                        "end = time.time() + 5.0\n"
                        "while time.time() < end:\n"
                        "  try:\n"
                        f"    s = socket.create_connection(('127.0.0.1', {bridge_port}), 0.2)\n"
                        "    s.close()\n"
                        "    sys.exit(0)\n"
                        "  except OSError:\n"
                        "    time.sleep(0.05)\n"
                        'sys.exit(1)" && '
                        f"{quoted_cmd}"
                    )
                    container_profile = replace(
                        profile,
                        network_policy=NetworkPolicy.DENY_ALL,
                        allow_remote_patient_data=False,
                        allowed_hosts=(),
                        mounts=(
                            *profile.mounts,
                            *bridge_mounts,
                            MountSpec(
                                host_path=mcharness_root,
                                sandbox_path="/opt/runtime_bridge",
                                read_only=True,
                            ),
                            MountSpec(
                                host_path=tmpdir,
                                sandbox_path="/run/clinical-api",
                                read_only=False,
                            ),
                        ),
                        extra_env=proxy_env(proxy_url),
                    )
                    result = SandboxRunner(container_profile).run(
                        ["bash", "-lc", bridge_script],
                        workdir=workdir,
                        timeout=timeout,
                    )
    else:
        result = SandboxRunner(profile).run(cmd_list, workdir=workdir, timeout=timeout)

    target_sha = resolve_git_sha(workdir) if workdir else "unknown"
    norm_cache_tag = cache_tag.strip() if cache_tag and cache_tag.strip() else None
    fp_payload: dict[str, object] = {
        **profile.to_dict(),
        "command": cmd_list,
        "with_proxy": with_proxy,
    }
    if anthropic_messages:
        fp_payload["anthropic_messages"] = True
    if norm_cache_tag is not None:
        fp_payload["cache_tag"] = norm_cache_tag
    meta = ExecutionMetadata(
        arm_id=name,
        source=tier.value,
        dataset_tier=tier.value,
        backend=profile.backend.value,
        hardware_profile=hardware or "unspecified",
        settings_fingerprint=settings_fingerprint(fp_payload),
        mcharness_sha=resolve_git_sha(),
        target_repo_sha=target_sha,
        tested_judgemaxxing_sha="n/a",
        container_image=profile.container_image,
        container_digest=compute_container_digest(profile.container_image),
        returncode=result.returncode,
        duration_seconds=round(result.duration_seconds, 4),
        stealth_tells_found=result.stealth_tells_found,
    )
    if meta_out is not None:
        write_id_free_json(meta_out, meta.to_dict())
    return result, meta

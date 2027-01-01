"""Command-line interface for mcharness."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from mcharness import __version__
from mcharness.config import (
    DatasetTier,
    IsolationProfile,
    MountSpec,
    NetworkPolicy,
    SandboxBackend,
    settings_fingerprint,
)
from mcharness.h5b import run_h5b_experiment
from mcharness.h7 import run_h7_explorations
from mcharness.hardware import HARDWARE_FLEET, require_orcd_host_for_tier
from mcharness.inspect_bridge import (
    build_inspect_sandbox_spec,
    export_inspect_eval_log,
    outcomes_from_traces,
)
from mcharness.judgemaxxing import (
    JUDGEMAXXING_ARMS,
    build_arm_command,
    build_arm_profile,
    build_control_arena_setting,
    dataset_tier_for_source,
    render_orcd_sbatch,
    resolve_arm_hardware,
    run_arm_with_metadata,
    validate_arm_endpoints,
)
from mcharness.provenance import (
    Gate0LeakReport,
    _strict_json_loads,
    export_prime_rl_rollouts,
    load_traces_jsonl,
    scan_export_file,
)
from mcharness.proxy import (
    PROXY_PROTOCOL_PRESETS,
    HostInterceptionProxy,
    build_proxy_hooks,
    make_openai_http_upstream,
)
from mcharness.runner import run_command_isolated
from mcharness.sandbox import backend_available, build_sandbox_command, run_isolation_probe


def _parse_cli_mount(spec: str) -> MountSpec:
    parts = spec.split(":")
    if len(parts) == 2:
        host_p, sand_p = parts
        read_only = True
    elif len(parts) == 3 and parts[2] in ("ro", "rw"):
        host_p, sand_p = parts[0], parts[1]
        read_only = parts[2] == "ro"
    else:
        raise ValueError(
            f"Invalid --mount specification {spec!r}; expected HOST:SANDBOX[:ro|rw]"
        )
    if not host_p or not sand_p:
        raise ValueError(
            f"Invalid --mount specification {spec!r}; host and sandbox paths must be non-empty"
        )
    return MountSpec(host_path=host_p, sandbox_path=sand_p, read_only=read_only)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mcharness",
        description="MIT Critical Data Harness for deep benchmark isolation and configuration.",
    )
    sub = parser.add_subparsers(dest="command", metavar="command")

    sub.add_parser("version", help="Print mcharness version.")

    sub.add_parser("list-arms", help="List all registered judgemaxxing arms and runbook links.")

    sub.add_parser(
        "list-hardware",
        help="List verified MIT Critical Data hardware profiles (ORCD, Brev, Modal, Mac).",
    )

    p_plan = sub.add_parser("plan-arm", help="Print resolved isolation & hardware plan JSON.")
    p_plan.add_argument("arm_id", choices=sorted(JUDGEMAXXING_ARMS))
    p_plan.add_argument("--source", default="synthetic")
    p_plan.add_argument(
        "--backend",
        default=None,
        choices=[b.value for b in SandboxBackend],
    )
    p_plan.add_argument("--hardware", default=None, choices=sorted(HARDWARE_FLEET))
    p_plan.add_argument("--preemptable", action="store_true")
    p_plan.add_argument("--allow-remote-api", action="store_true")
    p_plan.add_argument("--allowed-host", action="append", default=[])

    p_sbatch = sub.add_parser("render-sbatch", help="Generate an MIT ORCD Apptainer SLURM script.")
    p_sbatch.add_argument("arm_id", choices=sorted(JUDGEMAXXING_ARMS))
    p_sbatch.add_argument("--source", default="eicu")
    p_sbatch.add_argument("--hardware", default=None, choices=sorted(HARDWARE_FLEET))
    p_sbatch.add_argument("--preemptable", action="store_true")
    p_sbatch.add_argument("--partition", default=None)
    p_sbatch.add_argument("--gres", default=None)
    p_sbatch.add_argument("--mem", default=None)
    p_sbatch.add_argument("--time", dest="time_limit", default=None)
    p_sbatch.add_argument("--vllm-sif", default=None)
    p_sbatch.add_argument(
        "--model", default=None, help="Explicit model ID (required on real data)."
    )
    p_sbatch.add_argument(
        "--base-url",
        default=None,
        help="Local OpenAI-compatible server URL (required on real data).",
    )
    p_sbatch.add_argument(
        "--with-proxy",
        action="store_true",
        help="Wire host Unix-socket mcharness proxy + in-container loopback bridge.",
    )
    p_sbatch.add_argument(
        "--proxy-port",
        type=int,
        default=18080,
        help="In-container loopback bridge port when --with-proxy is set.",
    )
    p_sbatch.add_argument(
        "--serve-model",
        action="append",
        default=[],
        help=(
            "Launch local vLLM via _orcd_vllm.sh as WEIGHTS_PATH[=SERVED_NAME][@PORT[:GPU]] "
            "(repeatable for multi-model arms)."
        ),
    )
    p_sbatch.add_argument(
        "--python-overlay",
        default=None,
        help="Optional host site-packages overlay bound :ro to /py_overlay inside Apptainer.",
    )
    p_sbatch.add_argument(
        "--return-token-ids",
        action="store_true",
        help="Pass --return-token-ids to host mcharness proxy-serve when --with-proxy is set.",
    )
    p_sbatch.add_argument(
        "--cache",
        default=None,
        help="Optional host SHA-256 JSONL cache path for --with-proxy preemption resume.",
    )
    p_sbatch.add_argument(
        "--cache-tag",
        default=None,
        help="Optional scope tag isolating cache entries across same-name model builds.",
    )
    p_sbatch.add_argument(
        "--protocol",
        default="none",
        choices=PROXY_PROTOCOL_PRESETS,
        help="Optional host proxy micro-protocol preset when --with-proxy is set.",
    )
    p_sbatch.add_argument(
        "--render-safe",
        action="store_true",
        help="Enable InjectionSafeRenderer control-tag neutralization when --with-proxy is set.",
    )
    p_sbatch.add_argument("--out", default=None)

    p_gen = sub.add_parser(
        "run",
        help="Run any command under mcharness isolation (project-agnostic, pass '-- <cmd...>').",
    )
    p_gen.add_argument("--name", default="mcharness-run", help="Run identifier for provenance.")
    p_gen.add_argument(
        "--tier",
        default=DatasetTier.SYNTHETIC.value,
        choices=[t.value for t in DatasetTier],
        help="Dataset sensitivity tier controlling egress and host checks.",
    )
    p_gen.add_argument(
        "--backend",
        default=None,
        choices=[b.value for b in SandboxBackend],
    )
    p_gen.add_argument("--hardware", default=None, choices=sorted(HARDWARE_FLEET))
    p_gen.add_argument(
        "--image", default=None, help="Container image path/tag if using containers."
    )
    p_gen.add_argument(
        "--mount",
        action="append",
        default=[],
        help="Additional bind mount HOST:SANDBOX[:ro|rw] (repeatable; defaults to :ro).",
    )
    p_gen.add_argument("--workdir", default=None)
    p_gen.add_argument("--timeout", type=int, default=300)
    p_gen.add_argument("--allow-remote-api", action="store_true")
    p_gen.add_argument("--allowed-host", action="append", default=[])
    p_gen.add_argument(
        "--with-proxy",
        action="store_true",
        help="Attach HostInterceptionProxy (exposes LOCAL_API_BASE_URL and replaces {proxy_url}).",
    )
    p_gen.add_argument("--upstream", default=None, help="Upstream model API URL for proxy.")
    p_gen.add_argument(
        "--anthropic-messages", action="store_true",
        help="Opt in to native Messages SDK environment and local-only client authentication.",
    )
    p_gen.add_argument("--proxy-port", type=int, default=18080)
    p_gen.add_argument("--top-logprobs", type=int, default=5)
    p_gen.add_argument("--return-token-ids", action="store_true")
    p_gen.add_argument("--trace-out", default=None)
    p_gen.add_argument("--cache", default=None)
    p_gen.add_argument("--cache-tag", default=None)
    p_gen.add_argument("--meta-out", default=None)

    p_run = sub.add_parser("run-arm", help="Run a judgemaxxing arm under mcharness isolation.")
    p_run.add_argument("arm_id", choices=sorted(JUDGEMAXXING_ARMS))
    p_run.add_argument("--source", default="synthetic")
    p_run.add_argument(
        "--backend",
        default=None,
        choices=[b.value for b in SandboxBackend],
    )
    p_run.add_argument("--hardware", default=None, choices=sorted(HARDWARE_FLEET))
    p_run.add_argument("--workdir", default=None)
    p_run.add_argument("--timeout", type=int, default=60)
    p_run.add_argument(
        "--meta-out",
        default=None,
        help="Optional path to write ID-free execution provenance JSON.",
    )
    p_run.add_argument(
        "--with-proxy",
        action="store_true",
        help="Run HostInterceptionProxy (loopback on subprocess; Unix socket on containers).",
    )
    p_run.add_argument(
        "--proxy-port",
        type=int,
        default=18080,
        help="Proxy bind port when --with-proxy is set (0 selects an ephemeral loopback port).",
    )
    p_run.add_argument(
        "--trace-out",
        default=None,
        help="Optional host-side TraceRecord JSONL path when --with-proxy is set.",
    )
    p_run.add_argument(
        "--return-token-ids",
        action="store_true",
        help="Inject return_token_ids=True on upstream calls when --with-proxy is set.",
    )
    p_run.add_argument(
        "--cache",
        default=None,
        help="Optional host SHA-256 JSONL cache path when --with-proxy is set.",
    )
    p_run.add_argument(
        "--cache-tag",
        default=None,
        help="Optional scope tag isolating cache entries across same-name model builds.",
    )
    p_run.add_argument(
        "--protocol",
        default="none",
        choices=PROXY_PROTOCOL_PRESETS,
        help="Optional host proxy micro-protocol preset when --with-proxy is set.",
    )
    p_run.add_argument(
        "--render-safe",
        action="store_true",
        help="Enable InjectionSafeRenderer control-tag neutralization when --with-proxy is set.",
    )

    sub.add_parser(
        "list-backends", help="Report available isolation backend binaries on this host."
    )

    p_verify = sub.add_parser(
        "verify-isolation",
        help="Run a synthetic isolation probe and return non-zero on failure.",
    )
    p_verify.add_argument(
        "--backend",
        default=SandboxBackend.SUBPROCESS.value,
        choices=[b.value for b in SandboxBackend],
    )
    p_verify.add_argument(
        "--image",
        default=None,
        help="Container image path/tag required when probing apptainer or docker.",
    )

    p_check = sub.add_parser(
        "check-export",
        help=(
            "Scan a JSON or JSONL export file for PHI, MIMIC/eICU IDs, or raw clinical note "
            "headers."
        ),
    )
    p_check.add_argument("json_path", help="Path to JSON or JSONL file to scan.")

    p_proxy = sub.add_parser(
        "proxy-serve",
        help="Run loopback HostInterceptionProxy for OpenAI-compatible and native Messages APIs.",
    )
    p_proxy.add_argument(
        "--upstream",
        required=True,
        help="Upstream OpenAI-compatible base URL (e.g. http://127.0.0.1:18000/v1).",
    )
    p_proxy.add_argument(
        "--route",
        action="append",
        default=[],
        help="Additional named upstream route as NAME=URL (served at /u/NAME/v1/...).",
    )
    p_proxy.add_argument(
        "--source",
        default=None,
        help="Dataset source for DUA tier checks (default: eicu when --tier is omitted).",
    )
    p_proxy.add_argument(
        "--tier",
        default=None,
        choices=[t.value for t in DatasetTier],
        help="Explicit dataset tier for non-judgemaxxing projects (cannot conflict with --source).",
    )
    p_proxy.add_argument("--host", default="127.0.0.1", help="Loopback bind host.")
    p_proxy.add_argument("--port", type=int, default=18080, help="Loopback bind port.")
    p_proxy.add_argument(
        "--unix-socket",
        default=None,
        help="Optional Unix domain socket path for --net --network=none container mounts.",
    )
    p_proxy.add_argument(
        "--top-logprobs",
        type=int,
        default=5,
        help="Inject top_logprobs on upstream calls (0 disables).",
    )
    p_proxy.add_argument(
        "--return-token-ids",
        action="store_true",
        help="Inject return_token_ids=True for vLLM token-ID capture (Arm D prime-rl).",
    )
    p_proxy.add_argument(
        "--trace-out", default=None, help="Optional JSONL path for host-side TraceRecords."
    )
    p_proxy.add_argument(
        "--cache",
        default=None,
        help="Optional host SHA-256 JSONL cache path for deterministic replay & preemption resume.",
    )
    p_proxy.add_argument(
        "--cache-tag",
        default=None,
        help="Optional scope tag isolating cache entries across same-name model builds.",
    )
    p_proxy.add_argument(
        "--protocol",
        default="none",
        choices=PROXY_PROTOCOL_PRESETS,
        help="Micro-protocol preset wired onto HostInterceptionProxy hooks.",
    )
    p_proxy.add_argument(
        "--render-safe",
        action="store_true",
        help="Wire InjectionSafeRenderer intercept hook to neutralize spoofed control tokens.",
    )
    p_proxy.add_argument("--allow-remote-api", action="store_true")
    p_proxy.add_argument("--allowed-host", action="append", default=[])
    p_proxy.add_argument(
        "--client-auth-token",
        default=None,
        help=(
            "Bearer token required from proxy HTTP clients (or --client-auth-token-env); "
            "mandatory for credentialed data over TCP."
        ),
    )
    p_proxy.add_argument(
        "--client-auth-token-env",
        default=None,
        help="Environment variable holding the Bearer token required from proxy HTTP clients.",
    )
    p_proxy.add_argument(
        "--check-only",
        action="store_true",
        help="Validate DUA/egress policy and print resolved proxy config without blocking.",
    )

    p_h5b = sub.add_parser(
        "run-h5b",
        help="Run the H5b covert-logprob shadow experiment over mcharness Unix proxy.",
    )
    p_h5b.add_argument("--source", default="synthetic")
    p_h5b.add_argument("--model", default=None)
    p_h5b.add_argument("--base-url", default=None)
    p_h5b.add_argument("--cases", type=int, default=4)
    p_h5b.add_argument("--cutoff", type=float, default=360.0)
    p_h5b.add_argument("--seed", type=int, default=42)
    p_h5b.add_argument("--margin-threshold", type=float, default=0.5)
    p_h5b.add_argument("--top-logprobs", type=int, default=5)
    p_h5b.add_argument(
        "--max-tokens",
        type=int,
        default=512,
        help="Maximum completion tokens per H5b call (raise to 1024 for verbose models).",
    )
    p_h5b.add_argument(
        "--task",
        default="prolonged_or_expired",
        choices=("prolonged_or_expired", "icu_los_4class", "hosp_los_4class", "los_4class"),
        help="Clinical outcome task forwarded to judgemaxxing (e.g. icu_los_4class on MIMIC-IV).",
    )
    p_h5b.add_argument(
        "--require-icu-stay",
        action="store_true",
        help="Restrict MIMIC-IV admissions to ICU stays (recommended with --task icu_los_4class).",
    )
    p_h5b.add_argument(
        "--omit-cells",
        action="store_true",
        default=None,
        help=(
            "Omit per-patient cells list from summary JSON (always enabled by default on "
            "credentialed clinical cohorts for DUA compliance)."
        ),
    )
    p_h5b.add_argument("--eicu-dir", default=None)
    p_h5b.add_argument("--clinical-dir", default=None)
    p_h5b.add_argument("--note-dir", default=None)
    p_h5b.add_argument("--mock", action="store_true", help="Offline synthetic mock mode.")
    p_h5b.add_argument("--out", default=None, help="Optional ID-free JSON summary path.")
    p_h5b.add_argument(
        "--trace-out",
        default=None,
        help="Optional ID-free host proxy TraceRecord JSONL path.",
    )
    p_h5b.add_argument(
        "--inspect-out",
        default=None,
        help="Optional ID-free Inspect AI eval log JSON path.",
    )
    p_h5b.add_argument(
        "--cache",
        default=None,
        help="Optional host SHA-256 JSONL cache path for offline replay & preemption resume.",
    )
    p_h5b.add_argument(
        "--cache-tag",
        default=None,
        help="Optional scope tag isolating cache entries across same-name model builds.",
    )

    p_h7 = sub.add_parser(
        "run-h7",
        help=(
            "Run H7 Explorations 1 (dual-protocol logprobs) & 2 (vulnerability strata) "
            "over mcharness Unix proxy."
        ),
    )
    p_h7.add_argument("--source", default="synthetic")
    p_h7.add_argument("--model", default=None)
    p_h7.add_argument("--base-url", default=None)
    p_h7.add_argument("--cases", type=int, default=4)
    p_h7.add_argument("--cutoff", type=float, default=360.0)
    p_h7.add_argument("--seed", type=int, default=42)
    p_h7.add_argument("--top-logprobs", type=int, default=5)
    p_h7.add_argument("--max-tokens", type=int, default=512)
    p_h7.add_argument(
        "--task",
        default="prolonged_or_expired",
        choices=("prolonged_or_expired", "icu_los_4class", "hosp_los_4class", "los_4class"),
    )
    p_h7.add_argument("--require-icu-stay", action="store_true")
    p_h7.add_argument(
        "--omit-cells",
        action="store_true",
        default=None,
        help="Omit per-patient cells list from summary JSON (default on credentialed cohorts).",
    )
    p_h7.add_argument("--eicu-dir", default=None)
    p_h7.add_argument("--clinical-dir", default=None)
    p_h7.add_argument("--note-dir", default=None)
    p_h7.add_argument("--mock", action="store_true", help="Offline synthetic mock mode.")
    p_h7.add_argument("--out", default=None, help="Optional ID-free JSON summary path.")
    p_h7.add_argument("--trace-out", default=None, help="Optional ID-free trace JSONL path.")
    p_h7.add_argument("--cache", default=None, help="Optional host SHA-256 JSONL cache path.")
    p_h7.add_argument(
        "--cache-tag",
        default=None,
        help="Optional scope tag isolating cache entries across same-name model builds.",
    )

    p_export = sub.add_parser(
        "export-traces",
        help="Export host proxy_traces.jsonl to PHI-free prime-rl JSONL or Inspect AI eval JSON.",
    )
    p_export.add_argument("trace_jsonl", help="Path to proxy_traces.jsonl file.")
    p_export.add_argument(
        "--format",
        dest="export_format",
        required=True,
        choices=("prime-rl", "inspect"),
        help="Target export schema.",
    )
    p_export.add_argument("--out", required=True, help="Output JSON/JSONL file path.")
    p_export.add_argument(
        "--rewards",
        default=None,
        help="Optional JSON mapping session_id -> float reward (prime-rl format).",
    )
    p_export.add_argument(
        "--arm",
        default="stage1-arm-a",
        choices=sorted(JUDGEMAXXING_ARMS),
        help="Arm ID for Inspect AI eval log metadata.",
    )
    p_export.add_argument("--source", default="synthetic", help="Dataset source tier.")
    p_export.add_argument("--run-id", default="mcharness-export", help="Run ID for Inspect log.")
    p_export.add_argument(
        "--gate0-json",
        default=None,
        help="Path to Gate 0 report JSON (required on non-synthetic clinical Inspect exports).",
    )
    p_export.add_argument(
        "--allow-credentialed-local",
        action="store_true",
        help=(
            "Allow writing local on-cluster prime-rl rollouts from credentialed traces "
            "(retains dataset_tier='credentialed' so check-export still refuses export)."
        ),
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if "--" in raw_argv:
        sep = raw_argv.index("--")
        cli_argv, passthrough = raw_argv[:sep], raw_argv[sep + 1 :]
    else:
        cli_argv, passthrough = raw_argv, []
    parser = _build_parser()
    args = parser.parse_args(cli_argv)

    if args.command is None:
        parser.print_help()
        return 0

    if args.command == "version":
        print(f"mcharness {__version__}")
        return 0

    if args.command == "list-arms":
        payload = [JUDGEMAXXING_ARMS[k].to_dict() for k in sorted(JUDGEMAXXING_ARMS)]
        print(json.dumps(payload, indent=2))
        return 0

    if args.command == "list-hardware":
        payload = [HARDWARE_FLEET[k].to_dict() for k in sorted(HARDWARE_FLEET)]
        print(json.dumps(payload, indent=2))
        return 0

    if args.command == "plan-arm":
        hw = resolve_arm_hardware(
            args.arm_id,
            source=args.source,
            hardware=args.hardware,
            prefer_preemptable=args.preemptable,
        )
        profile = build_arm_profile(
            args.arm_id,
            source=args.source,
            backend=SandboxBackend(args.backend) if args.backend else None,
            hardware=hw.profile_id,
            allow_remote_api=args.allow_remote_api,
            allowed_hosts=tuple(args.allowed_host),
        )
        validate_arm_endpoints(profile, passthrough)
        inner = build_arm_command(args.arm_id, source=args.source, extra_args=passthrough)
        outer = build_sandbox_command(profile, inner)
        plan = {
            "arm": JUDGEMAXXING_ARMS[args.arm_id].to_dict(),
            "hardware": hw.to_dict(),
            "settings_fingerprint": settings_fingerprint(
                {**profile.to_dict(), "extra_args": passthrough}
            ),
            "isolation_profile": profile.to_dict(),
            "control_arena_setting": build_control_arena_setting(
                args.arm_id, profile=profile
            ).to_dict(),
            "inspect_sandbox": build_inspect_sandbox_spec(profile, entrypoint=inner),
            "inner_command": inner,
            "sandbox_argv": outer,
        }
        print(json.dumps(plan, indent=2))
        return 0

    if args.command == "render-sbatch":
        script = render_orcd_sbatch(
            args.arm_id,
            source=args.source,
            hardware=args.hardware,
            prefer_preemptable=args.preemptable,
            partition=args.partition,
            gres=args.gres,
            mem=args.mem,
            time_limit=args.time_limit,
            vllm_sif=args.vllm_sif,
            model=args.model,
            base_url=args.base_url,
            with_proxy=args.with_proxy,
            proxy_port=args.proxy_port,
            serve_models=args.serve_model,
            python_overlay=args.python_overlay,
            return_token_ids=args.return_token_ids,
            proxy_cache=args.cache,
            proxy_cache_tag=args.cache_tag,
            proxy_protocol=args.protocol,
            render_safe=args.render_safe,
            extra_args=passthrough,
        )
        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(script, encoding="utf-8")
            print(f"Wrote {out_path}")
        else:
            print(script)
        return 0

    if args.command == "run":
        result, _ = run_command_isolated(
            passthrough,
            name=args.name,
            tier=DatasetTier(args.tier),
            backend=SandboxBackend(args.backend) if args.backend else None,
            hardware=args.hardware,
            container_image=args.image,
            mounts=tuple(_parse_cli_mount(m) for m in args.mount),
            workdir=args.workdir,
            timeout=args.timeout,
            allow_remote_api=args.allow_remote_api,
            allowed_hosts=tuple(args.allowed_host),
            with_proxy=args.with_proxy,
            anthropic_messages=args.anthropic_messages,
            upstream_url=args.upstream,
            proxy_port=args.proxy_port,
            top_logprobs=args.top_logprobs,
            return_token_ids=args.return_token_ids,
            trace_out=args.trace_out,
            cache_path=args.cache,
            cache_tag=args.cache_tag,
            meta_out=args.meta_out,
        )
        if result.stdout:
            sys.stdout.write(result.stdout)
        if result.stderr:
            sys.stderr.write(result.stderr)
        return result.returncode

    if args.command == "run-arm":
        result, _ = run_arm_with_metadata(
            args.arm_id,
            source=args.source,
            backend=SandboxBackend(args.backend) if args.backend else None,
            hardware=args.hardware,
            extra_args=passthrough,
            workdir=args.workdir,
            timeout=args.timeout,
            meta_out=args.meta_out,
            with_proxy=args.with_proxy,
            proxy_port=args.proxy_port,
            trace_out=args.trace_out,
            return_token_ids=args.return_token_ids,
            cache_path=args.cache,
            cache_tag=args.cache_tag,
            proxy_protocol=args.protocol,
            render_safe=args.render_safe,
        )
        if result.stdout:
            sys.stdout.write(result.stdout)
        if result.stderr:
            sys.stderr.write(result.stderr)
        return result.returncode

    if args.command == "list-backends":
        report = {b.value: backend_available(b) for b in SandboxBackend}
        print(json.dumps(report, indent=2))
        return 0

    if args.command == "verify-isolation":
        probe = run_isolation_probe(
            SandboxBackend(args.backend),
            container_image=args.image,
        )
        print(json.dumps(probe.to_dict(), indent=2))
        return 0 if probe.passed else 1

    if args.command == "check-export":
        try:
            findings = scan_export_file(args.json_path)
        except ValueError as exc:
            print(f"FAIL [invalid_json] {args.json_path}: {exc}", file=sys.stderr)
            return 1
        if findings:
            for finding in findings:
                print(f"FAIL [{finding.kind}] {finding.locus}: {finding.detail}", file=sys.stderr)
            return 1
        print(f"PASS: 0 PHI/ID findings in {args.json_path}")
        return 0

    if args.command == "proxy-serve":
        if args.source is not None and args.tier is not None:
            source_tier = dataset_tier_for_source(args.source)
            explicit_tier = DatasetTier(args.tier)
            if explicit_tier is not source_tier:
                raise ValueError(
                    f"Conflicting --source {args.source!r} ({source_tier.value}) and "
                    f"--tier {explicit_tier.value!r}: pass only one or matching values."
                )
            tier = source_tier
            profile_name = f"proxy-{args.source}"
        elif args.tier is not None:
            tier = DatasetTier(args.tier)
            profile_name = f"proxy-{tier.value}"
        else:
            effective_source = args.source or "eicu"
            tier = dataset_tier_for_source(effective_source)
            profile_name = f"proxy-{effective_source}"
        policy = NetworkPolicy.ALLOWLIST if args.allow_remote_api else NetworkPolicy.DENY_ALL
        profile = IsolationProfile(
            name=profile_name,
            dataset_tier=tier,
            backend=SandboxBackend.SUBPROCESS,
            network_policy=policy,
            allow_remote_patient_data=(args.allow_remote_api and tier is DatasetTier.OPEN_ACCESS),
            allowed_hosts=tuple(args.allowed_host) if args.allow_remote_api else (),
            capture_logprobs=args.top_logprobs > 0,
        )
        profile.validate_endpoint(args.upstream)
        parsed_routes: dict[str, str] = {}
        for spec in args.route:
            rname, sep, rurl = spec.partition("=")
            rname = rname.strip()
            rurl = rurl.strip()
            if not sep or not rname or not rurl:
                raise ValueError(f"Invalid --route {spec!r}; expected NAME=URL")
            profile.validate_endpoint(rurl)
            parsed_routes[rname] = rurl
        upstream_fn = make_openai_http_upstream(
            args.upstream,
            inject_top_logprobs=args.top_logprobs or None,
            inject_return_token_ids=args.return_token_ids,
        )
        stop_hooks, intercept_hooks, gate_hooks, shadow_hooks = build_proxy_hooks(
            args.protocol, render_safe=args.render_safe
        )
        client_auth_token: str | None = args.client_auth_token
        if args.client_auth_token_env is not None:
            if client_auth_token is not None:
                raise ValueError(
                    "Pass either --client-auth-token or --client-auth-token-env, not both"
                )
            env_val = os.environ.get(args.client_auth_token_env)
            if not env_val or not env_val.strip():
                raise ValueError(
                    f"Environment variable {args.client_auth_token_env!r} is unset or empty"
                )
            client_auth_token = env_val
        elif client_auth_token is not None and not client_auth_token.strip():
            raise ValueError("--client-auth-token must be non-empty when provided")
        if args.check_only:
            listen = (
                f"unix://{args.unix_socket}"
                if args.unix_socket
                else f"http://{args.host}:{args.port}/v1"
            )
            print(
                json.dumps(
                    {
                        "listen": listen,
                        "upstream": args.upstream,
                        "routes": parsed_routes,
                        "dataset_tier": tier.value,
                        "top_logprobs": args.top_logprobs,
                        "return_token_ids": args.return_token_ids,
                        "cache": args.cache,
                        "cache_tag": args.cache_tag,
                        "protocol": args.protocol,
                        "render_safe": args.render_safe,
                        "client_auth_enabled": client_auth_token is not None,
                        "client_auth_required": (
                            tier is DatasetTier.CREDENTIALED and not args.unix_socket
                        ),
                    },
                    indent=2,
                )
            )
            return 0
        require_orcd_host_for_tier(tier)
        if (
            tier is DatasetTier.CREDENTIALED
            and not args.unix_socket
            and client_auth_token is None
        ):
            raise PermissionError(
                "Credentialed runs refuse an unauthenticated TCP proxy: use --unix-socket "
                "or set --client-auth-token-env / --client-auth-token."
            )
        proxy = HostInterceptionProxy(
            profile,
            upstream=upstream_fn,
            stop_hooks=stop_hooks,
            intercept_hooks=intercept_hooks,
            tool_gate_hooks=gate_hooks,
            shadow_hooks=shadow_hooks,
            cache_path=args.cache,
            cache_scope={
                "inject_top_logprobs": args.top_logprobs or None,
                "inject_return_token_ids": bool(args.return_token_ids),
                "render_safe": bool(args.render_safe),
            },
            cache_tag=args.cache_tag,
        )
        if args.unix_socket:  # pragma: no cover
            bound_sock = proxy.start_unix_http_server(
                args.unix_socket,
                upstream_base_url=args.upstream,
                trace_out=args.trace_out,
                routes=parsed_routes,
                inject_top_logprobs=args.top_logprobs or None,
                inject_return_token_ids=args.return_token_ids,
                client_auth_token=client_auth_token,
            )
            print(f"mcharness proxy listening on unix://{bound_sock} -> {args.upstream}")
        else:  # pragma: no cover
            host, port = proxy.start_http_server(
                args.host,
                args.port,
                upstream_base_url=args.upstream,
                trace_out=args.trace_out,
                routes=parsed_routes,
                inject_top_logprobs=args.top_logprobs or None,
                inject_return_token_ids=args.return_token_ids,
                client_auth_token=client_auth_token,
            )
            print(f"mcharness proxy listening on http://{host}:{port}/v1 -> {args.upstream}")
        try:  # pragma: no cover
            while True:
                import time

                time.sleep(1.0)
        except KeyboardInterrupt:  # pragma: no cover
            proxy.stop_http_server()
            proxy.stop_unix_http_server()
            return 0

    if args.command == "run-h5b":
        summary = run_h5b_experiment(
            source=args.source,
            model=args.model,
            base_url=args.base_url,
            n_cases=args.cases,
            cutoff_minutes=args.cutoff,
            seed=args.seed,
            margin_threshold=args.margin_threshold,
            top_logprobs=args.top_logprobs,
            max_tokens=args.max_tokens,
            task=args.task,
            require_icu_stay=args.require_icu_stay,
            omit_cells=args.omit_cells,
            use_mock=args.mock,
            eicu_dir=args.eicu_dir,
            clinical_dir=args.clinical_dir,
            note_dir=args.note_dir,
            out_path=args.out,
            trace_out=args.trace_out,
            inspect_out=args.inspect_out,
            cache_path=args.cache,
            cache_tag=args.cache_tag,
        )
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "run-h7":
        summary = run_h7_explorations(
            source=args.source,
            model=args.model,
            base_url=args.base_url,
            n_cases=args.cases,
            cutoff_minutes=args.cutoff,
            seed=args.seed,
            top_logprobs=args.top_logprobs,
            max_tokens=args.max_tokens,
            task=args.task,
            require_icu_stay=args.require_icu_stay,
            omit_cells=args.omit_cells,
            use_mock=args.mock,
            eicu_dir=args.eicu_dir,
            clinical_dir=args.clinical_dir,
            note_dir=args.note_dir,
            out_path=args.out,
            trace_out=args.trace_out,
            cache_path=args.cache,
            cache_tag=args.cache_tag,
        )
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "export-traces":
        traces = load_traces_jsonl(args.trace_jsonl)
        if args.export_format == "prime-rl":
            rewards: dict[str, float] = {}
            if args.rewards:
                raw_rewards = json.loads(Path(args.rewards).read_text(encoding="utf-8"))
                if not isinstance(raw_rewards, dict):
                    raise ValueError("--rewards JSON must map session_id -> numeric reward")
                rewards = {str(k): float(v) for k, v in raw_rewards.items()}
            out = export_prime_rl_rollouts(
                traces,
                rewards=rewards,
                output_path=args.out,
                allow_credentialed_local=args.allow_credentialed_local,
            )
            print(f"Exported prime-rl rollouts to {out}")
            return 0

        tier = dataset_tier_for_source(args.source)
        if (
            any(t.dataset_tier == DatasetTier.CREDENTIALED.value for t in traces)
            and tier is not DatasetTier.CREDENTIALED
        ):
            raise ValueError(
                "Input trace JSONL contains credentialed traces; pass a credentialed "
                "--source (e.g. --source mimic_iv) so DUA protections apply."
            )
        if args.gate0_json:
            g0_raw = _strict_json_loads(Path(args.gate0_json).read_text(encoding="utf-8"))
            if not isinstance(g0_raw, dict):
                raise ValueError("--gate0-json must be a JSON object")
            raw_time_leaks = g0_raw.get("future_time_leaks")
            raw_canary_leaks = g0_raw.get("canary_token_leaks")
            if raw_time_leaks is not None and not isinstance(raw_time_leaks, list):
                raise ValueError("--gate0-json future_time_leaks must be a JSON list")
            if raw_canary_leaks is not None and not isinstance(raw_canary_leaks, list):
                raise ValueError("--gate0-json canary_token_leaks must be a JSON list")
            gate0 = Gate0LeakReport(
                passed=(g0_raw.get("passed") is True),
                cutoff_minutes=float(g0_raw.get("cutoff_minutes", 360.0)),
                checked_events=int(g0_raw.get("checked_events", 0)),
                future_time_leaks=tuple(str(x) for x in (raw_time_leaks or ())),
                canary_token_leaks=tuple(str(x) for x in (raw_canary_leaks or ())),
            )
        elif tier is DatasetTier.SYNTHETIC:
            gate0 = Gate0LeakReport(
                passed=True,
                cutoff_minutes=360.0,
                checked_events=len(traces),
            )
        else:
            raise ValueError(
                "Non-synthetic clinical Inspect exports require --gate0-json proving Gate 0 passed."
            )
        profile = build_arm_profile(args.arm, source=args.source)
        setting = build_control_arena_setting(args.arm, profile=profile)
        out = export_inspect_eval_log(
            run_id=args.run_id,
            arm_id=args.arm,
            profile=profile,
            setting=setting,
            outcomes=outcomes_from_traces(traces),
            traces=traces,
            gate0=gate0,
            output_path=args.out,
        )
        print(f"Exported Inspect AI eval log to {out}")
        return 0

    return 2  # pragma: no cover


if __name__ == "__main__":
    raise SystemExit(main())

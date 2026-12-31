# `mcharness` Architecture

`mcharness` implements a **five-wall benchmark isolation architecture** for reproducible, zero-egress LLM and agent evaluation across **HPC clusters (SLURM + Apptainer)**, Linux workstations (`bwrap`), Docker, and macOS/Apple Silicon—with [`criticaldata/judgemaxxing`](https://github.com/criticaldata/judgemaxxing) *(private / pre-publication companion study)* included as the flagship worked-out clinical benchmark example.

## Five Isolation Walls

```
┌───────────────────────────────────────────────────────────────────────────┐
│ HOST / SLURM NODE (trusted)                                               │
│  ┌─────────────────────────────────────────────────────────────────────┐  │
│  │ HostInterceptionProxy (mcharness.proxy, Unix domain socket)         │  │
│  │  1. Fail-closed DUA egress guard (DatasetTier: CREDENTIALED -> 0)   │  │
│  │  2. Per-turn hooks: stop / intercept / tool_gate / shadow_referee   │  │
│  │  3. Tamper-proof trace store (token_ids, top-k logprobs, experts)   │  │
│  └──────────────────────────▲──────────────────────────────────────────┘  │
│                             │ mounted /run/clinical-api.sock              │
│  ┌──────────────────────────┴──────────────────────────────────────────┐  │
│  │ OS / Container Sandbox (mcharness.sandbox)                          │  │
│  │  • MIT ORCD: apptainer exec --containall --cleanenv --net           │  │
│  │              --network=none --bind <pool>:<pool>:ro                 │  │
│  │  • Linux:    bwrap --unshare-all --unshare-net --ro-bind ...        │  │
│  │  • Docker:   docker run --rm --network none --read-only             │  │
│  │              --cap-drop ALL --security-opt no-new-privileges        │  │
│  │  • Stealth env scrub: strips MCHARNESS_*, REFEREE_*, INSPECT_*,     │  │
│  │    proxy vars, and API keys (protects Arm E blind runs)             │  │
│  └─────────────────────────────────────────────────────────────────────┘  │
│                                                                           │
│  Provenance & Export Boundary (mcharness.provenance + inspect_bridge)     │
│  • Gate 0 verifier: charttime <= cutoff AND storetime <= cutoff           │
│  • Settings fingerprint (SHA-256) + WP05 context-locked replay cells      │
│  • PHI/ID export guard (blocks MIMIC/eICU IDs & raw note headers)         │
│  • Dual export: Inspect AI eval JSON + prime-rl rollout JSONL (Arm D RL)  │
└───────────────────────────────────────────────────────────────────────────┘
```

## Module Breakdown

### Core Harness Modules (Project-Agnostic)

| Module | Responsibility |
|---|---|
| `mcharness.config` | `DatasetTier` (`synthetic`, `open_access`, `credentialed`), `NetworkPolicy`, `IsolationProfile`, fail-closed `validate_endpoint()`, and deterministic `settings_fingerprint()`. |
| `mcharness.sandbox` | Command builders for Apptainer, Bubblewrap (`bwrap`), Docker, and isolated subprocesses, plus `scrub_environment()`, `detect_stealth_tells()`, and `run_isolation_probe()`. |
| `mcharness.proxy` | Host-side OpenAI-compatible `HostInterceptionProxy` over loopback HTTP or Unix domain sockets (`LocalHttpToUnixBridge`, SHA-256 disk caching, `0600` credentialed file permissions, per-turn hooks). |
| `mcharness.runner` | Generic `build_generic_profile()` and `run_command_isolated()` (`mcharness run`) to run any benchmark or agent command under five-wall isolation without coupling to a specific repo. |
| `mcharness.hardware` | Verified hardware profile registry (`HARDWARE_FLEET`), compatibility guards, and launch-time MIT ORCD compute-node verification (`require_orcd_host_for_tier()`). |
| `mcharness.renderer` | Append-only token-ID `InjectionSafeRenderer` (`<|environment|>` / `<|return|>` control IDs 128000..128016) preventing untrusted-text spoofing and KV prefix breaks. |
| `mcharness.protocols` | ControlArena-style micro-protocols (`ShadowMonitorProtocol`, `PreActionGateProtocol`, `DeferToTrustedProtocol`, `BlindTieredSwarmProtocol`, `assert_blind_prompt_stealth`). |
| `mcharness.provenance` | Gate 0 no-future checker, `SHA256CallCache`, `ContextLockedReplayCell`, PHI/ID & credentialed per-patient export scanner (`scan_export_file`, `write_id_free_json`), and `export_prime_rl_rollouts()`. |
| `mcharness.inspect_bridge` | Inspect AI `@sandboxenv(name="mcharness")` plugin and strictly ID-free Inspect-compatible `.eval` JSON exporter. |

### Worked Example Modules (`criticaldata/judgemaxxing`)

| Module | Responsibility |
|---|---|
| `mcharness.judgemaxxing` | Registry of all 11 `judgemaxxing` arm targets, command builders, ORCD SLURM `.sbatch` generator, and isolated arm wrapper (`list-arms`, `plan-arm`, `run-arm`, `render-sbatch`). |
| `mcharness.h5b` | 1-command H5b covert-logprob shadow micro-experiment runner (`run-h5b` / `stage3-h5b`) with paired baseline comparisons and aggregate-only credentialed DUA exports. |

## MIT ORCD Operational Notes

- ORCD compute nodes load Apptainer via `module load apptainer` and bind `/orcd/pool/006/lceli_shared` strictly `:ro`.
- The default shared container image in `judgemaxxing/scripts/_orcd_vllm.sh` is `vllm-0.10.2.sif`. Serving newer models that require `vLLM >= 0.37.0` (such as `PrimeIntellect/INTELLECT-4`) requires building and binding an updated `.sif` image via `--vllm-sif` / `VLLM_SIF`.
- Zero writes are permitted to `$HOME` or `/orcd/pool/006/lceli_shared`; all caches, logs, and outputs stay under `WORK_DIR` (`/work` inside the container), except host-only proxy traces and logs, which go to `~/orcd/pool/.mcharness_host_proxy/<job>` (falling back to `$HOME` with a warning only if `~/orcd/pool` is missing) and transient `/tmp` scratch is cleaned on exit.

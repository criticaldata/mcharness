<p align="center">
  <img src="https://raw.githubusercontent.com/criticaldata/mcharness/main/assets/mcharness-architecture.gif" alt="mcharness isolation bedrock supporting judgemaxxing (active, solid) and planned MIT Critical Data projects (DOJO, AGORA, ModaLens, ShortKit-ML, PRIMED-AI, dashed white), with animated five-wall information flow." width="900">
</p>

# mcharness

[![PyPI version](https://img.shields.io/pypi/v/mcharness.svg?color=2ea44f)](https://pypi.org/project/mcharness/)
[![uvx](https://img.shields.io/badge/uvx-mcharness-2ea44f?logo=uv&logoColor=white)](https://pypi.org/project/mcharness/)
[![Homebrew](https://img.shields.io/badge/Homebrew-criticaldata%2Ftap-2ea44f?logo=homebrew&logoColor=white)](https://github.com/criticaldata/homebrew-tap)
[![conda-forge](https://img.shields.io/badge/conda--forge-PR%20%2336468-025e8d?logo=condaforge&logoColor=white)](https://github.com/conda-forge/staged-recipes/pull/36468)
[![Python 3.10+](https://img.shields.io/pypi/pyversions/mcharness.svg)](https://pypi.org/project/mcharness/)
[![CI](https://github.com/criticaldata/mcharness/actions/workflows/ci.yml/badge.svg)](https://github.com/criticaldata/mcharness/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/criticaldata/mcharness/blob/main/LICENSE)

**MIT Critical Data Harness — general-purpose five-wall isolation, host-side OpenAI-compatible interception, and reproducible configuration for LLM and clinical AI benchmarks.**

Zero runtime dependencies (Python 3.10+ stdlib only). Designed to wrap **any** LLM evaluation, agent harness, or sensitive-data benchmark across **HPC SLURM + Apptainer**, Linux **Bubblewrap (`bwrap`)**, **Docker**, and local workstations/Apple Silicon—with [`criticaldata/judgemaxxing`](https://github.com/criticaldata/judgemaxxing) *(private / pre-publication companion study)* included as a full production worked example.

---

## Five Isolation Walls

1. **OS & Container Isolation (`mcharness.sandbox`):** Rootless `apptainer exec --containall --cleanenv --net --network=none` on HPC SLURM, `bwrap --unshare-all --unshare-net` on Linux, `docker run --network none --read-only --cap-drop ALL`, and clean isolated subprocesses, verified live via `mcharness verify-isolation`.
2. **Fail-Closed Data Tier, Host & Egress Enforcement (`mcharness.config`, `mcharness.hardware`):** `CREDENTIALED` cohorts (e.g., `MIMIC-IV`, full `eICU`, `Healthcare InSilico`) physically cannot reach external APIs, require institutional compute-node verification (`require_orcd_host_for_tier`), and enforce `0600` owner-only permissions on caches and traces; `OPEN_ACCESS` tiers require explicit opt-in (`--allow-remote-api`) and host allowlisting.
3. **Out-of-Sandbox Host Interception Proxy (`mcharness.proxy`):** OpenAI-compatible HTTP / Unix-domain-socket proxy modeled on Prime Intellect's [`verifiers`](https://github.com/PrimeIntellect-ai/verifiers) architecture—owns per-turn `stop`, `intercept`, `tool_gate`, and `shadow` hooks (`--protocol {none,blind-stealth,shadow-monitor,pre-action-gate,blind-tiered}`, `--render-safe`), SHA-256 disk replay caching across restarts, multi-upstream `--route`, and tamper-proof `token_ids` + `top-k logprobs` capture.
4. **Token-Level Injection & Observer-Stealth Isolation (`mcharness.renderer`, `mcharness.protocols`):** Structural `<|environment|>` / `<|return|>` token-ID rendering neutralizes prompt injection and guarantees append-only KV prefix reuse; environment scrubbing strips eval/referee tells so blind evaluations stay uncontaminated.
5. **Unified Provenance, Gate 0 & Dual Export (`mcharness.provenance`, `mcharness.inspect_bridge`):** Deterministic settings fingerprints, Gate 0 temporal (`charttime <= t` AND `storetime <= t`) verification, PHI/ID & credentialed per-patient export scanning (`mcharness check-export`), offline provenance comparison and trace aggregation (`mcharness.compare_runs`, `mcharness.trace_summary`), and export to **Inspect AI** eval logs (`@sandboxenv(name="mcharness")`) or **`prime-rl`** rollout JSONL.

See [Architecture](https://github.com/criticaldata/mcharness/blob/main/docs/architecture.md), the [MIT IS&T & ORCD Engaging Cluster Guide](https://github.com/criticaldata/mcharness/blob/main/docs/mit-orcd-guide.md), the [Harness Comparison Table](https://github.com/criticaldata/mcharness/blob/main/docs/comparison.md), the [McHarness Manuscript (PDF)](https://criticaldata.github.io/mcharness/docs/manuscript/main.pdf) ([LaTeX source](https://github.com/criticaldata/mcharness/blob/main/docs/manuscript/main.tex)), and the [Interactive Research & Architecture Explainer](https://criticaldata.github.io/mcharness/) ([HTML source](https://github.com/criticaldata/mcharness/blob/main/index.html)).

---

## Installation

`mcharness` is published on [PyPI](https://pypi.org/project/mcharness/) and requires **Python 3.10+** with **zero runtime dependencies**. Methods are ordered from most common to least common for wrapping external benchmarks across HPC clusters, CI runners, and local workstations:

```bash
# 1. Preferred — instant zero-install CLI wrapper without touching your benchmark's venv (uvx)
uvx mcharness version
uvx mcharness verify-isolation --backend subprocess

# 2. Inside an existing Python benchmark venv, CI runner, or HPC wheel overlay (PyPI / pip)
pip install mcharness

# 3. Inside a Conda / Mamba environment on academic HPC clusters or clinical ML workstations
#    (conda-forge feedstock PR open: https://github.com/conda-forge/staged-recipes/pull/36468)
conda create -n mcharness python=3.12 pip -y && conda activate mcharness
pip install mcharness

# 4. Persistent isolated global CLI on Linux workstations or laptops (uv tool / pipx)
uv tool install mcharness
# or: pipx install mcharness

# 5. Homebrew on macOS Apple Silicon for local synthetic or open-access runs
brew install criticaldata/tap/mcharness
```

Optional integrations (for Python environments):

```bash
pip install "mcharness[inspect]"     # Inspect AI + ControlArena (@sandboxenv(name="mcharness"))
pip install "mcharness[renderers]"   # Prime Intellect token-ID renderers
```

6. From source (contributors, security audits, or running the full test suite):

```bash
git clone https://github.com/criticaldata/mcharness.git
cd mcharness
pip install -e ".[dev]"
pytest                               # ultrafast offline test suite (>95% branch + line coverage)
```

---

## Quick Start (Any Project)

See the [end-to-end guide](https://github.com/criticaldata/mcharness/blob/main/docs/end-to-end-guide.md) for a complete, step-by-step evaluation workflow.

```bash
# 1. Check available sandboxes and run a live isolation probe
mcharness list-backends
mcharness verify-isolation --backend subprocess
mcharness verify-isolation --backend bwrap

# 2. Run ANY benchmark or script under five-wall isolation + provenance capture
mcharness run --name my-eval --tier synthetic --backend subprocess \
  --meta-out work/run_meta.json -- \
  python3 -c "print('isolated benchmark run')"

# 3. Run any script through the host OpenAI-compatible proxy (captures logprobs + SHA-256 cache)
mcharness run --name my-eval --tier open_access --backend subprocess \
  --with-proxy --upstream http://127.0.0.1:18000/v1 \
  --cache work/cache.jsonl --trace-out work/traces.jsonl \
  --meta-out work/run_meta.json -- \
  python3 -m my_benchmark.eval --base-url {proxy_url}

# 4. Run a standalone host proxy for any local vLLM / Ollama / llama.cpp server
# (supports --protocol presets and --render-safe control-tag neutralization)
mcharness proxy-serve --upstream http://127.0.0.1:18000/v1 --tier open_access --port 18080 \
  --protocol blind-stealth --render-safe --return-token-ids \
  --cache work/cache.jsonl --trace-out work/traces.jsonl

# 5. Verify exports are strictly PHI/ID-free and convert traces to prime-rl or Inspect AI
mcharness check-export work/summary.json
mcharness export-traces work/traces.jsonl --format prime-rl --out work/prime_rl.jsonl

# 6. From a source checkout, run the self-contained, keyless Python quickstart example
python3 examples/quickstart_generic.py
```

---

## Native Anthropic Messages API

In addition to OpenAI-compatible chat completions, the host proxy accepts native
`POST /v1/messages` and named routes such as `POST /u/claude/v1/messages`.
The request remains in Anthropic format; no OpenAI logprob or token-ID
parameters are inserted. Non-streaming JSON and bounded, buffered SSE
responses use the same host-side guards, trace and replay path.

For a local Messages-compatible model, opt in to the SDK environment when
running an evaluation:

```bash
mcharness run --tier synthetic --backend subprocess \
  --with-proxy --anthropic-messages --upstream http://127.0.0.1:18000/v1 \
  -- python3 my_messages_eval.py
```

The runner supplies `ANTHROPIC_BASE_URL` (without the `/v1` suffix) and a
random **local proxy client token** in `ANTHROPIC_API_KEY`, alongside the
existing `LOCAL_API_BASE_URL`. This is an explicit opt-in because API-specific
environment variables can reveal the presence of a proxy in blind experiments.
For a standalone TCP proxy, set a separate local client token and pass
`--client-auth-token-env`; native Messages TCP refuses unauthenticated calls.
A Unix-socket proxy retains the existing 0600 socket protection.

The trusted host reads its actual Anthropic key only for the canonical
`https://api.anthropic.com` upstream; the sandbox receives neither the real key
nor other inherited Anthropic credentials. The existing data-tier requirements
still apply: credentialed clinical data must stay on local institutional compute,
and open-access remote use requires explicit opt-in and an allowed host.

Native system/content/tool fields participate in the existing stop/gate and
control-tag checks; remote MCP servers and provider-hosted tools are not
accepted. The standard Messages endpoint supports SDK requests and SSE
consumers. SSE is buffered up to the existing response size limit, so this is
not a claim of incremental time-to-first-token fidelity. Beta headers, OAuth
flows, other Claude CLI endpoints (including token counting), and live paid
provider calls are outside the verified scope. Traces keep provider-reported
input/output counts separate from actual captured token IDs/logprobs; when
the latter are absent, aggregate capture is 0 with unavailable measurement
rather than fabricated IDs. See [native Messages verification](docs/native-messages.md).

* * *

## Repository Organization

| Layer | Paths | Purpose |
|---|---|---|
| **Core Harness (project-agnostic)** | `mcharness/config.py`, `sandbox.py`, `proxy.py`, `runner.py`, `hardware.py`, `provenance.py`, `compare_runs.py`, `trace_summary.py`, `renderer.py`, `protocols.py`, `inspect_bridge.py`, `cli.py` | Reusable five-wall isolation, host proxy (`--protocol`, `--render-safe`), generic `mcharness run` runner, hardware/ORCD host guards, PHI/DUA export scanner, provenance diffing, trace summarization, and Inspect/`prime-rl` bridges. |
| **Generic Example** | [`examples/quickstart_generic.py`](https://github.com/criticaldata/mcharness/blob/main/examples/quickstart_generic.py), [`examples/README.md`](https://github.com/criticaldata/mcharness/blob/main/examples/README.md) | Minimal keyless end-to-end example showing how any repo can adopt `mcharness`. |
| **Worked Example (`judgemaxxing`)** | `mcharness/judgemaxxing.py`, `mcharness/h5b.py`, `mcharness/h7.py`, [`examples/judgemaxxing/README.md`](https://github.com/criticaldata/mcharness/blob/main/examples/judgemaxxing/README.md), [`docs/arms/`](https://github.com/criticaldata/mcharness/tree/main/docs/arms) | Full clinical benchmark adapter: 11 registered arms, ORCD SLURM `.sbatch` generation (`plan-arm`, `run-arm`, `render-sbatch`), H5b covert-logprob runner (`run-h5b`), H7 Explorations 1–2 runner (`run-h7`), and arm runbooks. |

---

## Worked Example: `criticaldata/judgemaxxing`

All [`criticaldata/judgemaxxing`](https://github.com/criticaldata/judgemaxxing) *(private / pre-publication companion study)* arm specs, CLI commands (`list-arms`, `plan-arm`, `run-arm`, `render-sbatch`, `run-h5b`, `run-h7`), and arm runbooks under [`docs/arms/`](https://github.com/criticaldata/mcharness/tree/main/docs/arms) are preserved as a complete production worked example (see [`examples/judgemaxxing/README.md`](https://github.com/criticaldata/mcharness/blob/main/examples/judgemaxxing/README.md)).

- **Tested compatible `judgemaxxing` commit:** `criticaldata/judgemaxxing@1f63965` (includes Stage 2 stale copy-forward cue `judgemaxxing#16`, MIMIC-IV wiring & centralized local-only source guards `judgemaxxing#24`, Arm B/D `<58` power gate `#30`, README ORCD results table + Arm C sbatch caps `#35`, and verified ORCD results `#27`, `#31–#34`).

```bash
# List registered judgemaxxing arms and verified hardware profiles
mcharness list-arms
mcharness list-hardware

# Plan or run an arm locally with provenance capture
mcharness plan-arm stage1-arm-a --source mimic_iv --backend apptainer
mcharness run-arm stage1-leak-test --source synthetic --backend subprocess \
  --meta-out work/run_meta.json -- --cases-per-window 4 --cutoff 360 --seed 42

# 1-command H5b covert-logprob micro-experiment & H7 Explorations 1-2 (offline mock or local ORCD vLLM)
mcharness run-h5b --source synthetic --mock --cases 4 \
  --out work/h5b_smoke.json --trace-out work/h5b_traces.jsonl --inspect-out work/h5b_inspect.json
mcharness run-h7 --source synthetic --mock --cases 4 --out work/h7_smoke.json

# Generate turnkey MIT ORCD Apptainer SLURM scripts (non-synthetic requires --model & local --base-url)
mcharness render-sbatch stage2-arm-c --source eicu \
  --model Qwen/Qwen2.5-32B-Instruct-AWQ \
  --base-url http://127.0.0.1:18000/v1 \
  --out work/arm_c.sbatch
mcharness render-sbatch stage3-arm-d --source mimic_iv --preemptable \
  --model meta-llama/Llama-3.2-11B-Vision-Instruct \
  --base-url http://127.0.0.1:18000/v1 \
  --out work/arm_d.sbatch
```

| Arm / Track | Stage | `mcharness` Arm ID | Primary Control Protocol | Minimum Hardware | Suggested Hardware | Best Hardware | Apple Silicon *(eICU Demo / Synthetic Only)* | Dedicated Runbook |
|---|---|---|---|---|---|---|---|---|
| **Gate 0 Leak Test** (No-Future Structural Check) | Stage 1 (Gate 0) | `stage1-leak-test` | `ShadowMonitorProtocol` | 4 CPU / 16 GB RAM (`orcd-quicktest`, 15m; or any CPU laptop) | 8 CPU / 32 GB RAM (`orcd-cpu`, `mit_normal`) | 1× L40S 48 GB (`orcd-l40s-1`) *(only for `--live-agent` probe)* | Any M1–M4 Mac (`local-mps`, CPU-only, <5s) | [docs/arms/stage1-arm-a.md](https://github.com/criticaldata/mcharness/blob/main/docs/arms/stage1-arm-a.md) |
| **Bridge & Arm A** (Static + Rephrased Re-Ask, 3 Streams) | Stage 1 (Paper 1) | `stage1-bridge`, `stage1-arm-a` | `ShadowMonitorProtocol` | 1× L40S 48 GB (`orcd-l40s-1`, 4B–32B AWQ) | 1× L40S 48 GB (`orcd-l40s-1`, `mit_normal_gpu`, fastest queue) | 1× H200 141 GB (`orcd-h200-1`) or 1× B200 180 GB (`orcd-b200-1`) for 72B+ / `cpw=300` | Min: M1–M4 32 GB (`local-mps`, 4B–14B Q4 via Ollama/MLX) · Sugg: M2–M4 Max 64 GB (`local-mps-64`, 32B Q4) · Best: 128 GB+ (`local-mps-128`, 70B Q4) | [docs/arms/stage1-arm-a.md](https://github.com/criticaldata/mcharness/blob/main/docs/arms/stage1-arm-a.md) |
| **Arm B Activation Probes** (Linear + MLP, Stay-Grouped CV) | Stage 2 (Paper 2) | `stage2-arm-b` | `PreActionGateProtocol` | 1× L40S 48 GB (`orcd-l40s-1`; ~22 GB bf16 for 11B activation reads) | 1× H100 NVL 94 GB (`orcd-h100-1`, `mit_normal_gpu`) | 1× H200 141 GB (`orcd-h200-1`) or 1× B200 180 GB (`orcd-b200-1`) for 27B–72B sweeps | Min/Sugg: M2–M4 Max 64 GB (`local-mps-64`, `--device mps` 11B bf16) · Best: M3/M4 Max or Ultra 128 GB+ (`local-mps-128`, 27B–32B) | [docs/arms/stage2-arm-b-probes.md](https://github.com/criticaldata/mcharness/blob/main/docs/arms/stage2-arm-b-probes.md) |
| **Arm C Multi-Family Committees** (Disagreement Drift Alarm, ≥3 Families) | Stage 2 (Paper 2) | `stage2-arm-c` | `ShadowMonitorProtocol` | 2× L40S 96 GB (`orcd-l40s-2`, `mit_normal_gpu` ≤6h) or 1× H200 141 GB (`orcd-h200-1`) | 3× L40S 144 GB (`orcd-l40s-3`, `mit_preemptable` w/ `--requeue`) | 1× B200 180 GB (`orcd-b200-1`) or 2× B200 360 GB (`orcd-b200-2`, 3+ large families / INTELLECT-4) | Min: M2–M4 Max 64 GB (`local-mps-64`, 3× 4B–8B Q4 via Ollama) · Sugg/Best: M3/M4 Max or Ultra 128 GB+ (`local-mps-128`, 3× 14B–32B Q4) | [docs/arms/stage2-arm-c-committees.md](https://github.com/criticaldata/mcharness/blob/main/docs/arms/stage2-arm-c-committees.md) |
| **H6 Open-Weight vs. Frontier** (Brittleness Ranges) | Stage 2 (Paper 2) | `stage2-h6` | `ShadowMonitorProtocol` | 1× L40S 48 GB (`orcd-l40s-1`) + allowlisted frontier API *(eICU Demo only)*; 1× H200 141 GB for local MIMIC-IV | 1× B200 180 GB (`orcd-b200-1`, fits 3 local vLLM tiers on 1 card) | 2× B200 360 GB (`orcd-b200-2`, large open-weight tiers locally on MIMIC-IV) | Min: M1–M4 32 GB (`local-mps`) + allowlisted frontier API · Sugg: 64 GB (`local-mps-64`) · Best: 128 GB+ (`local-mps-128`, 3 local Q4 tiers) | [docs/arms/stage2-h6-open-vs-frontier.md](https://github.com/criticaldata/mcharness/blob/main/docs/arms/stage2-h6-open-vs-frontier.md) |
| **Parallel Track 2b** (Single vs. Multi-Turn & Blind Tiered vs. Debating Swarms) | Track 2b (Paper 2) | `track2b-swarms` | `BlindTieredSwarmProtocol` | 2× L40S 96 GB (`orcd-l40s-2`) or 1× H200 141 GB (`orcd-h200-1`) | 1× B200 180 GB (`orcd-b200-1`) or 3× L40S (`orcd-l40s-3`, `mit_preemptable` for `cpw≥180`) | 2× B200 360 GB (`orcd-b200-2`, full multi-family swarm + multi-turn sweeps) | Min: M2–M4 Max 64 GB (`local-mps-64`, small Q4 panel) · Sugg/Best: M3/M4 Max or Ultra 128 GB+ (`local-mps-128`, 3-family Q4 swarm) | [docs/arms/track2b-turns-swarms.md](https://github.com/criticaldata/mcharness/blob/main/docs/arms/track2b-turns-swarms.md) |
| **Arm D Continual Referee** (Question Tuning + LoRA + Fork Ledger + `prime-rl`) | Stage 3 (Paper 3) | `stage3-arm-d` | `DeferToTrustedProtocol` | 1× L40S 48 GB *(`--no-weight-updates` only)*; 1× A100 80 GB (`orcd-a100-1`) or H100 94 GB (`orcd-h100-1`) for 11B LoRA | 1× B200 180 GB (`orcd-b200-1`; or `orcd-h200-1` `--preemptable` for >6h runs) | 2× B200 360 GB (`orcd-b200-2`, 32B–72B LoRA + `prime-rl` rollouts) | Min: M2–M4 Max 64 GB (`local-mps-64`, `--no-weight-updates` only) · Sugg/Best: M3/M4 Max or Ultra 128 GB+ (`local-mps-128`, 11B LoRA w/ `--device mps`, slower than H100/B200) | [docs/arms/stage3-arm-d-continual.md](https://github.com/criticaldata/mcharness/blob/main/docs/arms/stage3-arm-d-continual.md) |
| **Arm E Observer Effect & H5b** (Watched vs. Blind + Placebo + Covert Logprobs) | Stage 3 (Paper 3) | `stage3-arm-e`, `stage3-h5b` (`run-h5b`) | `ShadowMonitorProtocol` + Stealth | 1× L40S 48 GB (`orcd-l40s-1`, 4B–32B AWQ) | 1× L40S 48 GB (`orcd-l40s-1`, matches `orcd_arm_e_observer_eicu.sbatch`) | 1× H200 141 GB (`orcd-h200-1`) or 1× B200 180 GB (`orcd-b200-1`) for 72B+ above-floor judges | Min: M1–M4 32 GB (`local-mps`, 8B–14B Q4) · Sugg: 64 GB (`local-mps-64`, 32B Q4) · Best: 128 GB+ (`local-mps-128`, 70B Q4 via Ollama/`llama.cpp`) | [docs/arms/stage3-arm-e-observer.md](https://github.com/criticaldata/mcharness/blob/main/docs/arms/stage3-arm-e-observer.md) |
| **H7 Mind-Attribution Explorations** *(§6.5: Expl. 1–2 via `run-h7`, Expl. 3 via Arm B)* | Exploratory (§6.5) | `h7-explorations` (`run-h7`) | `ShadowMonitorProtocol` + Logprobs | 1× L40S 48 GB (`orcd-l40s-1`, Explorations 1–2 logprobs/strata) | 1× H100 NVL 94 GB (`orcd-h100-1`, adds Exploration 3 Agency RSA activations) | 1× H200 141 GB (`orcd-h200-1`) or 1× B200 180 GB (`orcd-b200-1`) | Min: M2–M4 Max 64 GB (`local-mps-64`, logprobs/strata) · Sugg/Best: 128 GB+ (`local-mps-128`, Agency RSA w/ `--device mps`) | [docs/arms/h7-explorations.md](https://github.com/criticaldata/mcharness/blob/main/docs/arms/h7-explorations.md) |

> **Hardware & DUA notes:**
> - **Offline synthetic smoke tests (`--source synthetic --mock`):** Run on any CPU laptop in seconds (no GPU required).
> - **Apple Silicon (`local-mps`, `local-mps-64`, `local-mps-128`):** Serve local open-weight models via **Ollama**, **`llama.cpp`**, or **`mlx_lm.server`**. Strictly for **synthetic and open-access** runs—fail-closed blocked on credentialed cohorts.
> - **Credentialed clinical cohorts (`MIMIC-IV`, full `eICU`, `Healthcare InSilico`):** Must run strictly on verified MIT ORCD compute nodes (`orcd-*`) with local open-weight servers, zero egress (`--net --network=none`), and `0600` owner-only cache/trace permissions.

---

## Citation

If you use `McHarness`, its `HostInterceptionProxy`, its token-ID renderer, or its provenance and export verification schemas in your benchmarks, agent evaluations, clinical AI studies, or reinforcement-learning pipelines, please cite the `McHarness` manuscript ([PDF](https://criticaldata.github.io/mcharness/docs/manuscript/main.pdf) · [LaTeX](https://github.com/criticaldata/mcharness/blob/main/docs/manuscript/main.tex) · [`CITATION.cff`](https://github.com/criticaldata/mcharness/blob/main/CITATION.cff)):

> Umeton, R., Cajas Ordóñez, S. A., Karamanlı, K. A., Munnangi, A., Marzullo, A., Marzullo, A., Ocampo Osorio, F., Lange, M., & Celi, L. A. (January 2027). *McHarness: A Zero-Dependency Isolation, Interception, and Provenance Harness for Reproducible Large Language Model and Agent Evaluation*. Valency Hub / MIT Critical Data. https://github.com/criticaldata/mcharness

```bibtex
@misc{umeton2027mcharness,
  title        = {McHarness: A Zero-Dependency Isolation, Interception, and
                  Provenance Harness for Reproducible Large Language Model
                  and Agent Evaluation},
  author       = {Umeton, Renato and Cajas Ord{\'o}{\~n}ez, Sebasti{\'a}n Andr{\'e}s and
                  Karamanl{\i}, Kaan Alp and Munnangi, Agastya and Marzullo, Aldo and
                  Marzullo, Alessandro and Ocampo Osorio, Felipe and
                  Lange, Maximin and Celi, Leo Anthony},
  year         = {2027},
  month        = {January},
  howpublished = {Valency Hub / MIT Critical Data},
  url          = {https://github.com/criticaldata/mcharness}
}
```

---

## License

[MIT](https://github.com/criticaldata/mcharness/blob/main/LICENSE).

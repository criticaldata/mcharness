# Worked Example: `criticaldata/judgemaxxing`

[`criticaldata/judgemaxxing`](https://github.com/criticaldata/judgemaxxing) *(private / pre-publication companion study)* is the flagship production benchmark integrated with `mcharness`. All `judgemaxxing`-specific adapters and CLI subcommands remain first-class, backward-compatible modules in this repository:

- **Adapter & ORCD SLURM registry:** [`mcharness/judgemaxxing.py`](../../mcharness/judgemaxxing.py) — registers all 11 arms (`JUDGEMAXXING_ARMS`), dataset source tiers (`synthetic`, `eicu`, `mimic_iv`, `eicu_full`, `insilico`), and MIT ORCD Apptainer `.sbatch` generation (`mcharness list-arms`, `plan-arm`, `run-arm`, `render-sbatch`).
- **H5b covert-logprob micro-experiment:** [`mcharness/h5b.py`](../../mcharness/h5b.py) — 1-command shadow logprob audit (`mcharness run-h5b` / `stage3-h5b`).
- **Dedicated arm runbooks:** [`docs/arms/`](../../docs/arms/) (preserved at their exact paths for all pinned links in `judgemaxxing`):
  - [Stage 1 / Arm A](../../docs/arms/stage1-arm-a.md)
  - [Stage 2 Arm B (Activation Probes)](../../docs/arms/stage2-arm-b-probes.md)
  - [Stage 2 Arm C (Multi-Family Committees)](../../docs/arms/stage2-arm-c-committees.md)
  - [Stage 2 H6 (Open-Weight vs. Frontier)](../../docs/arms/stage2-h6-open-vs-frontier.md)
  - [Track 2b (Turns & Judge Swarms)](../../docs/arms/track2b-turns-swarms.md)
  - [Stage 3 Arm D (Continual Referee)](../../docs/arms/stage3-arm-d-continual.md)
  - [Stage 3 Arm E & H5b (Observer Effect & Covert Logprobs)](../../docs/arms/stage3-arm-e-observer.md)
  - [H7 Mind-Attribution Explorations](../../docs/arms/h7-explorations.md)
- **MIT ORCD Cluster Guide:** [`docs/mit-orcd-guide.md`](../../docs/mit-orcd-guide.md)

## Quick Commands

```bash
# List all registered judgemaxxing arms
mcharness list-arms

# Plan Stage 1 Arm A on credentialed MIMIC-IV (ORCD Apptainer)
mcharness plan-arm stage1-arm-a --source mimic_iv --backend apptainer

# Run Stage 1 Gate 0 leak test locally under subprocess isolation
mcharness run-arm stage1-leak-test --source synthetic --backend subprocess \
  --meta-out work/run_meta.json -- --cases-per-window 4 --cutoff 360 --seed 42

# Render a turnkey MIT ORCD SLURM script with local vLLM + host proxy
mcharness render-sbatch stage3-h5b --source eicu \
  --model meta-llama/Llama-3.2-11B-Vision-Instruct --base-url http://127.0.0.1:18000/v1 \
  --serve-model /orcd/pool/006/lceli_shared/models/Llama-3.2-11B-Vision-Instruct \
  --with-proxy --out work/h5b_eicu.sbatch -- --cases 4 --out /work/out/h5b_eicu.json

# Run offline synthetic H5b covert-logprob smoke test
mcharness run-h5b --source synthetic --mock --cases 4 \
  --out work/h5b_smoke.json --trace-out work/h5b_traces.jsonl --inspect-out work/h5b_inspect.json
```

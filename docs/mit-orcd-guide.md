# MIT ORCD Notes for `mcharness` (Deltas Only)

**Canonical MIT ORCD onboarding guides:** Public MIT ORCD documentation covers general Kerberos/Duo setup, SSH access, Engaging partitions, GPUs, and filesystems; MIT Critical Data members also maintain an internal cheat sheet:

- [MIT ORCD Official Documentation](https://orcd-docs.mit.edu/) *(public)*
- [MIT Critical Data ORCD Computing Cheat Sheet (`criticaldata/mit`)](https://github.com/criticaldata/mit/blob/main/docs/onboarding/orcd-mit-access-computing/cheat-sheet-computing-mit-resources.md) *(private / internal to MIT Critical Data members)*

To avoid maintaining two parallel MIT ORCD guides that drift out of sync, this page only documents rules specific to **`mcharness`** and **`judgemaxxing`**.

## 1. Local Open-Weight Models Only for Credentialed Data

- **Credentialed clinical datasets (`mimic_iv`, `eicu_full`, `insilico`)** are strictly restricted to approved institutional **MIT ORCD** profiles (`allows_credentialed_data=True` on `mit_orcd` only; external cloud GPUs and personal laptops are hard-blocked).
- **Host check:** `run-arm`, `run-h5b`, and `proxy-serve` also refuse credentialed sources unless the machine itself looks like an ORCD compute node: a hostname such as `node1806` ([node names](https://orcd-docs.mit.edu/running-jobs/overview/)) and an `/orcd/pool` directory ([filesystems](https://orcd-docs.mit.edu/filesystems-file-transfer/filesystems/)). Login nodes are refused too, so submit a SLURM job. `render-sbatch` and `proxy-serve --check-only` work on any machine. This catches mistakes; it is not protection against someone who deliberately fakes a hostname.
- Credentialed runs must only talk to **local open-weight model servers** (`vLLM`, `llama.cpp`, `Ollama`, or local `transformers`) inside zero-egress containers (`--net --network=none`), never hosted cloud AI APIs.
- Only public open-access `eicu` (eICU-CRD Demo v2.0.1) may opt in to allowlisted frontier APIs (H6 only, via `--allow-remote-api` plus explicit `--allowed-host`).
- On credentialed runs, `--cache`, `--trace-out`, local `prime-rl` rollouts, and proxy Unix sockets are restricted to owner-only permissions (`0600`) whatever your `umask`, and refuse symlinks or non-regular file targets.

## 2. Guardrails Enforced Automatically by `mcharness render-sbatch`

| Rule | Enforced Behavior |
|---|---|
| Public partition caps | `mit_quicktest` (`0` GPUs, `<= 15m`), `mit_normal` (`0` GPUs, `<= 12h`), `mit_normal_gpu` (`<= 2` GPUs, `<= 6h`), `mit_preemptable` (`<= 4` GPUs, `<= 48h` with `#SBATCH --requeue`); omitted `--time` clamps to the partition cap while explicit over-limit `--time` fails closed |
| Bad preemptable nodes | `--preemptable` automatically adds `#SBATCH --exclude=node1700,node1801,node3209,node3801,node4600` |
| Shared pool mounts | `/orcd/pool/006/lceli_shared` (weights, `.sif` containers, MIMIC-IV) is always mounted `:ro` |
| Stock `.sif` Python overlay | Stock `vllm-0.10.2.sif` lacks `scikit-learn` / `river`; pass `--python-overlay /path/to/site-packages` (bound `:ro` to `/py_overlay`) or populate `${WORK_DIR}/sif_overlay_py312` (auto-appended to container `PYTHONPATH`) |
| RHEL8 / Rocky 8 compute nodes | `--with-proxy` auto-detects `${MCHARNESS_DIR}/.venv/bin/python` for host `MCHARNESS_PYTHON` (outside container-writable mounts), isolates proxy traces/logs in `0700` `${HOST_PROXY_DIR}` (defaulting to `~/orcd/pool/.mcharness_host_proxy/<job>`, outside `${REPO_DIR}`/`${WORK_DIR}`, with a fail-closed mount-overlap check), mounts only `${WORK_DIR}/out` and `${WORK_DIR}/cache` `:rw` (host `${WORK_DIR}/logs` is never writable, and both `${WORK_DIR}/logs` under `REPO_DIR` and `${REPO_DIR}/work/logs` whenever present are hidden from `/repo:ro` by an empty read-only bind), creates per-job socket/scratch dirs with `mktemp -d`, and emits `bwrap --clearenv` only when Bubblewrap ≥ 0.5.0 is installed (`SandboxRunner` still scrubs the environment on Rocky 8 `bwrap 0.4.0`) |
| Apptainer on NFS hygiene | Unsets host `CC`/`CXX` and proxy vars, routes `PROMETHEUS_MULTIPROC_DIR` to node-local `/tmp`, binds `${REPO_DIR}` `:ro` with `PYTHONPATH=/repo`, and honors `${VLLM_SIF:-...}` overrides |
| Pre-commit export gate | Run `mcharness check-export <summary.json>` before committing any output; on credentialed cohorts (`mimic_iv`, `eicu_full`, `insilico`), `check-export` refuses per-patient `cells`, `outcomes`, and token traces (`proxy_traces.jsonl` / `prime_rl.jsonl`) — commit aggregate-only summaries only. For on-cluster Arm D RL rollouts, use `export-traces --format prime-rl --allow-credentialed-local` (retains `dataset_tier="credentialed"` so `check-export` still blocks off-cluster export). |

## 3. Building the Optional Python 3.12 Overlay for Stock `vllm-0.10.2.sif`

On a login node (one time per `WORK_DIR`), install missing pure-Python / wheel packages matching the `.sif` Python ABI (`3.12`) into `${WORK_DIR}/sif_overlay_py312`:

```bash
pip install --target "${WORK_DIR}/sif_overlay_py312" --python-version 3.12 --only-binary=:all: \
  scikit-learn river openai
```

`mcharness render-sbatch` automatically detects `${WORK_DIR}/sif_overlay_py312` at runtime (or pass `--python-overlay /path/to/overlay` to bind a shared read-only overlay to `/py_overlay`).

## 4. Synthetic Live-ORCD Isolation Verification (Apptainer + Bubblewrap)

Before cutting a release or running credentialed clinical cohorts on a new ORCD node image, run this zero-PHI synthetic smoke check on an interactive compute node (`salloc -p mit_quicktest -t 00:15:00`) to confirm real Apptainer and Bubblewrap isolation end-to-end:

```bash
# 1. Confirm Apptainer zero-egress, log masking, and host-proxy isolation on a synthetic job
mkdir -p work/logs work/out work/cache
echo "HOST_LOG_SENTINEL" > work/logs/host_sentinel.log
mcharness render-sbatch stage1-leak-test --source synthetic --hardware orcd-quicktest \
  --with-proxy --base-url mock://offline --out /tmp/orcd_verify.sbatch

# Inspect rendered script, then run an Apptainer isolation probe against the stock .sif:
module load apptainer 2>/dev/null || true
MASK_DIR="$(mktemp -d)"
apptainer exec --containall --cleanenv --net --network=none \
  --bind "${PWD}:/repo:ro" --bind "${MASK_DIR}:/repo/work/logs:ro" \
  --bind "${PWD}/work/out:/work/out:rw" --pwd /repo \
  /orcd/pool/006/lceli_shared/models/gpu-arms/vllm-0.10.2.sif \
  python3 -c '
import os, socket, sys
assert os.listdir("/repo/work/logs") == [], "host logs must be masked"
try:
    socket.create_connection(("1.1.1.1", 443), timeout=2)
    sys.exit("FAIL: outbound TCP succeeded")
except OSError:
    print("PASS: Apptainer zero-egress + /repo/work/logs mask verified")
'
rm -rf "${MASK_DIR}"

# 2. Confirm Bubblewrap network-namespace denial, Unix proxy bridge, and env scrubbing (Rocky 8 bwrap 0.4.0+)
MCHARNESS_SECRET_SENTINEL=should_not_leak \
  mcharness run --name orcd-bwrap-probe --tier synthetic --backend bwrap \
  --hardware orcd-quicktest --with-proxy --upstream http://127.0.0.1:18000/v1 \
  --meta-out work/out/orcd_bwrap_meta.json -- \
  python3 -c '
import os, socket, sys
assert "MCHARNESS_SECRET_SENTINEL" not in os.environ, "env leaked into bwrap"
try:
    socket.create_connection(("1.1.1.1", 443), timeout=2)
    sys.exit("FAIL: outbound TCP succeeded in bwrap")
except OSError:
    print("PASS: Bubblewrap zero-egress + env scrub verified")
'

# 3. Verify synthetic provenance artifact passes the export gate
mcharness check-export work/out/orcd_bwrap_meta.json
```

All three checks should exit `0`, printing `PASS` for Apptainer isolation, Bubblewrap isolation, and `mcharness check-export`.

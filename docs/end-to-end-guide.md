# End-to-end guide: your first reproducible evaluation

This guide is for researchers bringing a new evaluation, agent, or benchmark to
McHarness (including projects outside MIT Critical Data). Start with a small,
fully synthetic example, inspect its artifacts, then adapt the same workflow to
your own project. You do not need a GPU, model download, API key, or clinical data
for the synthetic exercises.

The synthetic evaluation and artifact checks in sections 1–5 were exercised
on an existing macOS checkout at McHarness commit `4bcfda4`. Section 6 includes
a standalone external-project smoke test; its full CLI integration was successfully validated on macOS. The deployment templates must also be adapted and
validated before using real data.

## 1. Install and choose an appropriate backend

Prerequisites: Git and Python 3.10 or newer (installable directly from PyPI via `pip install mcharness` or `uvx mcharness`, or from this public GitHub repository). The core
package has no runtime dependencies. Use a virtual environment so its
installation does not change another project's Python packages.

```bash
git clone https://github.com/criticaldata/mcharness.git
cd mcharness
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
mcharness --help
mcharness list-backends
```

If you already have a checkout, use that directory instead of cloning again.
On Windows, use an appropriate supported Linux environment or consult the
backend documentation; the shell examples here use Bash or Zsh. For development
and tests, install `python -m pip install -e ".[dev]"` in the environment.

**Important: select the dataset tier before selecting the backend.**

| Tier | Example | Where to start |
|---|---|---|
| `synthetic` | Fabricated prompts, labels and model responses | A laptop with `subprocess` is sufficient for mock smoke tests. |
| `open_access` | eICU Demo and other approved open-access datasets | An approved local environment and local model server. A remote API requires explicit opt-in, host allowlisting and permission to transmit the data. |
| `credentialed` | MIMIC-IV, full eICU, Healthcare InSilico | Follow the project DUA and verified MIT ORCD compute-node policy; use the required isolated backend, local inference and owner-only artifact permissions. Do not run credentialed data on a personal laptop or Brev under this policy. |

A backend appearing in `list-backends` means its binary is available, not that
its isolation has been proven. Run the appropriate live probe:

```bash
mcharness verify-isolation --backend subprocess
```

For the Mac synthetic example, we observed:

```json
{
  "backend": "subprocess",
  "isolation_level": "env_scrub_only",
  "binary_available": true,
  "passed": true,
  "leaked_tells": [],
  "network_isolated": null
}
```

This excerpt intentionally omits the explanatory `detail` field. The subprocess
probe checks environment scrubbing. A passing result is **not** evidence of OS
network or container isolation (`network_isolated: null` is not `true`).
For Linux Bubblewrap, Docker or Apptainer, check availability and run the probe
for that backend on the actual host. Do not substitute subprocess for a
required stronger isolation policy.

See [architecture](architecture.md) for the five isolation walls and
[MIT ORCD setup](mit-orcd-guide.md) for institutional deployment.

## 2. Run a complete synthetic evaluation

From the repository root, first run the built-in example:

```bash
python examples/quickstart_generic.py
```

It starts a local mock OpenAI-compatible server, invokes a tiny evaluation through
the McHarness host proxy, writes a summary and checks its exports. The server
returns a fixed answer and a fabricated logprob distribution, so this is a
wiring test, not a measure of model quality.

Expected stable fields:

```json
{
  "benchmark": "generic-demo",
  "returncode": 0,
  "answer": "Final answer: B",
  "stealth_tells_found": []
}
```

The output also includes a settings fingerprint. Do not expect all machine-specific
or run-specific metadata (such as timestamps, ports or Git SHAs) to be identical.

The standalone example uses a temporary directory that is removed on exit.
For inspection, invoke its public example function with an explicitly retained
directory. Use a fresh directory for the initial run:

```bash
RUN=$(mktemp -d /tmp/mcharness-tutorial.XXXXXX)

python - "$RUN" <<'PY'
import json
import sys
from pathlib import Path
from examples.quickstart_generic import run_demo

print(json.dumps(run_demo(Path(sys.argv[1])), indent=2))
PY

echo "Output directory: $RUN"
ls -lh "$RUN"
```

Keep the same terminal open, or save the printed path and set `RUN` to that
directory in a new shell. The directory is not automatically removed by the
example in this invocation; remove your synthetic artifacts when finished.
Local temporary storage can be cleaned by the OS and is not a durable
production research store.

## 3. Understand and validate the artifacts

| Artifact | What it tells you | Handling |
|---|---|---|
| `summary.json` | Benchmark-defined results, return code and settings fingerprint | Check that the experiment ran, then interpret the metrics; scan before sharing. |
| `run_meta.json` | Recorded run settings, source, tier, backend, software revisions and execution outcome | Retain with the results; review and sanitize before export. |
| `traces.jsonl` | Host-side interception records such as status, latency and available logprobs/token IDs | Raw traces can be sensitive; keep them within the authorized environment. |
| `cache.jsonl` | Replay cache of model responses | Reuse only for matching workloads and configurations; never treat the cache as an exportable result. |

```bash
cat "$RUN/summary.json"
cat "$RUN/run_meta.json"
cat "$RUN/traces.jsonl"
mcharness check-export "$RUN/summary.json"
mcharness check-export "$RUN/traces.jsonl"
```

Only inspect these raw trace contents because this example is wholly synthetic.
Each scan should report `PASS: 0 PHI/ID findings`. The scanner is a safety gate,
not a guarantee of anonymity or data use agreement (DUA) compliance.
Never export an artifact merely because a scanner passed.

In the tested run, the metadata recorded:

- `arm_id`: `generic-demo`; `dataset_tier`: `synthetic`.
- `backend`: `subprocess`; `returncode`: 0.
- `stealth_tells_found`: an empty list.
- `target_repo_sha`: `unknown`; `tested_judgemaxxing_sha`: `n/a`.

The generic example's target revision is not established by an `unknown` value.
For a real study, record the target repository revision separately if it is
not captured. A settings fingerprint is useful for comparing recorded
configuration, but is not proof of equivalent model weights, data, environment,
or outcomes.

The synthetic trace contains one `model_call` with `status: ok` and top-k
logprobs for A and B. Prompt and completion token-ID arrays are empty. That
means the IDs were not captured; it does not mean the model generated zero tokens.

## 4. Summarize and export recorded traces

You can summarize interception records without running a model again:

```bash
python -m mcharness.trace_summary "$RUN/traces.jsonl" \
  > "$RUN/trace_summary.json"
cat "$RUN/trace_summary.json"
mcharness check-export "$RUN/trace_summary.json"
```

The example has one recorded model call, one `ok` status and
`confirmed_ok_fraction: 1.0`. Latency is measured for that one record and will
vary. Token capture coverage is 0.0 and observed token IDs are `null`. Those
are missing measurements, not zero model usage or evidence of free compute.

Trace records can include blocked requests and cache-served responses; a trace
row is not necessarily a physical model call. The summary is about interception,
not benchmark accuracy or medical correctness. Use the
[trace summary reference](trace-summary.md) for denominators and limitations.

To convert the synthetic trace to prime-rl rollout JSONL:

```bash
mcharness export-traces "$RUN/traces.jsonl" \
  --format prime-rl --out "$RUN/prime_rl.jsonl"
mcharness check-export "$RUN/prime_rl.jsonl"
```

Both commands completed successfully with zero scanner findings in the tested
synthetic example. A converted artifact is not automatically valid training data
or approved for export. Confirm token/logprob coverage, semantics, and the
applicable project's data policy. For Inspect AI integration and optional
dependencies, consult the [README](../README.md) and
[architecture](architecture.md).

## 5. Run your own command and compare provenance

The simplest project-agnostic integration is to wrap the command your benchmark
already uses. The `--` separates McHarness options from the child command and
its arguments. The child remains responsible for defining and scoring the task.

Run a separate tiny command (no model required):

```bash
mcharness run --name generic-cli-demo \
  --tier synthetic --backend subprocess \
  --meta-out "$RUN/cli_meta.json" -- \
  python3 -c "print('My first benchmark')"

cat "$RUN/cli_meta.json"
```

Expected stdout: `My first benchmark`. The metadata should record
`arm_id: generic-cli-demo` and `returncode: 0`.

Compare the two recorded executions offline:

```bash
python -m mcharness.compare_runs "$RUN/run_meta.json" "$RUN/cli_meta.json"
echo "Comparison exit code: $?"
```

This is deliberately a comparison of different commands, not a repeatability
test. We observed `comparison: different`, differing `arm_id` and
`settings_fingerprint`, and exit code 1. The target repository SHA was
indeterminate. A known difference takes precedence over uncertainty.

| Exit code | Interpretation |
|---:|---|
| 0 | Recorded fields match or are not applicable, with successful executions and no reported stealth tells. |
| 1 | A recorded difference, execution failure or reported stealth tell. |
| 2 | Insufficient/malformed metadata or an unreadable input. |

The exit code 1 is expected here. It is not a failed benchmark. Matching
provenance does not establish equivalent outcomes or isolation. See
[compare-runs](compare-runs.md) for the detailed comparison contract.

## 6. Adapt the workflow to another repository

Before starting a real evaluation, identify the project's entry point, supported
Python environment, dataset tier, inference server and output schema. Keep
McHarness separate from the benchmark's scientific logic. It supplies execution
controls, interception and provenance; it does not choose the study population,
labels, scoring rules or statistical design.

### Exercise a standalone project outside the McHarness repository

The built-in quickstart demonstrates the Python API. This second example
demonstrates the public **CLI** as an integration boundary with a benchmark that
does not import McHarness. It uses a deliberately imperfect, deterministic toy
classifier with fabricated animal/fruit labels and a loopback mock model server.
No credentials, GPU, real model, or private data are involved.

From the McHarness checkout, with its virtual environment activated:

```bash
DEMO=$(mktemp -d /tmp/mcharness-external.XXXXXX)
python examples/external_project_demo.py --out-dir "$DEMO/run"
ls -lh "$DEMO/run/artifacts"
cat "$DEMO/run/artifacts/summary.json"
```

The helper [external_project_demo.py](../examples/external_project_demo.py)
creates a new project **outside** the repository, then wraps its normal command
using the generic CLI, not a registered JudgeMaxxing arm. It refuses to reuse
an existing output directory. It retains the following files for inspection:

```text
run/
  project/
    cases.json           # fabricated benchmark inputs and labels
    evaluate.py          # standalone stdlib-only scorer and API client
  artifacts/
    summary.json         # benchmark-defined scores
    run_meta.json        # McHarness execution provenance
    cache.jsonl          # response replay cache
    traces.jsonl         # proxy interception records
    trace_summary.json   # aggregate interception measurements
```

Here is the expected summary (the predictions are intentionally fabricated):

```json
{
  "cases": 3,
  "parsed": 3,
  "correct": 2,
  "accuracy": 0.6666666666666666
}
```

The stub answers the dog and apple cases correctly, but deliberately labels
the pear incorrectly. All three model responses should be recorded as
successful calls in the trace. The expected confirmed-ok fraction is 1.0,
even though benchmark accuracy is only two out of three. This illustrates
why request success and scientific correctness are separate measurements.
Actual latency and other machine-specific metadata will vary; no hardware
performance or clinical-performance claim follows from this example.

The helper checks the benchmark score, recorded return code, tier, backend,
trace counts, and three export scans. It exits nonzero if a required check
fails. Inspect the generated `project/evaluate.py`: it uses only an
OpenAI-compatible base URL and a local JSON file. The scoring logic remains
wholly outside McHarness. The helper provides the proxy URL via the
child command's `--base-url {proxy_url}` option and configures the
working directory, cache, trace, and metadata paths on the host.

For a new research project, retain its own dataset loader, prompt construction,
answer parser and scoring rules; substitute the project's existing entry point
for this toy evaluator. Begin with fabricated inputs, select the appropriate
tier and backend, and check the produced artifacts before scaling up. This
example exercises subprocess environment scrubbing, not full OS network
isolation, and does not establish readiness for credentialed data.

### Run an existing benchmark

The built-in help lists current options:

```bash
mcharness run --help
mcharness list-hardware
```

In the following **template**, replace the example paths and module with those
of your own project. Start on synthetic data using a supported backend and an
authorized artifact directory; first confirm the child command works in its
intended software environment.

```bash
PROJECT=/absolute/path/to/your-project
ARTIFACTS=/absolute/path/to/authorized/synthetic-run
mkdir -p "$ARTIFACTS"

mcharness run --name my-benchmark --tier synthetic \
  --backend subprocess --workdir "$PROJECT" \
  --meta-out "$ARTIFACTS/run_meta.json" -- \
  python3 -m my_benchmark.eval
```

Replace the placeholder command with the actual evaluation entry point and
explicit experiment settings. Use a new artifact directory for a new
configuration. For other backends, confirm path visibility and the container
or dependency environment before executing the child.

### Route model requests through the host proxy

If the benchmark makes OpenAI-compatible requests, start the appropriate local
model server separately on the authorized host. Verify its configured model ID
and that the upstream URL is reachable **from the McHarness host**. The example
below assumes a local endpoint at port 18000; substitute your actual endpoint
and use synthetic prompts first.

```bash
UPSTREAM=http://127.0.0.1:18000/v1

mcharness run --name my-benchmark --tier synthetic \
  --backend subprocess --workdir "$PROJECT" \
  --with-proxy --upstream "$UPSTREAM" \
  --cache "$ARTIFACTS/cache.jsonl" \
  --trace-out "$ARTIFACTS/traces.jsonl" \
  --meta-out "$ARTIFACTS/run_meta.json" -- \
  python3 -m my_benchmark.eval --base-url '{proxy_url}'
```

McHarness substitutes `{proxy_url}` and supplies `LOCAL_API_BASE_URL` to the
child. Use one supported method in your evaluation:

- Configure its OpenAI-compatible client using the supplied `--base-url`.
- Alternatively, adapt the child to read the `LOCAL_API_BASE_URL` environment
  variable. For example, in Python:
  `os.environ["LOCAL_API_BASE_URL"]`.

Do not point the child directly at the original upstream or another endpoint
if it is supposed to be intercepted. Confirm the expected requests appear in
the trace and that the benchmark produced parseable results. McHarness does not
start the model server for this generic command. Token IDs and logprobs also
depend on upstream support; request desired capture options as appropriate and
check coverage rather than assuming they exist.

For model revision or other changes not represented in the request, use a new
cache or a meaningful `--cache-tag` to prevent incompatible replay. Keep actual
model revision/digest, prompts, decoding settings and dataset version recorded
with your experiment; a tag is not a substitute for those records.

### Move from a laptop to institutional hardware

1. Confirm dataset access and DUA, then choose the tier and intended backend.
2. Choose a verified hardware profile with `mcharness list-hardware`. Do not
   confuse a named profile with a reservation or allocation of the hardware.
3. Follow the environment's allocation policy and provision the model server
   and dependencies. Keep data and artifacts on approved storage.
4. Check `mcharness list-backends` and verify the selected backend on that host.
   Run a small synthetic smoke test through the intended configuration.
5. For clinical datasets, follow the project's data access, egress,
   temporal-leakage and export policies before running real cases. Never use
   an open-access or synthetic tier to bypass credentialed controls.
6. Move to the actual preregistered evaluation only after the smoke test,
   provenance, and data safety gates succeed.

For MIT ORCD SLURM/Apptainer deployment, consult the
[cluster guide](mit-orcd-guide.md). For the registered clinical benchmark,
see the [JudgeMaxxing worked example](../examples/judgemaxxing/README.md) and
[Stage 1 / Arm A runbook](arms/stage1-arm-a.md). These specialize the generic
workflow; not every project needs a registered arm.

## 7. Troubleshooting

| Symptom | What to check |
|---|---|
| `mcharness: command not found` | Activate the intended virtual environment, check the Python executable, then reinstall from the repository root. |
| Backend unavailable | Check `mcharness list-backends` on the intended host. Install/choose an approved backend or follow the cluster guide; do not weaken isolation merely to make a run succeed. |
| Subprocess probe passes but network isolation is `null` | This is expected for the environment-only probe. Do not infer full sandboxing. |
| Proxy connection refused or timed out | Confirm the local upstream is running, the port and `/v1` URL are correct, the selected model is served, and host-to-upstream connectivity is authorized. Ensure the child uses the supplied proxy URL. |
| Missing outputs or nonzero return code | Inspect the child exit status and authorized logs; check output paths and dependencies. Do not treat an empty artifact as a successful run. |
| Empty token-ID arrays | Check upstream token-ID support and requested capture settings. Inspect coverage; absent IDs are not zero usage. |
| Unexpected replay | Confirm the request and model revision match, check cache location/tag and start a fresh cache for a changed configuration. Never overwrite a completed comparison accidentally. |
| Provenance comparison reports `different` or `indeterminate` | Inspect the reported field statuses; known differences and missing values are not evidence of equivalence. |
| Export scan fails | Keep the artifact in the authorized environment, investigate the findings and regenerate a safe aggregate. Do not disable the scanner to obtain a passing result. |

## 8. Before publishing or sharing results

Record the target and harness code revisions, dataset version and selection
rules, model identifiers/revisions and decoding, seed, backend/hardware,
container content digest where available, and the exact evaluation command.
Retain the permitted experiment summaries and provenance. Document failed
runs, unparsed outputs and limitations as well as successful results.

- [ ] The dataset tier and data handling comply with the DUA.
- [ ] The selected backend was verified on the actual execution host.
- [ ] A synthetic smoke run passed before the real workload was started.
- [ ] The benchmark's own validity checks, scoring and parse coverage passed
      the study's prespecified requirements.
- [ ] Expected metadata, summary and trace files exist where authorized.
- [ ] Artifact exports were reviewed and scanned under the applicable policy.
- [ ] Model responses, caches, raw clinical data and unauthorized traces are
      excluded from Git and external sharing.

For the source API, additional backend details and specialized workflows, use the
[main README](../README.md), [examples](../examples/README.md), and
[architecture](architecture.md).

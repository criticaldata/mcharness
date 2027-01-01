# Native Messages verification

Scope: issue [#45](https://github.com/criticaldata/mcharness/issues/45).
The existing standard-library HTTP opener, routing and host interception
pipeline are reused; no runtime dependency is added. The SDK is optional
for one integration test and is not part of the harness runtime.

## Request and response contract

- Native JSON and SSE are forwarded to the configured host upstream. Routes
  with an API root, `/v1`, or `/v1/messages` are normalized once.
- The version header and canonical native endpoint participate in the
  existing SHA-256 full-payload cache key. Different providers, API versions,
  upstream ports, and request parameters do not alias. Cache replay still
  reruns the policy hooks. Existing OpenAI keys remain unchanged.
- The native response preserves its content blocks, stop reason and usage.
  The host buffers SSE, validates message and content-block framing, and
  emits the original parsed event sequence after interception. Truncated
  or error streams are never accepted as successful cache entries.
- The trace's optional `reported_input_tokens` and `reported_output_tokens`
  are provider claims, not counts of captured token IDs. The existing
  trace-summary reports unavailable raw token capture as null counts,
  with coverage 0 when successful records lack IDs.

## Safety boundary

TCP requires a separate client authentication token for native Messages
requests. Both SDK-style x-api-key and bearer authentication are accepted
against this local token; duplicate or ambiguous credentials are rejected.
Unix sockets remain owner-only. The host supplies its own real upstream key
only to the canonical HTTPS Anthropic API, never forwarding client headers
or a real upstream key into the sandbox. Open-access and credentialed
tier checks remain enforced before and after interception. URL-based image
and document content uses the existing media validation. Provider-hosted
tools and remote MCP connections are blocked rather than treated as an
ordinary local tool invocation.

The opt-in runner env is intentionally not blind: it records the
ANTHROPIC_* names as possible observer cues. Its only allowed values are
the matching local bridge and generated local token. Native signed thinking
blocks that would require control-tag rewriting are rejected rather than
modified and forwarded with an invalid signature.

## Reproduction

```bash
python -m pip install -e '.[dev]'
pytest -o addopts='' -q tests/test_anthropic_wire.py
ruff check .
pytest --durations=3
# Optional real SDK against the local keyless fixture:
python -m pip install anthropic==2.25.0
pytest -o addopts='' -q tests/test_anthropic_wire.py::test_optional_official_sdk_json_and_stream
```

The fixture is synthetic and offline: it tests wire behavior, not clinical
model accuracy or performance. No patient data, real API credentials, or
paid remote requests are needed. The suite covers routing, both
authentication formats, host-only secrets, cache separation and replay,
SSE framing and error paths, controls in system and nested tool content,
tier/URL rules, and usage reporting. Live TCP, Unix bridge and Bubblewrap
tests are included; tests explicitly skip unavailable local socket or
namespace facilities. Full Claude Code CLI workflows and beta headers
require additional testing before support can be claimed.

Protocol reference: [Messages API](https://platform.claude.com/docs/en/api/messages/create)
and [Streaming Messages](https://platform.claude.com/docs/en/build-with-claude/streaming).

### Observed development checks (2026-12-31)

- Python 3.12.16, native tests: **42 passed, 2 skipped** (Unix socket and
  Bubblewrap unavailable in the development executor).
- The optional official Anthropic Python SDK 2.25.0 was installed and
  returned the expected local JSON and SSE responses. Full native test
  coverage of the new wire helper: **95.71%** (line + branch).
- Ruff passed. Baseline checkout `5c1d367`: 128 passed, 20 failed,
  54 subtests passed; the candidate: 170 passed, 20 failed, 2 skipped,
  54 subtests passed. The 20 failed test identities were identical:
  19 socket permission failures (AF_UNIX) and one existing host/SLURM
  assertion. The repository-wide 95% target is therefore **not verified
  locally**; normal Linux CI and a live Bubblewrap environment remain
  required. No exception or skip was added to the existing upstream tests.

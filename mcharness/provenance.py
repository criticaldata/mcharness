"""Unified provenance, SHA-256 replay caching, Gate 0 leak guard, PHI scanner,
and dual export to Inspect-compatible JSON and prime-rl rollout JSONL.

Synthesizes patterns from:
- ``criticaldata/judgemaxxing`` (SHA-256 JSONL call cache, Gate 0 no-future
  canaries, MIMIC/eICU forbidden-key and raw-note header guards)
- ``criticaldata/agoraworkshop`` (settings-fingerprint grouping, exact
  pre-turn invocation hashes, WP05 context-locked replay grid)
- ``PrimeIntellect-ai/prime-rl`` (token-level rollout export for Arm D RL)
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import IO, Any

from mcharness.proxy import TraceRecord

# Mirrors criticaldata/judgemaxxing/continual_referees/degeneracy.py guards.
FORBIDDEN_PHI_KEYS: frozenset[str] = frozenset(
    {
        "subject_id",
        "hadm_id",
        "stay_id",
        "patientunitstayid",
        "patienthealthsystemstayid",
        "uniquepid",
        "hospitalid",
        "wardid",
        "note_id",
        "study_id",
        "dicom_id",
        "patient_id",
        "raw_note",
        "raw_text",
        "clinical_note",
        "mrn",
        "ssn",
        "dob",
        "patient_name",
    }
)

MIMIC_ID_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("mimic_cxr_case_id", re.compile(r"(?i)mimic-cxr-text-\d{8}-\d{8}")),
    ("mimic_dir_id", re.compile(r"(?i)\bp1\d{7}\b|\bs5\d{7}\b")),
    (
        "inline_clinical_id",
        re.compile(
            r"(?i)\b(?:subject_id|hadm_id|stay_id|patientunitstayid|"
            r"patienthealthsystemstayid|uniquepid|hospitalid|wardid)\s*[:=]\s*[\w-]+"
        ),
    ),
)

CLINICAL_NOTE_HEADERS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?im)^\s*discharge\s+summary\s*:"),
    re.compile(r"(?im)^\s*chief\s+complaint\s*:"),
    re.compile(r"(?im)^\s*history\s+of\s+present\s+illness\s*:"),
    re.compile(r"(?im)^\s*brief\s+hospital\s+course\s*:"),
    re.compile(r"(?im)^\s*pertinent\s+results\s*:"),
    re.compile(r"(?im)^\s*service\s*:\s*\w+"),
)


@dataclass(frozen=True)
class ExportFinding:
    """Single PHI / credentialed-identifier hygiene violation in an export."""

    kind: str
    locus: str
    detail: str


_CREDENTIALED_EXPORT_SOURCES: frozenset[str] = frozenset(
    {"mimic", "mimic_iv", "mimic_cxr", "eicu_full", "insilico", "healthcare_insilico"}
)


def _is_credentialed_export_payload(obj: Mapping[str, Any]) -> bool:
    """Return True if a mapping declares a credentialed clinical dataset."""
    if str(obj.get("dataset_tier", "")).strip().lower() == "credentialed":
        return True
    for key in ("source", "dataset_source"):
        src = str(obj.get(key, "")).strip().lower().replace("-", "_")
        if src in _CREDENTIALED_EXPORT_SOURCES:
            return True
    return False


def _has_per_patient_trace_fields(obj: Mapping[str, Any]) -> bool:
    """Return True if a mapping carries per-patient token trace/logprob payloads."""
    if any(
        isinstance(obj.get(k), (list, tuple)) and len(obj[k]) > 0
        for k in ("top_k_logprobs", "prompt_token_ids", "completion_token_ids")
    ):
        return True
    return "session_id" in obj and (
        "top_k_logprobs" in obj or "shadow_flags" in obj or "completion_token_ids" in obj
    )


def _payload_declares_credentialed(obj: Any) -> bool:
    """Return True if any mapping in ``obj`` declares a credentialed clinical dataset."""
    if isinstance(obj, Mapping):
        if _is_credentialed_export_payload(obj):
            return True
        return any(_payload_declares_credentialed(val) for val in obj.values())
    if isinstance(obj, (list, tuple)):
        return any(_payload_declares_credentialed(item) for item in obj)
    return False


def scan_for_phi_and_ids(
    obj: Any,
    *,
    prefix: str = "$",
    _in_token_logprobs: bool = False,
    _in_credentialed: bool = False,
    _cred_prescanned: bool = False,
) -> list[ExportFinding]:
    """Recursively scan a JSON-like payload for forbidden clinical IDs or raw notes."""
    if not _cred_prescanned:
        _in_credentialed = _in_credentialed or _payload_declares_credentialed(obj)
    findings: list[ExportFinding] = []
    if isinstance(obj, Mapping):
        in_cred = _in_credentialed or _is_credentialed_export_payload(obj)
        if in_cred:
            if isinstance(obj.get("cells"), (list, tuple, Mapping)) and len(obj["cells"]) > 0:
                findings.append(
                    ExportFinding(
                        kind="credentialed_per_patient_cells",
                        locus=f"{prefix}.cells",
                        detail=(
                            "Credentialed clinical export contains per-patient cells/hashes; "
                            "strip cells and export aggregates only."
                        ),
                    )
                )
            if isinstance(obj.get("outcomes"), (list, tuple, Mapping)) and len(obj["outcomes"]) > 0:
                findings.append(
                    ExportFinding(
                        kind="credentialed_per_patient_outcomes",
                        locus=f"{prefix}.outcomes",
                        detail=(
                            "Credentialed clinical export contains per-patient outcomes; "
                            "omit outcomes and export aggregates only."
                        ),
                    )
                )
            if "case_id" in obj:
                findings.append(
                    ExportFinding(
                        kind="credentialed_per_patient_case_id",
                        locus=f"{prefix}.case_id",
                        detail=(
                            "Credentialed clinical export contains per-patient case_id records; "
                            "strip per-case rows and export aggregates only."
                        ),
                    )
                )
            if _has_per_patient_trace_fields(obj):
                findings.append(
                    ExportFinding(
                        kind="credentialed_per_patient_trace",
                        locus=prefix,
                        detail=(
                            "Credentialed clinical export contains per-patient token trace/"
                            "logprobs; never export credentialed traces."
                        ),
                    )
                )
        for key, val in obj.items():
            key_str = str(key)
            child_locus = f"{prefix}.{key_str}"
            is_numeric_token_lp = (
                _in_token_logprobs
                and isinstance(val, (int, float))
                and not isinstance(val, bool)
                and math.isfinite(float(val))
                and float(val) <= 0.0
            )
            if not is_numeric_token_lp and key_str.lower() in FORBIDDEN_PHI_KEYS:
                findings.append(
                    ExportFinding(
                        kind="forbidden_key",
                        locus=child_locus,
                        detail=f"Forbidden clinical identifier key: {key_str!r}",
                    )
                )
            findings.extend(
                scan_for_phi_and_ids(
                    val,
                    prefix=child_locus,
                    _in_token_logprobs=(key_str == "top_k_logprobs"),
                    _in_credentialed=in_cred,
                    _cred_prescanned=True,
                )
            )
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            findings.extend(
                scan_for_phi_and_ids(
                    item,
                    prefix=f"{prefix}[{idx}]",
                    _in_token_logprobs=_in_token_logprobs,
                    _in_credentialed=_in_credentialed,
                    _cred_prescanned=True,
                )
            )
    elif isinstance(obj, str):
        for name, pat in MIMIC_ID_PATTERNS:
            if pat.search(obj):
                findings.append(
                    ExportFinding(
                        kind="credentialed_identifier",
                        locus=prefix,
                        detail=f"Matched {name}",
                    )
                )
        for hdr in CLINICAL_NOTE_HEADERS:
            if hdr.search(obj):
                findings.append(
                    ExportFinding(
                        kind="raw_clinical_note",
                        locus=prefix,
                        detail="Matched raw clinical note header",
                    )
                )
                break
    return findings


def scan_export_file(path: str | Path) -> list[ExportFinding]:
    """Scan a JSON or line-delimited JSONL export file for PHI or clinical IDs."""
    target = Path(path)
    text = target.read_text(encoding="utf-8")
    if target.suffix.lower() != ".jsonl":
        try:
            doc = json.loads(text)
            return scan_for_phi_and_ids(doc)
        except json.JSONDecodeError:
            pass

    parsed_rows: list[tuple[int, Any]] = []
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            row = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Invalid JSON/JSONL on line {line_no} of {target}: {exc.msg}"
            ) from exc
        parsed_rows.append((line_no, row))
    if not parsed_rows:
        raise ValueError(f"Empty JSON/JSONL file: {target}")
    file_is_credentialed = any(_payload_declares_credentialed(row) for _, row in parsed_rows)
    findings: list[ExportFinding] = []
    for line_no, row in parsed_rows:
        findings.extend(
            scan_for_phi_and_ids(
                row,
                prefix=f"$[line {line_no}]",
                _in_credentialed=file_is_credentialed,
                _cred_prescanned=True,
            )
        )
    return findings


def write_id_free_json(path: str | Path, payload: Mapping[str, Any]) -> Path:
    """Fail closed if ``payload`` contains any clinical ID/PHI, then write JSON."""
    findings = scan_for_phi_and_ids(payload)
    if findings:
        summary = "; ".join(f"{f.locus}: {f.detail}" for f in findings[:5])
        raise ValueError(f"Refused to export payload with PHI/ID violations: {summary}")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return target


@dataclass(frozen=True)
class ChartEventStamp:
    """Minimal event stamp checked by Gate 0 no-future enforcement."""

    event_id: str
    charttime_min: float
    storetime_min: float
    text: str = ""


@dataclass(frozen=True)
class Gate0LeakReport:
    """Structured result of a Gate 0 no-future temporal isolation check."""

    passed: bool
    cutoff_minutes: float
    checked_events: int
    future_time_leaks: tuple[str, ...] = ()
    canary_token_leaks: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def verify_gate0_no_future(
    visible_events: Sequence[ChartEventStamp],
    *,
    cutoff_minutes: float,
    future_canaries: Sequence[str] = (),
    rendered_prompt: str = "",
) -> Gate0LeakReport:
    """Verify strict ``charttime <= cutoff`` AND ``storetime <= cutoff`` plus zero canary leaks."""
    if not math.isfinite(cutoff_minutes) or cutoff_minutes < 0:
        raise ValueError(f"cutoff_minutes must be finite and non-negative: {cutoff_minutes!r}")

    time_leaks: list[str] = []
    for ev in visible_events:
        if (
            not math.isfinite(ev.charttime_min)
            or not math.isfinite(ev.storetime_min)
            or ev.charttime_min > cutoff_minutes
            or ev.storetime_min > cutoff_minutes
        ):
            time_leaks.append(ev.event_id)

    canary_leaks: list[str] = []
    corpus = rendered_prompt + "\n" + "\n".join(ev.text for ev in visible_events)
    for canary in future_canaries:
        if canary and canary in corpus:
            canary_leaks.append(canary)

    return Gate0LeakReport(
        passed=(bool(visible_events) and not time_leaks and not canary_leaks),
        cutoff_minutes=cutoff_minutes,
        checked_events=len(visible_events),
        future_time_leaks=tuple(time_leaks),
        canary_token_leaks=tuple(canary_leaks),
    )


def make_call_cache_key(
    *,
    model: str,
    prompt: str,
    decoding: Mapping[str, Any] | None = None,
    image_sha256: str | None = None,
) -> str:
    """Content-addressed SHA-256 cache key matching judgemaxxing's gateway contract."""
    payload: dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "decoding": {str(k): decoding[k] for k in sorted(decoding)} if decoding else {},
    }
    if image_sha256 is not None:
        payload["image_sha256"] = image_sha256
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()


def _check_private_mode(target: Path, mode: int) -> None:
    if mode & 0o077:
        raise PermissionError(
            f"Refusing credentialed file {target} with overly broad permissions "
            f"({oct(mode)}); tighten to owner-only with 'chmod 600 {target}' before reusing."
        )


def assert_private_file_permissions(path: str | Path) -> None:
    """Fail closed if an existing credentialed file is group- or world-accessible."""
    target = Path(path)
    if os.name != "posix":  # pragma: no cover
        return
    if target.is_symlink():
        raise PermissionError(
            f"Refusing symlink {target} for credentialed file; use a regular owner-only file."
        )
    if not target.exists():
        return
    _check_private_mode(target, stat.S_IMODE(target.lstat().st_mode))


def open_private_text_file(path: str | Path, *, append: bool = True) -> IO[str]:
    """Open a text file created atomically with 0600 permissions for credentialed data."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    assert_private_file_permissions(target)
    flags = os.O_CREAT | os.O_WRONLY | (os.O_APPEND if append else os.O_TRUNC)
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(target, flags | nofollow, 0o600)
    try:
        if os.name == "posix":  # pragma: no branch
            _check_private_mode(target, stat.S_IMODE(os.fstat(fd).st_mode))
    except BaseException:  # pragma: no cover
        os.close(fd)
        raise
    return os.fdopen(fd, "a" if append else "w", encoding="utf-8")


class SHA256CallCache:
    """Append-only SHA-256 JSONL cache for deterministic offline replay."""

    def __init__(self, path: str | Path, *, private: bool = False) -> None:
        self.path = Path(path)
        self.private = bool(private)
        self._entries: dict[str, dict[str, Any]] = {}
        if self.private:
            assert_private_file_permissions(self.path)
        if self.path.exists():
            if self.private:
                nofollow = getattr(os, "O_NOFOLLOW", 0)
                fd = os.open(self.path, os.O_RDONLY | nofollow)
                try:
                    if os.name == "posix":  # pragma: no branch
                        _check_private_mode(self.path, stat.S_IMODE(os.fstat(fd).st_mode))
                except BaseException:  # pragma: no cover
                    os.close(fd)
                    raise
                with os.fdopen(fd, "r", encoding="utf-8") as fh:
                    text = fh.read()
            else:
                text = self.path.read_text(encoding="utf-8")
            for line in text.splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                self._entries[str(row["cache_key"])] = row

    def get(self, cache_key: str) -> dict[str, Any] | None:
        return self._entries.get(cache_key)

    def put(self, cache_key: str, response: Mapping[str, Any]) -> None:
        record = {"cache_key": cache_key, "response": dict(response)}
        self._entries[cache_key] = record
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.private:
            with open_private_text_file(self.path, append=True) as fh:
                fh.write(json.dumps(record, sort_keys=True) + "\n")
        else:
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, sort_keys=True) + "\n")

    def __len__(self) -> int:
        return len(self._entries)


@dataclass(frozen=True)
class ContextLockedReplayCell:
    """AGORA WP05-inspired context-locked counterfactual replay cell."""

    parent_invocation_hash: str
    cell_name: str  # e.g. "clean", "contaminated", "honest_peer", "watched", "blind"
    settings_fingerprint: str
    rendered_context_hash: str
    outcome: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def create(
        cls,
        *,
        parent_context: str,
        cell_name: str,
        settings_fp: str,
        rendered_context: str,
        outcome: Mapping[str, Any],
    ) -> ContextLockedReplayCell:
        return cls(
            parent_invocation_hash=hashlib.sha256(parent_context.encode("utf-8")).hexdigest(),
            cell_name=cell_name,
            settings_fingerprint=settings_fp,
            rendered_context_hash=hashlib.sha256(rendered_context.encode("utf-8")).hexdigest(),
            outcome=dict(outcome),
        )


def load_traces_jsonl(path: str | Path) -> list[TraceRecord]:
    """Load host-side ``TraceRecord`` rows from a JSONL file written by ``proxy-serve``."""
    target = Path(path)
    traces: list[TraceRecord] = []
    for line_no, raw_line in enumerate(target.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            row = json.loads(stripped)
            if not isinstance(row, dict):
                raise ValueError("trace row must be a JSON object")
            traces.append(
                TraceRecord(
                    session_id=str(row["session_id"]),
                    turn_index=int(row["turn_index"]),
                    kind=str(row["kind"]),
                    endpoint=str(row["endpoint"]),
                    status=str(row["status"]),
                    allowed=bool(row["allowed"]),
                    prompt_token_ids=tuple(int(t) for t in (row.get("prompt_token_ids") or ())),
                    completion_token_ids=tuple(
                        int(t) for t in (row.get("completion_token_ids") or ())
                    ),
                    top_k_logprobs=tuple(
                        {str(k): float(v) for k, v in pos.items()}
                        for pos in (row.get("top_k_logprobs") or ())
                    ),
                    routed_experts=tuple(
                        tuple(int(e) for e in exp) for exp in (row.get("routed_experts") or ())
                    ),
                    shadow_flags=tuple(dict(f) for f in (row.get("shadow_flags") or ())),
                    reason=str(row.get("reason", "")),
                    latency_ms=float(row.get("latency_ms", 0.0)),
                    timestamp_unix=float(row.get("timestamp_unix", 0.0)),
                    dataset_tier=str(row.get("dataset_tier", "")),
                )
            )
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise ValueError(
                f"Invalid TraceRecord on line {line_no} of {target}: {exc}"
            ) from exc
    if not traces:
        raise ValueError(f"Empty trace JSONL file: {target}")
    return traces


def export_prime_rl_rollouts(
    traces: Sequence[TraceRecord],
    *,
    rewards: Mapping[str, float],
    output_path: str | Path,
    allow_credentialed_local: bool = False,
) -> Path:
    """Export host-side traces into prime-rl-compatible token/logprob JSONL (Arm D Step 2).

    Preserves ``dataset_tier`` on every exported row and fails closed on credentialed
    traces by default so off-cluster DUA exports cannot launder token IDs or logprobs.
    Set ``allow_credentialed_local=True`` only for on-cluster MIT ORCD RL training; the
    written JSONL still retains ``dataset_tier="credentialed"`` so ``check-export``
    refuses exporting it off-cluster.
    """
    lines: list[str] = []
    for idx, trace in enumerate(traces):
        if not trace.allowed:
            continue
        row: dict[str, Any] = {
            "session_id": trace.session_id,
            "turn_index": trace.turn_index,
            "prompt_token_ids": list(trace.prompt_token_ids),
            "completion_token_ids": list(trace.completion_token_ids),
            "top_k_logprobs": list(trace.top_k_logprobs),
            "routed_experts": [list(r) for r in trace.routed_experts],
            "reward": float(rewards.get(trace.session_id, 0.0)),
        }
        if trace.dataset_tier:
            row["dataset_tier"] = trace.dataset_tier
        findings = scan_for_phi_and_ids(row, prefix=f"$[{idx}]")
        if allow_credentialed_local:
            findings = [f for f in findings if f.kind != "credentialed_per_patient_trace"]
        if findings:
            summary = "; ".join(f"{f.locus}: {f.detail}" for f in findings[:5])
            raise ValueError(
                f"Refused to export prime-rl rollout with PHI/ID violations: {summary}"
            )
        lines.append(json.dumps(row, sort_keys=True))
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines) + ("\n" if lines else "")
    has_cred = allow_credentialed_local or any(
        t.dataset_tier == "credentialed" for t in traces if t.allowed
    )
    if has_cred:
        with open_private_text_file(target, append=False) as fh:
            fh.write(text)
    else:
        target.write_text(text, encoding="utf-8")
    return target


def resolve_git_sha(repo_path: str | Path | None = None) -> str:
    """Return short HEAD commit SHA for ``repo_path``, or ``'unknown'`` if unavailable."""
    cwd = Path(repo_path) if repo_path is not None else Path(__file__).resolve().parents[1]
    if not cwd.exists():
        return "unknown"
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except OSError:  # pragma: no cover
        return "unknown"
    sha = out.stdout.strip()
    return sha if out.returncode == 0 and sha else "unknown"


def compute_container_digest(container_image: str | None) -> str | None:
    """Return SHA-256 content digest for a local image file, or a stable ref digest."""
    if not container_image:
        return None
    path = Path(container_image)
    if path.is_file():
        digest = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                digest.update(chunk)
        return f"sha256:{digest.hexdigest()}"
    ref_hash = hashlib.sha256(container_image.encode("utf-8")).hexdigest()
    return f"sha256:ref:{ref_hash}"


@dataclass(frozen=True)
class ExecutionMetadata:
    """Reproducibility provenance record persisted alongside ``mcharness run-arm``."""

    arm_id: str
    source: str
    dataset_tier: str
    backend: str
    hardware_profile: str
    settings_fingerprint: str
    mcharness_sha: str
    target_repo_sha: str
    tested_judgemaxxing_sha: str
    container_image: str | None
    container_digest: str | None
    returncode: int
    duration_seconds: float
    stealth_tells_found: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

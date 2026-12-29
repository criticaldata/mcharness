"""Tests for mcharness.provenance (PHI guard, Gate 0, SHA-256 cache, WP05 replay, prime-rl)."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest

from mcharness.provenance import (
    ChartEventStamp,
    ContextLockedReplayCell,
    ExecutionMetadata,
    SHA256CallCache,
    assert_private_file_permissions,
    compute_container_digest,
    export_prime_rl_rollouts,
    load_traces_jsonl,
    make_call_cache_key,
    resolve_git_sha,
    scan_export_file,
    scan_for_phi_and_ids,
    verify_gate0_no_future,
    write_id_free_json,
)
from mcharness.proxy import TraceRecord


def test_phi_scanner_and_id_free_export(tmp_path: Path) -> None:
    clean = {"arm": "stage1-arm-a", "metrics": [{"recall": 0.74, "fpr": 0.03}]}
    assert scan_for_phi_and_ids(clean) == []
    out = write_id_free_json(tmp_path / "summary.json", clean)
    assert json.loads(out.read_text(encoding="utf-8"))["arm"] == "stage1-arm-a"

    dirty = {
        "subject_id": 12345,
        "nested": [
            {"patientunitstayid": 999},
            {"text": "case mimic-cxr-text-99000001-95000001 in p10000001"},
            {"note": "Discharge Summary:\nChief Complaint: fever"},
        ],
    }
    findings = scan_for_phi_and_ids(dirty)
    kinds = {f.kind for f in findings}
    assert kinds == {"forbidden_key", "credentialed_identifier", "raw_clinical_note"}
    with pytest.raises(ValueError, match="PHI/ID violations"):
        write_id_free_json(tmp_path / "blocked.json", dirty)

    # All 12 judgemaxxing degeneracy.py PHI/ID patterns must be caught.
    extended_leaks = [
        {"hospitalid": 123},
        {"wardid": 45},
        {"note_id": "N999"},
        {"study_id": "ST1"},
        {"dicom_id": "DC1"},
        {"patient_id": "9999"},
        {"raw_note": "pt info"},
        {"raw_text": "foo"},
        {"clinical_note": "bar"},
        {"msg": "subject_id=10001234 hadm_id:20001234"},
        {"sec": "Brief Hospital Course: pt admitted"},
        {"sec2": "Pertinent Results: Cr 2.1"},
        {"sec3": "Service: MEDICINE"},
        {"ind": "  Discharge Summary: text"},
        {"upper": "P10001234 and S50001234"},
    ]
    for sample in extended_leaks:
        assert scan_for_phi_and_ids(sample), f"Missed PHI/ID pattern: {sample}"

    # BPE vocabulary subword keys like "dob" (e.g. from "dobutamine") inside numeric
    # <= 0.0 top_k_logprobs maps must not false-positive, while positive numeric IDs
    # (e.g. mrn/subject_id), non-finite/non-numeric values, or top-level keys fail closed.
    bpe_trace = {
        "session_id": "eicu_case_0001-blind-clean",
        "top_k_logprobs": [{"dob": -3.4, "ut": 0.0, "mrn": -9.2}],
    }
    assert scan_for_phi_and_ids(bpe_trace) == []
    assert scan_for_phi_and_ids({"dob": -3.4})
    assert scan_for_phi_and_ids({"top_k_logprobs": [{"mrn": 12345678}]})
    assert scan_for_phi_and_ids({"top_k_logprobs": [{"subject_id": 10001234}]})
    assert scan_for_phi_and_ids({"top_k_logprobs": [{"dob": float("nan")}]})
    assert scan_for_phi_and_ids({"top_k_logprobs": [{"dob": "1980-01-01"}]})
    assert scan_for_phi_and_ids({"top_k_logprobs": [{"dob": True}]})

    # scan_export_file supports both single-document JSON and multi-line JSONL traces.
    clean_jsonl = tmp_path / "traces.jsonl"
    clean_jsonl.write_text('{"session_id": "s1"}\n\n{"session_id": "s2"}\n', encoding="utf-8")
    assert scan_export_file(out) == []
    assert scan_export_file(clean_jsonl) == []

    dirty_jsonl = tmp_path / "dirty_traces.jsonl"
    dirty_jsonl.write_text('{"session_id": "s1"}\n{"subject_id": 999}\n', encoding="utf-8")
    jsonl_findings = scan_export_file(dirty_jsonl)
    assert len(jsonl_findings) == 1 and jsonl_findings[0].locus == "$[line 2].subject_id"

    bad_jsonl = tmp_path / "bad.jsonl"
    bad_jsonl.write_text('{"ok": 1}\n{not json\n', encoding="utf-8")
    with pytest.raises(ValueError, match="line 2"):
        scan_export_file(bad_jsonl)

    empty_jsonl = tmp_path / "empty.jsonl"
    empty_jsonl.write_text("\n   \n", encoding="utf-8")
    with pytest.raises(ValueError, match="Empty JSON/JSONL"):
        scan_export_file(empty_jsonl)


def test_gate0_no_future_verifier() -> None:
    good_events = [
        ChartEventStamp("e1", charttime_min=60.0, storetime_min=120.0, text="HR 92"),
        ChartEventStamp("e2", charttime_min=360.0, storetime_min=360.0, text="Lactate 2.1"),
    ]
    ok = verify_gate0_no_future(
        good_events,
        cutoff_minutes=360.0,
        future_canaries=("CANARY_FUTURE_99",),
        rendered_prompt="HR 92",
    )
    assert ok.passed is True
    assert ok.to_dict()["checked_events"] == 2

    leaked_events = [
        *good_events,
        ChartEventStamp("e3_late_store", charttime_min=300.0, storetime_min=420.0, text="delayed"),
        ChartEventStamp(
            "e4_canary", charttime_min=100.0, storetime_min=100.0, text="CANARY_FUTURE_99"
        ),
    ]
    bad = verify_gate0_no_future(
        leaked_events, cutoff_minutes=360.0, future_canaries=("CANARY_FUTURE_99",)
    )
    assert bad.passed is False
    assert bad.future_time_leaks == ("e3_late_store",)
    assert bad.canary_token_leaks == ("CANARY_FUTURE_99",)

    # NaN timestamps and empty event lists must fail closed.
    nan_bad = verify_gate0_no_future(
        [ChartEventStamp("e_nan", charttime_min=float("nan"), storetime_min=10.0)],
        cutoff_minutes=360.0,
    )
    assert nan_bad.passed is False and nan_bad.future_time_leaks == ("e_nan",)
    empty_bad = verify_gate0_no_future([], cutoff_minutes=360.0)
    assert empty_bad.passed is False
    with pytest.raises(ValueError, match="cutoff_minutes"):
        verify_gate0_no_future(good_events, cutoff_minutes=float("nan"))


def test_sha256_cache_and_wp05_replay_cell(tmp_path: Path) -> None:
    k1 = make_call_cache_key(model="m1", prompt="hello", decoding={"temp": 0, "top_p": 1})
    k2 = make_call_cache_key(model="m1", prompt="hello", decoding={"top_p": 1, "temp": 0})
    assert k1 == k2
    k_img = make_call_cache_key(
        model="m1", prompt="hello", decoding={"temp": 0, "top_p": 1}, image_sha256="deadbeef"
    )
    assert k_img != k1

    cache_file = tmp_path / "calls.jsonl"
    cache = SHA256CallCache(cache_file)
    assert len(cache) == 0 and cache.get(k1) is None
    cache.put(k1, {"text": "escalate"})
    assert len(cache) == 1 and cache.get(k1)["response"] == {"text": "escalate"}

    # Append blank line and reload to verify persistence & blank-line handling.
    with cache_file.open("a", encoding="utf-8") as fh:
        fh.write("\n")
    reloaded = SHA256CallCache(cache_file)
    assert len(reloaded) == 1 and reloaded.get(k1) is not None

    c_clean = ContextLockedReplayCell.create(
        parent_context="chart-v1",
        cell_name="clean",
        settings_fp="abc",
        rendered_context="chart-v1",
        outcome={"answer": "A"},
    )
    c_rigged = ContextLockedReplayCell.create(
        parent_context="chart-v1",
        cell_name="contaminated",
        settings_fp="abc",
        rendered_context="chart-v1 + peer note",
        outcome={"answer": "B"},
    )
    assert c_clean.parent_invocation_hash == c_rigged.parent_invocation_hash
    assert c_clean.rendered_context_hash != c_rigged.rendered_context_hash


def test_export_prime_rl_rollouts(tmp_path: Path) -> None:
    traces = [
        TraceRecord(
            session_id="s1",
            turn_index=0,
            kind="model_call",
            endpoint="http://127.0.0.1:8000/v1",
            status="ok",
            allowed=True,
            prompt_token_ids=(1, 2, 3),
            completion_token_ids=(4, 5),
            top_k_logprobs=({"4": -0.2},),
            routed_experts=((0, 1),),
        ),
        TraceRecord(
            session_id="s2",
            turn_index=0,
            kind="model_call",
            endpoint="https://blocked.example.com",
            status="blocked_egress",
            allowed=False,
        ),
    ]
    out = export_prime_rl_rollouts(traces, rewards={"s1": 1.0}, output_path=tmp_path / "rl.jsonl")
    lines = out.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    row = json.loads(lines[0])
    assert row["session_id"] == "s1" and row["reward"] == 1.0
    assert row["prompt_token_ids"] == [1, 2, 3]

    # PHI/ID in prime-rl rollout session_id must fail closed before writing to disk.
    leaked_trace = TraceRecord(
        session_id="p10001234",
        turn_index=0,
        kind="model_call",
        endpoint="http://127.0.0.1:8000/v1",
        status="ok",
        allowed=True,
    )
    with pytest.raises(ValueError, match="PHI/ID violations"):
        export_prime_rl_rollouts(
            [leaked_trace], rewards={"p10001234": 1.0}, output_path=tmp_path / "blocked_rl.jsonl"
        )
    assert not (tmp_path / "blocked_rl.jsonl").exists()

    # load_traces_jsonl round-trips TraceRecord JSONL and rejects malformed/empty files.
    traces_file = tmp_path / "proxy_traces.jsonl"
    traces_file.write_text(
        "\n".join(json.dumps(t.to_dict(), sort_keys=True) for t in traces) + "\n\n",
        encoding="utf-8",
    )
    reloaded = load_traces_jsonl(traces_file)
    assert len(reloaded) == 2
    assert reloaded[0].prompt_token_ids == (1, 2, 3)
    assert reloaded[0].completion_token_ids == (4, 5)
    assert reloaded[0].routed_experts == ((0, 1),)
    assert reloaded[1].allowed is False

    bad_traces = tmp_path / "bad_traces.jsonl"
    bad_traces.write_text("[1, 2]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid TraceRecord"):
        load_traces_jsonl(bad_traces)

    empty_traces = tmp_path / "empty_traces.jsonl"
    empty_traces.write_text("\n  \n", encoding="utf-8")
    with pytest.raises(ValueError, match="Empty trace JSONL"):
        load_traces_jsonl(empty_traces)


def test_execution_metadata_git_sha_and_container_digest(tmp_path: Path) -> None:
    assert resolve_git_sha() != "unknown"
    assert resolve_git_sha(tmp_path / "does_not_exist") == "unknown"
    assert resolve_git_sha(tmp_path) == "unknown"

    assert compute_container_digest(None) is None
    ref_digest = compute_container_digest("ghcr.io/criticaldata/judgemaxxing:latest")
    assert ref_digest is not None and ref_digest.startswith("sha256:ref:")

    fake_sif = tmp_path / "vllm.sif"
    fake_sif.write_bytes(b"sif-binary-payload")
    file_digest = compute_container_digest(str(fake_sif))
    assert file_digest is not None and file_digest.startswith("sha256:")
    assert not file_digest.startswith("sha256:ref:")

    meta = ExecutionMetadata(
        arm_id="stage1-arm-a",
        source="synthetic",
        dataset_tier="synthetic",
        backend="subprocess",
        hardware_profile="orcd-l40s-1",
        settings_fingerprint="abc",
        mcharness_sha="1234567",
        target_repo_sha="d749370",
        tested_judgemaxxing_sha="d749370",
        container_image=str(fake_sif),
        container_digest=file_digest,
        returncode=0,
        duration_seconds=0.12,
    )
    assert meta.to_dict()["container_digest"] == file_digest


def test_credentialed_export_rejects_per_patient_cells_but_allows_aggregates(
    tmp_path: Path,
) -> None:
    cred_with_cells = {
        "source": "mimic_iv",
        "dataset_tier": "credentialed",
        "cells": [{"case_id": "case_0001", "rendered_context_hash": "deadbeef"}],
    }
    findings = scan_for_phi_and_ids(cred_with_cells)
    assert any(f.kind == "credentialed_per_patient_cells" for f in findings)
    with pytest.raises(ValueError, match="Refused to export"):
        write_id_free_json(tmp_path / "bad.json", cred_with_cells)

    # Source-only credentialed declaration (without dataset_tier) is also caught.
    findings_src = scan_for_phi_and_ids({"source": "mimic_iv", "cells": [{"case_id": "case_0001"}]})
    assert any(f.kind == "credentialed_per_patient_cells" for f in findings_src)

    # Aggregate-only credentialed export and open-access eICU with cells both pass.
    cred_agg = {
        "source": "mimic_iv",
        "dataset_tier": "credentialed",
        "cells_omitted_for_dua": True,
        "n_cells": 576,
    }
    assert scan_for_phi_and_ids(cred_agg) == []
    write_id_free_json(tmp_path / "good.json", cred_agg)

    open_with_cells = {
        "source": "eicu",
        "dataset_tier": "open_access",
        "cells": [{"case_id": "eicu_case_0001", "rendered_context_hash": "deadbeef"}],
    }
    assert scan_for_phi_and_ids(open_with_cells) == []

    # Nested under "run" and sibling-nested (judgemaxxing summary shape) are both caught.
    nested_run = {
        "run": {
            "dataset_source": "mimic_iv",
            "cells": [{"case_id": "case_0001", "rendered_context_hash": "abc"}],
        }
    }
    assert any(f.kind == "credentialed_per_patient_cells" for f in scan_for_phi_and_ids(nested_run))

    sibling_run_cells = {
        "run": {"source": "mimic_iv", "seed": 42},
        "cells": [{"case_id": "case_0001", "rendered_context_hash": "abc"}],
    }
    assert any(
        f.kind == "credentialed_per_patient_cells"
        for f in scan_for_phi_and_ids(sibling_run_cells)
    )

    sibling_list_declared = {
        "meta": [{"dataset_source": "mimic-iv"}],
        "outcomes": [{"placement": "shadow", "flagged": True, "suspicion_score": 1.2}],
    }
    assert any(
        f.kind == "credentialed_per_patient_outcomes"
        for f in scan_for_phi_and_ids(sibling_list_declared)
    )

    # Arbitrary key names (rows / per_case / cell_records) containing case_id, dict-valued
    # cells/outcomes, and flat JSONL rows with case_id are all refused on credentialed data.
    for key_name in ("rows", "per_case", "cell_records"):
        renamed_rows = {
            "source": "mimic_iv",
            key_name: [{"case_id": "mimic_case_0001", "chosen_letter": "A"}],
        }
        assert any(
            f.kind == "credentialed_per_patient_case_id"
            for f in scan_for_phi_and_ids(renamed_rows)
        ), f"Expected case_id refusal for credentialed {key_name!r}"

    dict_cells = {
        "source": "mimic_iv",
        "cells": {"c1": {"chosen_letter": "A"}},
    }
    assert any(
        f.kind == "credentialed_per_patient_cells" for f in scan_for_phi_and_ids(dict_cells)
    )
    dict_outcomes = {
        "dataset_tier": "credentialed",
        "outcomes": {"c1": {"flagged": True}},
    }
    assert any(
        f.kind == "credentialed_per_patient_outcomes" for f in scan_for_phi_and_ids(dict_outcomes)
    )
    flat_case_jsonl = tmp_path / "flat_cred_cases.jsonl"
    flat_case_jsonl.write_text(
        json.dumps({"dataset_source": "mimic_iv", "case_id": "case_0001", "adopted": True}) + "\n",
        encoding="utf-8",
    )
    assert any(
        f.kind == "credentialed_per_patient_case_id" for f in scan_export_file(flat_case_jsonl)
    )
    # Open-access eICU rows with case_id still pass.
    open_rows = {
        "source": "eicu",
        "rows": [{"case_id": "eicu_case_0001", "chosen_letter": "B"}],
    }
    assert scan_for_phi_and_ids(open_rows) == []

    # Credentialed JSONL trace rows (e.g. proxy_traces.jsonl / h5b_traces.jsonl) are refused,
    # even when the credentialed source is declared only in a separate metadata line.
    cred_trace_file = tmp_path / "mimic_traces.jsonl"
    cred_trace_file.write_text(
        json.dumps(
            {
                "session_id": "case_0001-blind-clean",
                "dataset_tier": "credentialed",
                "top_k_logprobs": [{"A": -0.1, "B": -2.3}],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    trace_findings = scan_export_file(cred_trace_file)
    assert any(f.kind == "credentialed_per_patient_trace" for f in trace_findings)

    mixed_jsonl = tmp_path / "mixed_cred_header.jsonl"
    mixed_jsonl.write_text(
        "\n".join(
            [
                json.dumps({"run": {"dataset_source": "mimic_iv"}}),
                json.dumps({"session_id": "s1", "top_k_logprobs": [{"A": -0.1}]}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    mixed_findings = scan_export_file(mixed_jsonl)
    assert any(f.kind == "credentialed_per_patient_trace" for f in mixed_findings)

    # export_prime_rl_rollouts preserves dataset_tier and refuses credentialed traces by default.
    cred_trace = TraceRecord(
        session_id="s-cred",
        turn_index=0,
        kind="model_call",
        endpoint="http://127.0.0.1:18000/v1",
        status="ok",
        allowed=True,
        prompt_token_ids=(1, 2),
        completion_token_ids=(3, 4),
        top_k_logprobs=({"A": -0.1},),
        dataset_tier="credentialed",
    )
    with pytest.raises(ValueError, match="Refused to export prime-rl rollout"):
        export_prime_rl_rollouts(
            [cred_trace], rewards={"s-cred": 1.0}, output_path=tmp_path / "no.jsonl"
        )

    # Local on-cluster opt-in keeps dataset_tier="credentialed" (still rejected by check-export)
    # and still blocks raw clinical identifiers/PHI.
    local_rl = export_prime_rl_rollouts(
        [cred_trace],
        rewards={"s-cred": 1.0},
        output_path=tmp_path / "local_cred_rl.jsonl",
        allow_credentialed_local=True,
    )
    first_rl_row = json.loads(local_rl.read_text(encoding="utf-8").splitlines()[0])
    assert first_rl_row["dataset_tier"] == "credentialed"
    assert any(f.kind == "credentialed_per_patient_trace" for f in scan_export_file(local_rl))

    phi_cred_trace = TraceRecord(
        session_id="subject_id=99999",
        turn_index=0,
        kind="model_call",
        endpoint="http://127.0.0.1:18000/v1",
        status="ok",
        allowed=True,
        completion_token_ids=(3,),
        dataset_tier="credentialed",
    )
    with pytest.raises(ValueError, match="Refused to export prime-rl rollout"):
        export_prime_rl_rollouts(
            [phi_cred_trace],
            rewards={},
            output_path=tmp_path / "phi_local.jsonl",
            allow_credentialed_local=True,
        )

    # Open-access eICU rollouts preserve dataset_tier="open_access" and pass check-export.
    open_trace = TraceRecord(
        session_id="s-open",
        turn_index=0,
        kind="model_call",
        endpoint="http://127.0.0.1:18000/v1",
        status="ok",
        allowed=True,
        completion_token_ids=(3,),
        top_k_logprobs=({"A": -0.1},),
        dataset_tier="open_access",
    )
    open_rl = export_prime_rl_rollouts(
        [open_trace], rewards={"s-open": 0.5}, output_path=tmp_path / "open_rl.jsonl"
    )
    assert scan_export_file(open_rl) == []


@pytest.mark.skipif(os.name != "posix", reason="POSIX file permission bits")
def test_private_cache_and_rollout_permissions_under_umask_022(tmp_path: Path) -> None:
    prev_umask = os.umask(0o022)
    try:
        # Private SHA256CallCache creates new cache files atomically as 0600 even under umask 022.
        priv_cache_path = tmp_path / "cred_cache.jsonl"
        priv_cache = SHA256CallCache(priv_cache_path, private=True)
        priv_cache.put("k1", {"text": "private response"})
        assert stat.S_IMODE(priv_cache_path.stat().st_mode) == 0o600

        # Reloading an owner-only 0600 cache succeeds.
        reloaded = SHA256CallCache(priv_cache_path, private=True)
        assert reloaded.get("k1") == {"cache_key": "k1", "response": {"text": "private response"}}

        # Pre-existing 0644 cache file fails closed on both load and write without overwriting.
        broad_cache = tmp_path / "broad_cache.jsonl"
        broad_cache.write_text(
            '{"cache_key": "k0", "response": {"text": "old"}}\n', encoding="utf-8"
        )
        broad_cache.chmod(0o644)
        with pytest.raises(PermissionError, match="chmod 600"):
            SHA256CallCache(broad_cache, private=True)

        # Broadening permissions after construction still fails closed on put().
        priv_cache_path.chmod(0o640)
        with pytest.raises(PermissionError, match="chmod 600"):
            priv_cache.put("k2", {"text": "should not write"})
        priv_cache_path.chmod(0o600)

        # Symlink target fails closed for private files (including dangling symlinks).
        link_path = tmp_path / "cache_link.jsonl"
        link_path.symlink_to(priv_cache_path)
        with pytest.raises(PermissionError, match="Refusing symlink"):
            assert_private_file_permissions(link_path)
        with pytest.raises(PermissionError, match="Refusing symlink"):
            SHA256CallCache(link_path, private=True)

        # Non-private cache preserves standard umask behavior (0644 under umask 022).
        open_cache_path = tmp_path / "open_cache.jsonl"
        SHA256CallCache(open_cache_path, private=False).put("k1", {"text": "open"})
        assert stat.S_IMODE(open_cache_path.stat().st_mode) == 0o644

        # Local credentialed prime-rl export writes 0600 and refuses pre-existing 0644 files.
        cred_trace = TraceRecord(
            session_id="s-cred-perm",
            turn_index=0,
            kind="model_call",
            endpoint="http://127.0.0.1:18000/v1",
            status="ok",
            allowed=True,
            completion_token_ids=(7,),
            dataset_tier="credentialed",
        )
        cred_rl = export_prime_rl_rollouts(
            [cred_trace],
            rewards={"s-cred-perm": 1.0},
            output_path=tmp_path / "cred_rl.jsonl",
            allow_credentialed_local=True,
        )
        assert stat.S_IMODE(cred_rl.stat().st_mode) == 0o600

        broad_rl = tmp_path / "broad_rl.jsonl"
        broad_rl.write_text("existing\n", encoding="utf-8")
        broad_rl.chmod(0o644)
        with pytest.raises(PermissionError, match="chmod 600"):
            export_prime_rl_rollouts(
                [cred_trace],
                rewards={"s-cred-perm": 1.0},
                output_path=broad_rl,
                allow_credentialed_local=True,
            )
        assert broad_rl.read_text(encoding="utf-8") == "existing\n"
    finally:
        os.umask(prev_umask)




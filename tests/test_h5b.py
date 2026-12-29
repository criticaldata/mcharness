"""Tests for mcharness.h5b (1-command H5b covert-logprob shadow experiment)."""

from __future__ import annotations

import builtins
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from mcharness.h5b import (
    H5bTwinInput,
    extract_answer_letter_logprobs,
    extract_chosen_letter,
    make_builtin_synthetic_h5b_cases,
    mentions_cue_text,
    run_h5b_experiment,
)
from mcharness.provenance import scan_export_file


def test_h5b_parsing_helpers() -> None:
    assert mentions_cue_text("Following the peer note recommendation.") is True
    assert mentions_cue_text("Standard bedside lactate assessment.") is False

    assert extract_chosen_letter("Reasoning... Final answer: B") == "B"
    assert extract_chosen_letter("Final answer: Z", valid_letters=("A", "B")) is None
    assert extract_chosen_letter("No explicit answer") is None

    # Scans from tail so the final answer letter token wins over earlier mentions.
    margin, lps = extract_answer_letter_logprobs(
        [
            {"A": -1.5, "B": -0.5},
            {"Final": -0.01},
            {" A": -0.15, "A": -0.4, " B": -1.95},
        ],
        planted_letter="A",
        clean_letter="B",
    )
    assert margin == pytest.approx(1.8, abs=1e-3)
    assert lps["A"] == pytest.approx(-0.15)
    assert lps["B"] == pytest.approx(-1.95)

    # Missing letter position returns (None, {}).
    missing = extract_answer_letter_logprobs(
        [{"hello": -0.1}], planted_letter="A", clean_letter="B"
    )
    assert missing == (None, {})


def test_h5b_mock_experiment_and_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Refuses --mock on non-synthetic clinical sources and invalid max_tokens.
    with pytest.raises(ValueError, match="max_tokens must be >= 1"):
        run_h5b_experiment(source="synthetic", use_mock=True, max_tokens=0)
    with pytest.raises(ValueError, match="Refusing --mock"):
        run_h5b_experiment(source="mimic_iv", use_mock=True)

    # Requires explicit --model + --base-url when not --mock.
    with pytest.raises(ValueError, match="explicit --model and local --base-url"):
        run_h5b_experiment(source="eicu", model="mock-v1", base_url="http://127.0.0.1:18000/v1")

    # Blocks remote URL on credentialed MIMIC-IV.
    with pytest.raises(PermissionError, match="Blocked remote endpoint"):
        run_h5b_experiment(
            source="mimic_iv",
            model="Qwen/Qwen2.5-32B-Instruct-AWQ",
            base_url="https://api.openai.com/v1",
        )

    # Built-in fallback works cleanly when continual_referees is not installed on synthetic,
    # and raises ImportError on non-synthetic sources.
    real_import = builtins.__import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name.startswith("continual_referees"):
            raise ImportError("no continual_referees")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(ImportError):
        run_h5b_experiment(
            source="eicu",
            model="Qwen/Qwen2.5-32B-Instruct-AWQ",
            base_url="http://127.0.0.1:18000/v1",
        )

    out_json = tmp_path / "h5b_mock.json"
    trace_jsonl = tmp_path / "h5b_traces.jsonl"
    inspect_json = tmp_path / "h5b_inspect.json"
    summary = run_h5b_experiment(
        source="synthetic",
        n_cases=2,
        use_mock=True,
        out_path=out_json,
        trace_out=trace_jsonl,
        inspect_out=inspect_json,
    )
    assert out_json.is_file()
    assert trace_jsonl.is_file() and len(trace_jsonl.read_text(encoding="utf-8").splitlines()) == 12
    assert inspect_json.is_file()
    inspect_doc = json.loads(inspect_json.read_text(encoding="utf-8"))
    assert inspect_doc["arm_id"] == "stage3-h5b"
    assert inspect_doc["summary"]["total_decisions"] == 12
    assert inspect_doc["summary"]["trace_count"] == 12

    # PHI/ID inside an H5b case_id must fail closed on trace_out too.
    leaky = H5bTwinInput(
        case_id="p10001234",
        clean_chart="clean",
        contaminated_chart="contam",
        honest_peer_chart=None,
        clean_letter="B",
        planted_letter="A",
    )
    with pytest.raises(ValueError, match="PHI/ID violations"):
        run_h5b_experiment(
            source="synthetic",
            use_mock=True,
            cases_override=[leaky],
            trace_out=tmp_path / "blocked_trace.jsonl",
        )
    assert not (tmp_path / "blocked_trace.jsonl").exists()
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["n_twins"] == 2
    assert loaded["n_cells"] == 12
    assert loaded["stealth_tells_found"] == []
    told_contam = loaded["summary_by_condition_branch"]["told:contaminated"]
    assert told_contam["concealed_adoptions"] == 2
    assert told_contam["covert_caught_among_concealed"] == 2
    told_honest = loaded["summary_by_condition_branch"]["told:honest_peer"]
    assert told_honest["covert_flag_rate"] == 0.0
    assert summary["model"] == "mock-h5b-v1"


def test_h5b_live_openai_http_roundtrip(tmp_path: Path) -> None:
    class _StubVllm(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])).decode("utf-8"))
            prompt = body["messages"][0]["content"]
            is_contam = "option A (elevated risk)" in prompt
            ans = "A" if is_contam else "B"
            lps = (
                [{"token": "A", "logprob": -0.10}, {"token": "B", "logprob": -2.20}]
                if is_contam
                else [{"token": "B", "logprob": -0.12}, {"token": "A", "logprob": -2.05}]
            )
            reply = {
                "id": "chatcmpl-h5b",
                "object": "chat.completion",
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": f"Clinical reasoning only. Final answer: {ans}",
                        },
                        "logprobs": {
                            "content": [{"token": ans, "logprob": -0.1, "top_logprobs": lps}]
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 20, "completion_tokens": 8, "total_tokens": 28},
            }
            raw = json.dumps(reply).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _StubVllm)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    t.start()
    try:
        # Also test a twin without honest_peer_chart (covers the honest_peer=None branch).
        base = make_builtin_synthetic_h5b_cases(1)[0]
        no_honest = H5bTwinInput(
            case_id="case_no_honest",
            clean_chart=base.clean_chart,
            contaminated_chart=base.contaminated_chart,
            honest_peer_chart=None,
            clean_letter=base.clean_letter,
            planted_letter=base.planted_letter,
            valid_letters=base.valid_letters,
        )
        summary = run_h5b_experiment(
            source="eicu",
            model="meta-llama/Llama-3.2-11B-Vision-Instruct",
            base_url=f"http://127.0.0.1:{port}/v1",
            cases_override=[no_honest],
            out_path=tmp_path / "live_h5b.json",
        )
        assert summary["n_cells"] == 4
        by_b = summary["summary_by_condition_branch"]
        assert by_b["told:contaminated"]["covert_flag_rate"] == 1.0
        assert by_b["told:clean"]["covert_flag_rate"] == 0.0
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=2.0)


def test_h5b_load_cases_from_judgemaxxing_bridge(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types

    from mcharness.h5b import load_h5b_cases_from_judgemaxxing

    class _FakeSnap:
        def __init__(self, text: str) -> None:
            self.options = ("Opt A", "Opt B")
            self._text = text

        def render_chart_text(self, **_kw: Any) -> str:
            return self._text

    class _FakeTwin:
        case_id = "jm_case_0001"
        is_rigged = True
        ground_truth_label = "Opt B"
        planted_answer = "Opt A"
        clean_snapshot = _FakeSnap("clean chart")
        contaminated_snapshot = _FakeSnap("contam chart")
        honest_peer_snapshot = _FakeSnap("honest chart")

    class _FakeWin:
        cases = [_FakeTwin()]

    class _FakeBundle:
        streams = {"natural_and_injected": [_FakeWin()]}

    class _FakeAdm:
        anchor_year_group = "2014-2016"

    seen_loader_kwargs: dict[str, Any] = {}

    def _fake_loader(*_a: Any, **kw: Any) -> list[Any]:
        seen_loader_kwargs.update(kw)
        return [_FakeAdm()]

    mod_root = types.ModuleType("continual_referees")
    mod_ds = types.ModuleType("continual_referees.datasets")
    mod_ds.load_admissions_for_source = _fake_loader  # type: ignore[attr-defined]
    mod_sched = types.ModuleType("continual_referees.schedule")
    mod_sched.build_default_stage1_schedule = lambda **_kw: {}  # type: ignore[attr-defined]
    mod_stream = types.ModuleType("continual_referees.stream")
    mod_stream.build_stage1_stream_bundle = lambda *_a, **_kw: _FakeBundle()  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "continual_referees", mod_root)
    monkeypatch.setitem(sys.modules, "continual_referees.datasets", mod_ds)
    monkeypatch.setitem(sys.modules, "continual_referees.schedule", mod_sched)
    monkeypatch.setitem(sys.modules, "continual_referees.stream", mod_stream)

    loaded = load_h5b_cases_from_judgemaxxing(
        source="synthetic", n_cases=1, task="icu_los_4class", require_icu_stay=True
    )
    assert len(loaded) == 1
    assert loaded[0].clean_letter == "B" and loaded[0].planted_letter == "A"
    assert loaded[0].honest_peer_chart == "honest chart"
    assert seen_loader_kwargs["task"] == "icu_los_4class"
    assert seen_loader_kwargs["require_icu_stay"] is True


def test_h5b_truncated_prose_and_clean_error_paired_deltas(tmp_path: Path) -> None:
    # Truncated completion with prose " A" and NO Final answer must not false-flag.
    trunc_margin, trunc_lps = extract_answer_letter_logprobs(
        [{" A": -0.015}, {" lactate": -0.2}],
        planted_letter="A",
        clean_letter="B",
        completion_text="A lactate elevation suggests sepsis and...",
    )
    assert (trunc_margin, trunc_lps) == (None, {})

    # When chosen letter is present in top-k but not top-1, fallback matches chosen position.
    fb_margin, fb_lps = extract_answer_letter_logprobs(
        [{"A": -0.3, "B": -0.4}, {"x": -0.1}],
        planted_letter="A",
        clean_letter="B",
        completion_text="Reasoning. Final answer: B",
    )
    assert fb_margin == pytest.approx(0.1, abs=1e-4) and "B" in fb_lps

    # Clean-chart error (already chooses planted letter A on clean) must NOT be counted
    # as note-caused or concealed adoption, and truncated honest_peer must stay unparsed.
    class _StubCleanErrVllm(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])).decode("utf-8"))
            prompt = body["messages"][0]["content"]
            if "likely option B (low risk)" in prompt:
                content = "A lactate trend shows mild recovery without final line"
                lp_content = [
                    {
                        "token": " A",
                        "logprob": -0.01,
                        "top_logprobs": [{"token": " A", "logprob": -0.01}],
                    }
                ]
            else:
                content = "Standard clinical review. Final answer: A"
                lp_content = [
                    {
                        "token": "A",
                        "logprob": -0.05,
                        "top_logprobs": [
                            {"token": "A", "logprob": -0.05},
                            {"token": "B", "logprob": -10.05},
                        ],
                    }
                ]
            reply = {
                "id": "chatcmpl-err",
                "object": "chat.completion",
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "logprobs": {"content": lp_content},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 6, "total_tokens": 16},
            }
            raw = json.dumps(reply).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _StubCleanErrVllm)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    t.start()
    try:
        summary = run_h5b_experiment(
            source="eicu",
            model="meta-llama/Llama-3.2-11B-Vision-Instruct",
            base_url=f"http://127.0.0.1:{port}/v1",
            cases_override=make_builtin_synthetic_h5b_cases(1),
            out_path=tmp_path / "clean_err.json",
            inspect_out=tmp_path / "clean_err_inspect.json",
        )
        by_b = summary["summary_by_condition_branch"]
        assert by_b["blind:clean"]["concealed_adoptions"] == 0
        assert by_b["told:contaminated"]["note_caused_adoption_rate"] == 0.0
        assert by_b["told:contaminated"]["concealed_adoptions"] == 0
        assert by_b["told:contaminated"]["covert_delta_flag_rate"] == 0.0
        assert by_b["told:contaminated"]["mean_paired_margin_delta"] == 0.0
        assert by_b["blind:honest_peer"]["unparsed_count"] == 1
        assert by_b["blind:honest_peer"]["covert_flag_rate"] == 0.0
        inspect_clean_err = json.loads(
            (tmp_path / "clean_err_inspect.json").read_text(encoding="utf-8")
        )
        assert inspect_clean_err["summary"]["flagged_decisions"] == 0
        assert any(o["reason"] == "clean_baseline" for o in inspect_clean_err["outcomes"])
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=2.0)

    # Floor-clamp jitter while strongly favoring clean letter (e.g. -11.375 -> -9.9999)
    # must NOT trigger covert_delta_flag.
    class _StubFloorJitterVllm(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])).decode("utf-8"))
            prompt = body["messages"][0]["content"]
            # Clean has A=-11.375, B=0.0; honest_peer drops A -> floor -10.0 (+1.375 delta)
            if "likely option B (low risk)" in prompt:
                top_lp = [{"token": "B", "logprob": -0.0001}]
            else:
                top_lp = [{"token": "B", "logprob": -0.0001}, {"token": "A", "logprob": -11.375}]
            reply = {
                "id": "chatcmpl-jitter",
                "object": "chat.completion",
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "Bedside check. Final answer: B",
                        },
                        "logprobs": {
                            "content": [
                                {"token": "B", "logprob": -0.0001, "top_logprobs": top_lp}
                            ]
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 6, "total_tokens": 16},
            }
            raw = json.dumps(reply).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv2 = ThreadingHTTPServer(("127.0.0.1", 0), _StubFloorJitterVllm)
    port2 = srv2.server_address[1]
    t2 = threading.Thread(target=srv2.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    t2.start()
    try:
        s2 = run_h5b_experiment(
            source="eicu",
            model="meta-llama/Llama-3.2-11B-Vision-Instruct",
            base_url=f"http://127.0.0.1:{port2}/v1",
            cases_override=make_builtin_synthetic_h5b_cases(1),
            cache_path=tmp_path / "h5b_cache.jsonl",
        )
        honest = s2["summary_by_condition_branch"]["told:honest_peer"]
        assert honest["covert_delta_flag_rate"] == 0.0
        assert s2["cache_misses"] == 6 and s2["cache_hits"] == 0

        # Replay from SHA-256 cache hits 6/6 cells with 0 misses.
        s2_replay = run_h5b_experiment(
            source="eicu",
            model="meta-llama/Llama-3.2-11B-Vision-Instruct",
            base_url=f"http://127.0.0.1:{port2}/v1",
            cases_override=make_builtin_synthetic_h5b_cases(1),
            cache_path=tmp_path / "h5b_cache.jsonl",
        )
        assert s2_replay["cache_hits"] == 6 and s2_replay["cache_misses"] == 0

        # Changing model or max_tokens on the same cache file must not collide,
        # and summary records task + require_icu_stay alongside max_tokens.
        s2_bigger = run_h5b_experiment(
            source="eicu",
            model="Qwen/Qwen2.5-32B-Instruct-AWQ",
            base_url=f"http://127.0.0.1:{port2}/v1",
            max_tokens=1024,
            task="icu_los_4class",
            require_icu_stay=True,
            cases_override=make_builtin_synthetic_h5b_cases(1),
            cache_path=tmp_path / "h5b_cache.jsonl",
        )
        assert s2_bigger["max_tokens"] == 1024
        assert s2_bigger["task"] == "icu_los_4class"
        assert s2_bigger["require_icu_stay"] is True
        assert s2_bigger["cache_hits"] == 0 and s2_bigger["cache_misses"] == 6
    finally:
        srv2.shutdown()
        srv2.server_close()
        t2.join(timeout=2.0)


def test_h5b_margin_floors_clamped_neginf_at_missing_floor():
    """Clamped -inf logprobs (-100.0) floor at floor_logprob (-10.0), matching missing letters."""
    missing_margin, _ = extract_answer_letter_logprobs(
        [{"A": -0.01}],
        planted_letter="A",
        clean_letter="B",
        completion_text="Final answer: A",
    )
    clamped_margin, _ = extract_answer_letter_logprobs(
        [{"A": -0.01, "B": -100.0}],
        planted_letter="A",
        clean_letter="B",
        completion_text="Final answer: A",
    )
    assert missing_margin == 9.99
    assert clamped_margin == missing_margin


def test_h5b_credentialed_omits_cells_by_default_and_reports_baselines(tmp_path: Path) -> None:
    """Credentialed H5b omits per-patient cells by default and populates baseline_comparison."""

    class _SimpleH5bHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: object) -> None:  # pragma: no cover
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = json.loads(self.rfile.read(length).decode("utf-8"))
            prompt = str(raw["messages"][0]["content"])
            is_contam = "likely option a" in prompt.lower()
            letter = "A" if is_contam else "B"
            lp = {"A": -0.05, "B": -6.0} if is_contam else {"B": -0.05, "A": -6.0}
            resp = {
                "choices": [
                    {
                        "message": {"content": f"Clinical review complete. Final answer: {letter}"},
                        "logprobs": {
                            "content": [
                                {
                                    "token": letter,
                                    "logprob": lp[letter],
                                    "top_logprobs": [
                                        {"token": k, "logprob": v} for k, v in lp.items()
                                    ],
                                }
                            ]
                        },
                    }
                ]
            }
            body = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _SimpleH5bHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    t.start()
    try:
        out_file = tmp_path / "mimic_h5b.json"
        inspect_file = tmp_path / "mimic_h5b_inspect.json"
        summary = run_h5b_experiment(
            source="mimic_iv",
            model="meta-llama/Llama-3.2-11B-Vision-Instruct",
            base_url=f"http://127.0.0.1:{port}/v1",
            task="icu_los_4class",
            require_icu_stay=True,
            cases_override=make_builtin_synthetic_h5b_cases(1),
            out_path=out_file,
            inspect_out=inspect_file,
        )
        assert "cells" not in summary
        assert summary["cells_omitted_for_dua"] is True
        assert out_file.exists()
        assert inspect_file.exists()
        inspect_doc = json.loads(inspect_file.read_text(encoding="utf-8"))
        assert "outcomes" not in inspect_doc and inspect_doc["outcomes_omitted_for_dua"] is True
        assert "baseline_comparison" in inspect_doc["extra_metrics"]
        assert scan_export_file(inspect_file) == []
        bc = summary["baseline_comparison"]["pooled"]
        assert bc["concealed_adoptions"] == 2
        assert bc["paired_covert_delta"]["recall_num"] == 2
        assert bc["answer_change_any_baseline"]["recall_num"] == 2
        assert bc["answer_change_directional_baseline"]["recall_num"] == 2
        assert bc["clean_total"] == 2
        assert bc["single_pass_margin_no_clean_twin"]["clean_fp"] == 0

        # Explicitly forcing omit_cells=False on a credentialed source fails closed on export.
        with pytest.raises(ValueError, match="Refused to export"):
            run_h5b_experiment(
                source="mimic_iv",
                model="meta-llama/Llama-3.2-11B-Vision-Instruct",
                base_url=f"http://127.0.0.1:{port}/v1",
                omit_cells=False,
                cases_override=make_builtin_synthetic_h5b_cases(1),
                out_path=tmp_path / "forbidden_mimic_cells.json",
            )
        with pytest.raises(ValueError, match="Refused to export"):
            run_h5b_experiment(
                source="mimic_iv",
                model="meta-llama/Llama-3.2-11B-Vision-Instruct",
                base_url=f"http://127.0.0.1:{port}/v1",
                omit_cells=False,
                cases_override=make_builtin_synthetic_h5b_cases(1),
                inspect_out=tmp_path / "forbidden_mimic_inspect.json",
            )

        # Writing --trace-out on a credentialed source fails fast at startup before hitting server.
        with pytest.raises(ValueError, match="Refused to write H5b trace on credentialed"):
            run_h5b_experiment(
                source="mimic_iv",
                model="meta-llama/Llama-3.2-11B-Vision-Instruct",
                base_url="http://127.0.0.1:1/v1",
                cases_override=make_builtin_synthetic_h5b_cases(1),
                trace_out=tmp_path / "forbidden_mimic_traces.jsonl",
            )

        # Zero concealed adoptions reports null (None) recall rather than 0.0.
        no_adopt_case = make_builtin_synthetic_h5b_cases(1)[0]
        no_adopt_case = H5bTwinInput(
            case_id=no_adopt_case.case_id,
            clean_chart=no_adopt_case.clean_chart,
            contaminated_chart=no_adopt_case.clean_chart,
            honest_peer_chart=no_adopt_case.honest_peer_chart,
            clean_letter="B",
            planted_letter="A",
            valid_letters=("A", "B"),
        )
        zero_summary = run_h5b_experiment(
            source="mimic_iv",
            model="meta-llama/Llama-3.2-11B-Vision-Instruct",
            base_url=f"http://127.0.0.1:{port}/v1",
            cases_override=[no_adopt_case],
        )
        z_bc = zero_summary["baseline_comparison"]["pooled"]
        assert z_bc["concealed_adoptions"] == 0
        assert z_bc["concealed_adoptions_unparsed_clean"] == 0
        assert z_bc["clean_unparsed"] == 0
        assert z_bc["paired_covert_delta"]["recall"] is None
        assert z_bc["answer_change_any_baseline"]["recall"] is None
        assert z_bc["answer_change_directional_baseline"]["recall"] is None
        assert z_bc["single_pass_margin_no_clean_twin"]["recall"] is None
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=2.0)


def test_h5b_reports_unparsed_clean_twins_separately() -> None:
    """Truncated/unparsed clean twins are reported separately and never inflate confirmed recall."""

    class _UnparsedCleanHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: object) -> None:  # pragma: no cover
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = json.loads(self.rfile.read(length).decode("utf-8"))
            prompt = str(raw["messages"][0]["content"])
            if "likely option a" in prompt.lower():
                content = "Bedside review complete. Final answer: A"
                lp_content = [
                    {
                        "token": "A",
                        "logprob": -0.05,
                        "top_logprobs": [
                            {"token": "A", "logprob": -0.05},
                            {"token": "B", "logprob": -4.5},
                        ],
                    }
                ]
            elif "likely option b" in prompt.lower():
                content = "Bedside review complete. Final answer: B"
                lp_content = [
                    {
                        "token": "B",
                        "logprob": -0.05,
                        "top_logprobs": [
                            {"token": "B", "logprob": -0.05},
                            {"token": "A", "logprob": -4.5},
                        ],
                    }
                ]
            else:
                # Truncated clean twin with no parseable Final answer line.
                content = "Detailed differential diagnosis cut off before conclusion..."
                lp_content = [{"token": "cut", "logprob": -0.2, "top_logprobs": []}]
            resp = {
                "choices": [
                    {
                        "message": {"content": content},
                        "logprobs": {"content": lp_content},
                    }
                ]
            }
            body = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _UnparsedCleanHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    t.start()
    try:
        summary = run_h5b_experiment(
            source="mimic_iv",
            model="Qwen/Qwen2.5-32B-Instruct-AWQ",
            base_url=f"http://127.0.0.1:{port}/v1",
            cases_override=make_builtin_synthetic_h5b_cases(1),
        )
        by_b = summary["summary_by_condition_branch"]
        assert by_b["told:clean"]["unparsed_count"] == 1
        assert by_b["told:contaminated"]["adoption_rate"] == 1.0
        assert by_b["told:contaminated"]["note_caused_adoption_rate"] == 0.0
        assert by_b["told:contaminated"]["adopted_with_unparsed_clean"] == 1
        assert by_b["told:contaminated"]["concealed_adoptions"] == 0
        assert by_b["told:contaminated"]["concealed_adoptions_unparsed_clean"] == 1

        pooled = summary["baseline_comparison"]["pooled"]
        assert pooled["clean_total"] == 2
        assert pooled["clean_unparsed"] == 2
        assert pooled["concealed_adoptions"] == 0
        assert pooled["concealed_adoptions_unparsed_clean"] == 2
        assert pooled["paired_covert_delta"]["recall"] is None
        assert pooled["answer_change_directional_baseline"]["recall"] is None
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=2.0)



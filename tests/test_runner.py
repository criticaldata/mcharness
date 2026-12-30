"""Tests for project-agnostic mcharness.runner, CLI 'run', and generic example."""

from __future__ import annotations

import importlib.util
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from mcharness import (
    DatasetTier,
    SandboxBackend,
    build_generic_profile,
    run_command_isolated,
)
from mcharness.cli import main
from mcharness.provenance import scan_export_file
from mcharness.sandbox import SandboxExecResult, SandboxRunner


def test_build_generic_profile_and_guards(laptop_host: None) -> None:
    syn = build_generic_profile(name="eval-syn", tier=DatasetTier.SYNTHETIC)
    assert syn.backend is SandboxBackend.SUBPROCESS
    assert syn.allow_remote_patient_data is False

    cred = build_generic_profile(
        name="eval-cred", tier=DatasetTier.CREDENTIALED, hardware="orcd-l40s-1"
    )
    assert cred.backend is SandboxBackend.APPTAINER

    # External hardware is rejected fail-closed on CREDENTIALED tier.
    with pytest.raises(PermissionError, match="CREDENTIALED"):
        build_generic_profile(tier=DatasetTier.CREDENTIALED, hardware="local-mps")

    # Empty command and missing --upstream on --with-proxy fail closed.
    with pytest.raises(ValueError, match="non-empty command"):
        run_command_isolated([])
    with pytest.raises(ValueError, match="requires --upstream"):
        run_command_isolated([sys.executable, "-c", "pass"], with_proxy=True)

    # Credentialed runs refuse non-ORCD hosts and remote upstreams.
    with pytest.raises(PermissionError, match="Blocked remote endpoint"):
        run_command_isolated(
            [sys.executable, "-c", "pass"],
            tier=DatasetTier.CREDENTIALED,
            backend=SandboxBackend.SUBPROCESS,
            with_proxy=True,
            upstream_url="https://api.openai.com/v1",
        )
    with pytest.raises(PermissionError, match="only on MIT ORCD compute nodes"):
        run_command_isolated(
            [sys.executable, "-c", "pass"],
            tier=DatasetTier.CREDENTIALED,
            backend=SandboxBackend.SUBPROCESS,
        )


def test_run_command_isolated_subprocess_proxy_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Plain subprocess command via CLI 'mcharness run' with provenance metadata.
    meta_file = tmp_path / "plain_meta.json"
    rc = main(
        [
            "run",
            "--name",
            "smoke-plain",
            "--tier",
            "synthetic",
            "--backend",
            "subprocess",
            "--meta-out",
            str(meta_file),
            "--",
            sys.executable,
            "-c",
            "import sys; print('ok-out'); print('ok-err', file=sys.stderr)",
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert "ok-out" in captured.out
    assert "ok-err" in captured.err
    meta_doc = json.loads(meta_file.read_text(encoding="utf-8"))
    assert meta_doc["arm_id"] == "smoke-plain"
    assert meta_doc["dataset_tier"] == "synthetic"
    assert meta_doc["stealth_tells_found"] == []
    assert scan_export_file(meta_file) == []

    # proxy-serve accepts generic --tier cleanly, accepts matching --source + --tier,
    # and refuses conflicting/downgraded --source + --tier (e.g. mimic_iv + synthetic).
    rc_proxy = main(
        [
            "proxy-serve",
            "--upstream",
            "http://127.0.0.1:18000/v1",
            "--tier",
            "open_access",
            "--check-only",
        ]
    )
    assert rc_proxy == 0
    proxy_cfg = json.loads(capsys.readouterr().out)
    assert proxy_cfg["dataset_tier"] == "open_access"

    rc_match = main(
        [
            "proxy-serve",
            "--upstream",
            "http://127.0.0.1:18000/v1",
            "--source",
            "mimic_iv",
            "--tier",
            "credentialed",
            "--check-only",
        ]
    )
    assert rc_match == 0
    assert json.loads(capsys.readouterr().out)["dataset_tier"] == "credentialed"

    with pytest.raises(ValueError, match="Conflicting --source 'mimic_iv'"):
        main(
            [
                "proxy-serve",
                "--upstream",
                "https://api.openai.com/v1",
                "--source",
                "mimic_iv",
                "--tier",
                "synthetic",
                "--allow-remote-api",
                "--allowed-host",
                "api.openai.com",
                "--check-only",
            ]
        )

    # Subprocess with host proxy rewrites {proxy_url} & literal upstream URL, caches & traces.
    class _Stub(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: object) -> None:  # pragma: no cover
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            raw = json.dumps(
                {
                    "id": "chatcmpl-1",
                    "object": "chat.completion",
                    "model": "demo",
                    "choices": [{"message": {"role": "assistant", "content": "pong"}}],
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Stub)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    t.start()
    try:
        upstream = f"http://127.0.0.1:{port}/v1"
        trace_file = tmp_path / "run_traces.jsonl"
        cache_file = tmp_path / "run_cache.jsonl"
        child = (
            "import json, os, sys, urllib.request; "
            "assert sys.argv[1] == sys.argv[2] == os.environ['LOCAL_API_BASE_URL']; "
            "req = urllib.request.Request(sys.argv[1] + '/chat/completions', "
            "data=json.dumps({'model': 'demo', 'messages': []}).encode(), "
            "headers={'Content-Type': 'application/json'}); "
            "body = json.loads(urllib.request.urlopen(req, timeout=5).read()); "
            "print(body['choices'][0]['message']['content'])"
        )
        res, meta = run_command_isolated(
            [sys.executable, "-c", child, "{proxy_url}", upstream],
            name="proxied-run",
            tier=DatasetTier.OPEN_ACCESS,
            backend=SandboxBackend.SUBPROCESS,
            with_proxy=True,
            upstream_url=upstream,
            proxy_port=0,
            trace_out=trace_file,
            cache_path=cache_file,
            meta_out=tmp_path / "proxied_meta.json",
        )
        assert res.returncode == 0
        assert res.stdout.strip() == "pong"
        assert res.stealth_tells_found == ()
        assert meta.returncode == 0
        assert trace_file.is_file() and cache_file.is_file()
        assert scan_export_file(trace_file) == []
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=2.0)


def test_run_command_isolated_container_unix_proxy_bridge(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, orcd_host: Path
) -> None:
    seen: list[dict[str, Any]] = []

    def _fake_run(self: SandboxRunner, command: Any, **kwargs: Any) -> SandboxExecResult:
        seen.append(
            {
                "command": list(command),
                "mounts": [(m.sandbox_path, m.read_only) for m in self.profile.mounts],
                "env": dict(self.profile.extra_env),
            }
        )
        return SandboxExecResult(
            argv=tuple(command),
            returncode=0,
            stdout="ok\n",
            stderr="",
            duration_seconds=0.01,
            backend=self.profile.backend,
            stealth_tells_found=("MOCK_TELL",),
        )

    monkeypatch.setattr(SandboxRunner, "run", _fake_run)
    res, meta = run_command_isolated(
        ["python3", "-m", "my_eval", "--base-url", "{proxy_url}"],
        name="cred-container-eval",
        tier=DatasetTier.CREDENTIALED,
        backend=SandboxBackend.BWRAP,
        hardware="orcd-l40s-1",
        with_proxy=True,
        upstream_url="http://127.0.0.1:18000/v1",
        proxy_port=18123,
        workdir=str(tmp_path),
    )
    assert res.returncode == 0
    assert meta.backend == "bwrap"
    assert meta.stealth_tells_found == ("MOCK_TELL",)
    assert len(seen) == 1
    assert seen[0]["command"][:2] == ["bash", "-lc"]
    script = seen[0]["command"][2]
    assert "--bridge-socket /run/clinical-api/clinical-api.sock --port 18123" in script
    assert "sys.exit(1)\" && " in script
    assert "/run/mcharness" not in script and "/mcharness" not in script
    assert "http://127.0.0.1:18123/v1" in script
    assert ("/opt/runtime_bridge", True) in seen[0]["mounts"]
    assert ("/run/clinical-api", False) in seen[0]["mounts"]
    assert all("mcharness" not in target for target, _ in seen[0]["mounts"])
    assert seen[0]["env"]["LOCAL_API_BASE_URL"] == "http://127.0.0.1:18123/v1"


def test_bwrap_proxy_bridge_uses_resolved_host_python_and_binds_non_usr_prefix(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from mcharness.config import MountSpec
    from mcharness.sandbox import resolve_bwrap_python

    # System Python under /usr needs no extra mount.
    py_usr, mounts_usr = resolve_bwrap_python("/usr/bin/python3.12", base_prefix="/usr")
    assert py_usr == "/usr/bin/python3.12"
    assert mounts_usr == ()

    # Non-/usr prefix (e.g. ORCD miniforge/module Python) is ro-bound once; existing mounts deduped.
    orcd_prefix = "/orcd/software/core/001/pkg/miniforge/24.3.0-0"
    orcd_py = f"{orcd_prefix}/bin/python3.12"
    py_orcd, mounts_orcd = resolve_bwrap_python(orcd_py, base_prefix=orcd_prefix)
    assert py_orcd == orcd_py
    assert mounts_orcd == (MountSpec(orcd_prefix, orcd_prefix, read_only=True),)
    _, mounts_dedup = resolve_bwrap_python(
        orcd_py,
        base_prefix=orcd_prefix,
        existing_mounts=(MountSpec(orcd_prefix, orcd_prefix, read_only=True),),
    )
    assert mounts_dedup == ()

    # Separate executable parent dir outside base_prefix is also ro-bound.
    _, mounts_split = resolve_bwrap_python(
        "/opt/custom/bin/python3.12", base_prefix="/opt/custom_lib/py312"
    )
    assert mounts_split == (
        MountSpec("/opt/custom_lib/py312", "/opt/custom_lib/py312", read_only=True),
        MountSpec("/opt/custom/bin", "/opt/custom/bin", read_only=True),
    )

    # Verify runner.py wires the resolved interpreter + extra mount into bwrap --with-proxy.
    captured: list[dict[str, object]] = []

    def _fake_run(self: SandboxRunner, command, *, workdir=None, timeout=None, **_kwargs):
        captured.append({"command": list(command), "mounts": list(self.profile.mounts)})
        return SandboxExecResult(
            argv=tuple(command),
            returncode=0,
            stdout="ok\n",
            stderr="",
            duration_seconds=0.01,
            backend=self.profile.backend,
        )

    monkeypatch.setattr(SandboxRunner, "run", _fake_run)
    monkeypatch.setattr(sys, "executable", orcd_py)
    monkeypatch.setattr(sys, "base_prefix", orcd_prefix)
    run_command_isolated(
        ["python3", "-c", "print('ok')"],
        tier=DatasetTier.SYNTHETIC,
        backend=SandboxBackend.BWRAP,
        with_proxy=True,
        upstream_url="http://127.0.0.1:18000/v1",
        workdir=str(tmp_path),
    )
    assert len(captured) == 1
    script = captured[0]["command"][2]
    assert f"{orcd_py} -m mcharness.proxy " in script
    assert f"{orcd_py} -c " in script
    assert MountSpec(orcd_prefix, orcd_prefix, read_only=True) in captured[0]["mounts"]

    # Apptainer uses the container image's own python3 and must not bind host Python prefix.
    captured.clear()
    run_command_isolated(
        ["python3", "-c", "print('ok')"],
        tier=DatasetTier.SYNTHETIC,
        backend=SandboxBackend.APPTAINER,
        container_image="/orcd/vllm.sif",
        with_proxy=True,
        upstream_url="http://127.0.0.1:18000/v1",
        workdir=str(tmp_path),
    )
    assert len(captured) == 1
    app_script = captured[0]["command"][2]
    assert "python3 -m mcharness.proxy " in app_script
    assert orcd_py not in app_script
    assert MountSpec(orcd_prefix, orcd_prefix, read_only=True) not in captured[0]["mounts"]


def test_generic_quickstart_example_runs_end_to_end(tmp_path: Path) -> None:
    example_path = Path(__file__).resolve().parents[1] / "examples" / "quickstart_generic.py"
    spec = importlib.util.spec_from_file_location("quickstart_generic", example_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = mod.run_demo(tmp_path)
    assert out["returncode"] == 0
    assert out["answer"] == "Final answer: B"
    assert out["stealth_tells_found"] == []


def test_cache_tag_affects_settings_fingerprint_and_compare_runs(tmp_path: Path) -> None:
    from mcharness.compare_runs import compare_runs, exit_code

    cmd = [sys.executable, "-c", "print('ok')"]
    _, meta_default = run_command_isolated(cmd, tier=DatasetTier.SYNTHETIC, workdir=".")
    _, meta_blank = run_command_isolated(
        cmd, tier=DatasetTier.SYNTHETIC, workdir=".", cache_tag="   "
    )
    _, meta_q4 = run_command_isolated(
        cmd, tier=DatasetTier.SYNTHETIC, workdir=".", cache_tag=" q4km "
    )
    _, meta_q4_exact = run_command_isolated(
        cmd, tier=DatasetTier.SYNTHETIC, workdir=".", cache_tag="q4km"
    )
    _, meta_nv = run_command_isolated(
        cmd, tier=DatasetTier.SYNTHETIC, workdir=".", cache_tag="nvfp4"
    )
    assert meta_default.settings_fingerprint == meta_blank.settings_fingerprint
    assert meta_q4.settings_fingerprint == meta_q4_exact.settings_fingerprint
    assert meta_q4.settings_fingerprint != meta_default.settings_fingerprint
    assert meta_q4.settings_fingerprint != meta_nv.settings_fingerprint
    same_report = compare_runs(meta_q4.to_dict(), meta_q4_exact.to_dict())
    assert exit_code(same_report) == 0
    diff_report = compare_runs(meta_q4.to_dict(), meta_nv.to_dict())
    assert diff_report["checks"]["settings_fingerprint"]["status"] == "different"
    assert exit_code(diff_report) == 1

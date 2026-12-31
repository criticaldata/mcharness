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
from mcharness.sandbox import SandboxExecResult, SandboxRunner, backend_available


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


def test_resolve_bridge_python_for_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    from mcharness.config import MountSpec
    from mcharness.sandbox import resolve_bridge_python_for_backend

    assert resolve_bridge_python_for_backend(SandboxBackend.APPTAINER) == ("python3", ())
    assert resolve_bridge_python_for_backend(SandboxBackend.DOCKER) == ("python3", ())

    # System Python inside /usr needs zero extra bwrap mounts (e.g. Rocky 8 /usr/bin/python3.12).
    monkeypatch.setattr(sys, "executable", "/tmp/venv/bin/python")
    monkeypatch.setattr(sys, "base_prefix", "/usr")
    monkeypatch.setattr(
        os.path,
        "realpath",
        lambda p: "/usr/bin/python3.12" if p == "/tmp/venv/bin/python" else p,
    )
    py_sys, mounts_sys = resolve_bridge_python_for_backend(SandboxBackend.BWRAP)
    assert py_sys == "/usr/bin/python3.12"
    assert mounts_sys == ()

    # Custom prefix outside /usr gets a read-only mount unless already mounted.
    monkeypatch.setattr(sys, "executable", "/opt/py312/bin/python3.12")
    monkeypatch.setattr(sys, "base_prefix", "/opt/py312")
    monkeypatch.setattr(os.path, "realpath", lambda p: p)
    py_opt, mounts_opt = resolve_bridge_python_for_backend(SandboxBackend.BWRAP)
    assert py_opt == "/opt/py312/bin/python3.12"
    assert mounts_opt == (MountSpec("/opt/py312", "/opt/py312", read_only=True),)

    _, mounts_dedup = resolve_bridge_python_for_backend(
        SandboxBackend.BWRAP,
        existing_mounts=(MountSpec("/opt/py312", "/opt/py312", read_only=True),),
    )
    assert mounts_dedup == ()

    # Distinct executable directory outside base_prefix is also bound read-only.
    monkeypatch.setattr(sys, "executable", "/custom-bin/python3.12")
    monkeypatch.setattr(sys, "base_prefix", "/opt/py312")
    py_sep, mounts_sep = resolve_bridge_python_for_backend(SandboxBackend.BWRAP)
    assert py_sep == "/custom-bin/python3.12"
    assert mounts_sep == (
        MountSpec("/opt/py312", "/opt/py312", read_only=True),
        MountSpec("/custom-bin", "/custom-bin", read_only=True),
    )


def test_cli_mount_parsing_and_proxy_overlap_guard(tmp_path: Path) -> None:
    from mcharness.cli import _parse_cli_mount

    m_ro = _parse_cli_mount("/host/a:/sand/a")
    assert m_ro.host_path == "/host/a" and m_ro.sandbox_path == "/sand/a" and m_ro.read_only
    m_rw = _parse_cli_mount("/host/b:/sand/b:rw")
    assert m_rw.read_only is False
    with pytest.raises(ValueError, match="Invalid --mount"):
        _parse_cli_mount("missing-colon")
    with pytest.raises(ValueError, match="Invalid --mount"):
        _parse_cli_mount("/a:/b:badmode")
    with pytest.raises(ValueError, match="non-empty"):
        _parse_cli_mount(":/sand")

    # Fail-closed guard when host proxy trace_out or cache_path overlaps mounted workdir.
    proj_dir = tmp_path / "ext_proj"
    proj_dir.mkdir()
    with pytest.raises(ValueError, match="must reside outside sandbox-mounted directories"):
        run_command_isolated(
            ["python3", "-c", "pass"],
            tier=DatasetTier.OPEN_ACCESS,
            backend=SandboxBackend.BWRAP,
            workdir=str(proj_dir),
            with_proxy=True,
            upstream_url="http://127.0.0.1:18000/v1",
            trace_out=proj_dir / "traces.jsonl",
        )


@pytest.mark.skipif(not backend_available(SandboxBackend.BWRAP), reason="bwrap not installed")
def test_live_bwrap_external_project_cli_run_with_unix_proxy(tmp_path: Path) -> None:
    ext_proj = tmp_path / "external_project"
    pkg_dir = ext_proj / "my_benchmark"
    pkg_dir.mkdir(parents=True)
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    (pkg_dir / "eval.py").write_text(
        "import argparse, json, socket, urllib.request\n"
        "p = argparse.ArgumentParser()\n"
        "p.add_argument('--base-url', required=True)\n"
        "args = p.parse_args()\n"
        "# Confirm external network namespace is isolated inside bwrap\n"
        "net_blocked = False\n"
        "try:\n"
        "    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)\n"
        "    s.connect(('1.1.1.1', 53))\n"
        "except OSError:\n"
        "    net_blocked = True\n"
        "assert net_blocked, 'expected --unshare-net inside bwrap'\n"
        "msgs = [{'role': 'user', 'content': 'hi'}]\n"
        "req = urllib.request.Request(\n"
        "    args.base_url + '/chat/completions',\n"
        "    data=json.dumps({'model': 'demo-m', 'messages': msgs}).encode(),\n"
        "    headers={'Content-Type': 'application/json'},\n"
        ")\n"
        "resp = json.loads(urllib.request.urlopen(req, timeout=5).read())\n"
        "assert resp['choices'][0]['message']['content'] == 'bwrap-proxied-ok'\n",
        encoding="utf-8",
    )

    class _UpstreamStub(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: object) -> None:  # pragma: no cover
            return

        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(n)
            payload = json.dumps(
                {
                    "id": "cmpl-bwrap",
                    "object": "chat.completion",
                    "model": "demo-m",
                    "choices": [{"message": {"role": "assistant", "content": "bwrap-proxied-ok"}}],
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    host_work = tmp_path / "host_work"
    host_work.mkdir()
    extra_ro = tmp_path / "extra_ro"
    extra_ro.mkdir()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _UpstreamStub)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    th.start()
    try:
        rc = main(
            [
                "run",
                "--name",
                "ext-bench-v1",
                "--tier",
                "open_access",
                "--backend",
                "bwrap",
                "--workdir",
                str(ext_proj),
                "--mount",
                f"{extra_ro}:{extra_ro}:ro",
                "--with-proxy",
                "--upstream",
                f"http://127.0.0.1:{port}/v1",
                "--cache",
                str(host_work / "cache.jsonl"),
                "--cache-tag",
                "qwen25-14b-awq-rev1",
                "--trace-out",
                str(host_work / "traces.jsonl"),
                "--meta-out",
                str(host_work / "run_meta.json"),
                "--",
                "python3",
                "-m",
                "my_benchmark.eval",
                "--base-url",
                "{proxy_url}",
            ]
        )
        assert rc == 0
        assert (host_work / "cache.jsonl").is_file()
        assert (host_work / "traces.jsonl").is_file()
        assert (host_work / "run_meta.json").is_file()
        assert scan_export_file(host_work / "traces.jsonl") == []
        assert scan_export_file(host_work / "run_meta.json") == []
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=2.0)

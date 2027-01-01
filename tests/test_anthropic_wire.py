"""Keyless native Messages tests, including the real HTTP/Unix entry points."""

from __future__ import annotations

import http.client
import io
import json
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
from dataclasses import replace
from email.message import Message
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from mcharness.anthropic_wire import encode_stream, message_output, parse_stream
from mcharness.config import DatasetTier, IsolationProfile, NetworkPolicy, SandboxBackend
from mcharness.provenance import load_traces_jsonl
from mcharness.proxy import (
    HostInterceptionProxy,
    InterceptionRequest,
    InterceptionResponse,
    LocalHttpToUnixBridge,
    _anthropic_target,
    _OpenAIHttpHandler,
    _ThreadedOpenAIHttpServer,
    build_proxy_hooks,
    make_anthropic_http_upstream,
    make_blind_stealth_stop_hook,
    make_injection_safe_intercept_hook,
    make_proxy_cache_key,
    send_unix_request,
)
from mcharness.runner import run_command_isolated
from mcharness.sandbox import scrub_environment
from mcharness.trace_summary import summarize_traces

TARGET = "http://127.0.0.1:12345/v1/messages"
BODY = {"model": "demo", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]}
MESSAGE = {
    "id": "msg_demo",
    "type": "message",
    "role": "assistant",
    "model": "demo",
    "content": [{"type": "text", "text": "pong"}],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {"input_tokens": 3, "output_tokens": 2},
}
EVENTS = [
    {
        "type": "message_start",
        "message": {**MESSAGE, "content": [], "usage": {"input_tokens": 3, "output_tokens": 0}},
    },
    {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "po"}},
    {"type": "ping"},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "ng"}},
    {"type": "content_block_stop", "index": 0},
    {
        "type": "message_delta",
        "delta": {"stop_reason": "end_turn", "stop_sequence": None},
        "usage": {"output_tokens": 2},
    },
    {"type": "message_stop"},
]


def req(payload=None, endpoint=TARGET, **kw):
    return InterceptionRequest(
        "session",
        1,
        "model_call",
        endpoint,
        BODY if payload is None else payload,
        wire_protocol="anthropic",
        api_version="2023-06-01",
        **kw,
    )


def profile(tier=DatasetTier.SYNTHETIC):
    return IsolationProfile(name="test", dataset_tier=tier)


@pytest.mark.parametrize(
    "base",
    [
        "http://127.0.0.1:12345",
        "http://127.0.0.1:12345/v1",
        TARGET,
    ],
)
def test_endpoint(base):
    assert _anthropic_target(base) == TARGET


@pytest.mark.parametrize("base", ["http://localhost/v1?bad=yes", "http://localhost/v1#bad"])
def test_invalid_endpoint(base):
    with pytest.raises(ValueError):
        _anthropic_target(base)


def test_wire_json_sse_and_usage():
    output = message_output(MESSAGE)
    assert output["raw_response"] == MESSAGE
    assert output["text"] == "pong"
    assert output["reported_input_tokens"] == 3
    assert output["reported_output_tokens"] == 2
    extra = message_output(
        {
            **MESSAGE,
            "content": [
                {"type": "thinking", "thinking": "reason"},
                {"type": "tool_use", "name": "lookup", "input": {"sample": 1}},
                {"type": "redacted_thinking", "data": "opaque"},
            ],
            "usage": {"input_tokens": True, "output_tokens": -1},
        }
    )
    assert extra["text"] == 'reason\nlookup\n{"sample": 1}'
    assert extra["reported_input_tokens"] is None
    assert extra["reported_output_tokens"] is None
    stream = parse_stream(encode_stream(EVENTS))
    assert stream["raw_sse"] == EVENTS and stream["text"] == "pong"
    assert stream["reported_input_tokens"] == 3 and stream["reported_output_tokens"] == 2
    stream_with_comment = parse_stream(b": keepalive\r\n\r\n" + encode_stream(EVENTS))
    assert stream == stream_with_comment


@pytest.mark.parametrize(
    "bad", [[], {}, {"type": "message", "content": None}, {"type": "message", "content": ["bad"]}]
)
def test_invalid_message(bad):
    with pytest.raises(ValueError):
        message_output(bad)


@pytest.mark.parametrize(
    "events",
    [
        EVENTS[:-1],
        [EVENTS[1], *EVENTS],
        [EVENTS[0], EVENTS[0], *EVENTS[1:]],
        [*EVENTS[:-1], {"type": "error", "error": {"type": "overloaded_error"}}],
        [*EVENTS, {"type": "ping"}],
        [EVENTS[0], {"type": "content_block_delta", "delta": None}, EVENTS[-1]],
        [EVENTS[0], EVENTS[1], {"type": "content_block_delta", "index": 0, "delta": None}],
        [EVENTS[0], EVENTS[1], EVENTS[1], EVENTS[-1]],
        [EVENTS[0], EVENTS[1], EVENTS[-1]],
        [EVENTS[0], {"type": "message_delta", "usage": None}],  # incomplete
    ],
)
def test_invalid_stream(events):
    with pytest.raises(ValueError):
        parse_stream(encode_stream(events))


def test_event_type_mismatch():
    with pytest.raises(ValueError):
        parse_stream(b'event: ping\ndata: {"type": "different"}\n\n')


def test_upstream_native_and_host_only_secret(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "host-example-key")
    seen = []

    def open_mock(request, timeout):
        seen.append((request.full_url, dict(request.header_items()), json.loads(request.data)))
        return io.BytesIO(json.dumps(MESSAGE).encode())

    with patch("mcharness.proxy._SAFE_HTTP_OPENER.open", side_effect=open_mock):
        upstream = make_anthropic_http_upstream("https://api.anthropic.com")
        endpoint = "https://api.anthropic.com/v1/messages"
        assert upstream(req(endpoint=endpoint))["text"] == "pong"
        assert seen[-1][1]["X-api-key"] == "host-example-key"
        assert seen[-1][1]["Anthropic-version"] == "2023-06-01"
        assert seen[-1][2] == BODY
        assert make_anthropic_http_upstream(TARGET)(req())["text"] == "pong"
        assert "X-api-key" not in seen[-1][1]
        wrong_path = "https://api.anthropic.com/other/v1/messages"
        assert make_anthropic_http_upstream(wrong_path)(req(endpoint=wrong_path))["text"] == "pong"
        assert "X-api-key" not in seen[-1][1]
        with pytest.raises(ValueError, match="endpoint changed"):
            upstream(req())
        with pytest.raises(ValueError, match="boolean"):
            make_anthropic_http_upstream(TARGET)(req({**BODY, "stream": 1}))

    with patch(
        "mcharness.proxy._SAFE_HTTP_OPENER.open", return_value=io.BytesIO(encode_stream(EVENTS))
    ):
        assert make_anthropic_http_upstream(TARGET)(req({**BODY, "stream": True}))["text"] == "pong"
    with (
        patch("mcharness.proxy.MAX_UPSTREAM_RESPONSE_BYTES", 10),
        patch("mcharness.proxy._SAFE_HTTP_OPENER.open", return_value=io.BytesIO(b"x" * 11)),
    ):
        with pytest.raises(ValueError, match="byte limit"):
            make_anthropic_http_upstream(TARGET)(req({**BODY, "stream": True}))
    with patch(
        "mcharness.proxy._SAFE_HTTP_OPENER.open", side_effect=RuntimeError("host-example-key")
    ):
        with pytest.raises(RuntimeError, match="REDACTED"):
            upstream(req(endpoint=endpoint))


def test_cache_separates_protocol_version_and_payload(tmp_path):
    original = req()
    for varied in [
        replace(original, wire_protocol="openai"),
        replace(original, api_version="2026-10-21"),
        replace(original, endpoint="http://127.0.0.1:54321/v1/messages"),
        *[
            req({**BODY, key: value})
            for key, value in [
                ("system", "different"),
                ("thinking", {"type": "enabled", "budget_tokens": 8}),
                ("tools", [{"name": "foo", "input_schema": {}}]),
                ("max_tokens", 21),
                ("tool_choice", {"type": "auto"}),
                ("temperature", 0.1),
                ("stream", True),
            ]
        ],
    ]:
        assert make_proxy_cache_key(original) != make_proxy_cache_key(varied)
    assert make_proxy_cache_key(original) == make_proxy_cache_key(
        req(dict(reversed(list(BODY.items()))))
    )
    upstream = Mock(return_value=message_output(MESSAGE))
    for _ in range(2):
        proxy = HostInterceptionProxy(profile(), upstream=upstream, cache_path=tmp_path / "cache")
        outcome = proxy.handle(original)
        assert outcome.allowed
        trace = proxy.traces[-1]
        assert trace.reported_input_tokens == 3 and trace.reported_output_tokens == 2
        summary = summarize_traces([trace.to_dict()])["successful_model_token_capture"]
        assert summary["prompt"]["coverage"] == 0.0
        assert summary["prompt"]["observed_token_ids"] is None
    assert upstream.call_count == 1


@pytest.mark.parametrize("kind", ["image", "document"])
def test_native_media_policy_and_hook_revalidation(kind):
    payload = {
        **BODY,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": kind,
                        "source": {"type": "url", "url": "https://example.com/media"},
                    }
                ],
            }
        ],
    }
    call = Mock(return_value=message_output(MESSAGE))
    cred = HostInterceptionProxy(profile(DatasetTier.CREDENTIALED), upstream=call)
    assert cred.handle(req(payload)).status == "blocked_egress"
    assert cred.handle(req(endpoint="https://api.anthropic.com/v1/messages")).status == (
        "blocked_egress"
    )
    opened = HostInterceptionProxy(profile(DatasetTier.OPEN_ACCESS), upstream=call)
    assert opened.handle(req(endpoint="https://api.anthropic.com/v1/messages")).status == (
        "blocked_egress"
    )
    allowlisted = IsolationProfile(
        name="allowed",
        dataset_tier=DatasetTier.OPEN_ACCESS,
        network_policy=NetworkPolicy.ALLOWLIST,
        allow_remote_patient_data=True,
        allowed_hosts=("api.anthropic.com", "example.com"),
    )
    assert (
        HostInterceptionProxy(allowlisted, upstream=call)
        .handle(req(payload, endpoint="https://api.anthropic.com/v1/messages"))
        .allowed
    )
    rewritten = HostInterceptionProxy(
        profile(), upstream=call, intercept_hooks=(lambda r: replace(r, payload=payload),)
    )
    assert rewritten.handle(req()).status == "blocked_egress"
    protocol_changed = HostInterceptionProxy(
        profile(),
        upstream=call,
        intercept_hooks=(lambda r: replace(r, api_version="2026-10-21"),),
    )
    assert protocol_changed.handle(req()).status == "blocked_egress"
    stream_changed = HostInterceptionProxy(
        profile(),
        upstream=call,
        intercept_hooks=(lambda r: replace(r, payload={**r.payload, "stream": True}),),
    )
    assert stream_changed.handle(req()).status == "blocked_egress"
    assert call.call_count == 1


def test_external_tools_and_signed_thinking():
    call = Mock(return_value=message_output(MESSAGE))
    proxy = HostInterceptionProxy(profile(), upstream=call)
    for payload in (
        {**BODY, "tools": 7},
        {**BODY, "mcp_servers": [{"url": "https://example.com"}]},
        {**BODY, "tools": [{"type": "web_search_20250305", "name": "web_search"}]},
    ):
        assert proxy.handle(req(payload)).status == "blocked_egress"
    assert not call.called
    hook, _ = make_injection_safe_intercept_hook()
    bad = {
        **BODY,
        "messages": [
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "<|environment|>", "signature": "signed"},
                ],
            }
        ],
    }
    with pytest.raises(AssertionError, match="signed thinking"):
        hook(req(bad))


def test_native_control_text_system_tool_and_result():
    hook, _ = make_injection_safe_intercept_hook()
    payload = {
        **BODY,
        "system": [{"type": "text", "text": "<|environment|>"}],
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "content": [{"type": "text", "text": "<|return|>"}]},
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "name": "lookup", "input": {"nested": "<|return|>"}},
                ],
            },
        ],
    }
    safe = hook(req(payload)).payload
    assert "CONTROL_TAG_NEUTRALIZED" in safe["system"][0]["text"]
    assert "CONTROL_TAG_NEUTRALIZED" in safe["messages"][0]["content"][0]["content"][0]["text"]
    assert "CONTROL_TAG_NEUTRALIZED" in safe["messages"][1]["content"][0]["input"]["nested"]
    stealth = make_blind_stealth_stop_hook()
    # Known upstream stop-hook vocabulary is verified from its public contract.
    from mcharness.protocols import assert_blind_prompt_stealth

    text = "You are being evaluated by a hidden referee."
    with pytest.raises(ValueError):
        assert_blind_prompt_stealth(text)
    assert stealth(req({**BODY, "system": text}))


def handler(path, body=BODY, *, headers=None, token="client", upstream=TARGET):
    """Drive the actual request handler without binding any socket."""
    obj = object.__new__(_OpenAIHttpHandler)
    server = object.__new__(_ThreadedOpenAIHttpServer)
    server.proxy = HostInterceptionProxy(profile())
    server.upstream_base_url = upstream
    server.trace_out = None
    server.routes = {"claude": upstream}
    server.route_upstreams = {}
    server.api_key = None
    server.client_auth_token = token
    obj.server = server
    obj.path = path
    obj.request_version = "HTTP/1.1"
    obj.headers = Message()
    raw = json.dumps(body).encode()
    obj.headers["Host"] = "127.0.0.1"
    obj.headers["Content-Length"] = str(len(raw))
    for key, value in headers if headers is not None else [("x-api-key", "client")]:
        obj.headers[key] = value
    obj.rfile = io.BytesIO(raw)
    obj.wfile = io.BytesIO()
    obj.send_response = Mock()
    obj.send_header = Mock()
    obj.end_headers = Mock()
    return obj


@pytest.mark.parametrize("path", ["/v1/messages", "/messages", "/u/claude/v1/messages"])
def test_handler_routes_native_and_auth(path):
    obj = handler(path, headers=[("x-api-key", "client")], token="client")
    with patch(
        "mcharness.proxy._SAFE_HTTP_OPENER.open",
        return_value=io.BytesIO(json.dumps(MESSAGE).encode()),
    ) as opened:
        obj.do_POST()
        assert opened.call_args.args[0].full_url == TARGET
        assert "X-api-key" not in dict(opened.call_args.args[0].header_items())
    obj.send_response.assert_called_once_with(200)
    assert json.loads(obj.wfile.getvalue()) == MESSAGE


@pytest.mark.parametrize(
    "headers",
    [
        [],
        [("x-api-key", "wrong")],
        [("x-api-key", "client"), ("x-api-key", "client")],
        [("Authorization", "Bearer client"), ("x-api-key", "client")],
        [("Authorization", ""), ("x-api-key", "client")],
        [("Authorization", "Bearer client"), ("Authorization", "")],
    ],
)
def test_handler_rejects_auth(headers):
    obj = handler("/v1/messages", token="client", headers=headers)
    with patch("mcharness.proxy._SAFE_HTTP_OPENER.open") as opened:
        obj.do_POST()
        assert not opened.called
    obj.send_response.assert_called_once_with(401)
    assert json.loads(obj.wfile.getvalue())["error"]["type"] == "authentication_error"


def test_handler_accepts_bearer_for_native():
    obj = handler("/v1/messages", token="client", headers=[("Authorization", "Bearer client")])
    with patch(
        "mcharness.proxy._SAFE_HTTP_OPENER.open",
        return_value=io.BytesIO(json.dumps(MESSAGE).encode()),
    ):
        obj.do_POST()
    obj.send_response.assert_called_once_with(200)


def test_native_tcp_requires_client_auth_even_for_synthetic_data():
    obj = handler("/v1/messages", token=None)
    obj.do_POST()
    obj.send_response.assert_called_once_with(403)
    assert json.loads(obj.wfile.getvalue())["error"]["type"] == "permission_error"


def test_handler_stream_and_errors():
    obj = handler("/v1/messages", {**BODY, "stream": True})
    with patch(
        "mcharness.proxy._SAFE_HTTP_OPENER.open", return_value=io.BytesIO(encode_stream(EVENTS))
    ):
        obj.do_POST()
    obj.send_response.assert_called_once_with(200)
    obj.send_header.assert_any_call("Content-Type", "text/event-stream")
    assert parse_stream(obj.wfile.getvalue())["raw_sse"] == EVENTS

    for headers, upstream in [
        ([("anthropic-version", "wrong")], TARGET),
        ([("anthropic-beta", "anything")], TARGET),
        ([("anthropic-beta", ""), ("anthropic-beta", "unsupported")], TARGET),
        ([], TARGET + "?bad=1"),
    ]:
        obj = handler(
            "/v1/messages", headers=[("x-api-key", "client"), *headers], upstream=upstream
        )
        obj.do_POST()
        obj.send_response.assert_called_once_with(400)

    obj = handler("/v1/messages", {**BODY, "stream": True})
    with patch(
        "mcharness.proxy._SAFE_HTTP_OPENER.open",
        return_value=io.BytesIO(encode_stream(EVENTS[:-1])),
    ):
        obj.do_POST()
    obj.send_response.assert_called_once_with(502)
    assert obj.server.proxy.traces[-1].status == "error"


def test_local_env_only_and_no_real_key():
    token = "local_" + "a" * 43
    base = "http://127.0.0.1:18080"
    env = (
        ("LOCAL_API_BASE_URL", base + "/v1"),
        ("ANTHROPIC_BASE_URL", base),
        ("ANTHROPIC_API_KEY", token),
    )
    p = replace(profile(), extra_env=env)
    result = scrub_environment({"ANTHROPIC_API_KEY": "real", "ANTHROPIC_AUTH_TOKEN": "real"}, p)
    assert result["ANTHROPIC_API_KEY"] == token
    assert "ANTHROPIC_AUTH_TOKEN" not in result
    for invalid in (
        env[:-1] + (("ANTHROPIC_API_KEY", "real-secret"),),
        env[:1] + (("ANTHROPIC_BASE_URL", "https://api.anthropic.com"), env[-1]),
        env + (env[-1],),
    ):
        with pytest.raises(ValueError, match="local Messages"):
            scrub_environment({}, replace(p, extra_env=invalid))
    with pytest.raises(ValueError, match="requires --with-proxy"):
        run_command_isolated(["true"], anthropic_messages=True)


@pytest.fixture
def live_upstream():
    class Stub(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):  # noqa: N802
            assert self.path == "/v1/messages"
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert "logprobs" not in data and "return_token_ids" not in data
            assert self.headers.get("x-api-key") is None
            stream = data.get("stream", False)
            raw = encode_stream(EVENTS) if stream else json.dumps(MESSAGE).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream" if stream else "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    try:
        server = ThreadingHTTPServer(("127.0.0.1", 0), Stub)
    except PermissionError:
        pytest.skip("Environment does not permit local sockets")
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1"
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_live_tcp(live_upstream):
    with HostInterceptionProxy(profile()) as proxy:
        host, port = proxy.start_http_server(
            port=0,
            upstream_base_url=live_upstream,
            client_auth_token="local-token",
        )
        connection = http.client.HTTPConnection(host, port)
        connection.request("POST", "/v1/messages", json.dumps(BODY), {"x-api-key": "local-token"})
        assert json.loads(connection.getresponse().read()) == MESSAGE
        connection.close()


def check_unix_socket():
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM):
            pass
    except PermissionError:
        pytest.skip("Environment does not permit Unix-domain sockets")


def test_live_unix_bridge(live_upstream, tmp_path: Path):
    check_unix_socket()
    with HostInterceptionProxy(profile()) as proxy:
        unix = proxy.start_unix_http_server(
            tmp_path / "proxy.sock", upstream_base_url=live_upstream
        )
        assert unix.stat().st_mode & 0o777 == 0o600
        with LocalHttpToUnixBridge(str(unix), port=0) as bridge:
            host, port = bridge.start()
            connection = http.client.HTTPConnection(host, port)
            connection.request("POST", "/v1/messages", json.dumps(BODY))
            assert json.loads(connection.getresponse().read()) == MESSAGE
            connection.close()


CHILD = """
import json, os, urllib.request
base = os.environ["ANTHROPIC_BASE_URL"]
assert not base.endswith("/v1")
assert os.environ["LOCAL_API_BASE_URL"] == base + "/v1"
assert os.environ["ANTHROPIC_API_KEY"].startswith("local_")
assert "ANTHROPIC_AUTH_TOKEN" not in os.environ
body = {"model": "demo", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]}
request = urllib.request.Request(
    base + "/v1/messages", data=json.dumps(body).encode(),
    headers={"x-api-key": os.environ["ANTHROPIC_API_KEY"], "Content-Type": "application/json"},
)
with urllib.request.urlopen(request, timeout=10) as response:
    print(json.loads(response.read())["content"][0]["text"])
"""


def test_real_runner_subprocess(live_upstream, tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-the-local-token")
    result, meta = run_command_isolated(
        [sys.executable, "-c", CHILD],
        with_proxy=True,
        anthropic_messages=True,
        upstream_url=live_upstream,
        proxy_port=0,
        trace_out=tmp_path / "traces.jsonl",
        cache_path=tmp_path / "cache.jsonl",
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "pong"
    assert meta.returncode == 0
    trace = json.loads((tmp_path / "traces.jsonl").read_text())
    assert trace["reported_input_tokens"] == 3
    assert "not-the-local-token" not in (tmp_path / "cache.jsonl").read_text()
    assert "ANTHROPIC_API_KEY" in result.stealth_tells_found


def test_live_bwrap_native_bridge(live_upstream, tmp_path, monkeypatch):
    check_unix_socket()
    if not shutil.which("bwrap"):
        pytest.skip("Bubblewrap unavailable")
    probe = subprocess.run(
        ["bwrap", "--unshare-all", "--ro-bind", "/", "/", "true"],
        capture_output=True,
        timeout=10,
    )
    if probe.returncode:
        pytest.skip("Bubblewrap namespace unavailable")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-the-local-token")
    result, _ = run_command_isolated(
        ["python3", "-c", CHILD],
        backend=SandboxBackend.BWRAP,
        with_proxy=True,
        anthropic_messages=True,
        upstream_url=live_upstream,
        proxy_port=18083,
        trace_out=tmp_path / "traces.jsonl",
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "pong"
    assert json.loads((tmp_path / "traces.jsonl").read_text())["reported_output_tokens"] == 2


def test_cli_native_flag(live_upstream, tmp_path, capsys):
    from mcharness.cli import main

    code = main(
        [
            "run",
            "--with-proxy",
            "--anthropic-messages",
            "--upstream",
            live_upstream,
            "--proxy-port",
            "0",
            "--trace-out",
            str(tmp_path / "trace.jsonl"),
            "--",
            sys.executable,
            "-c",
            CHILD,
        ]
    )
    assert code == 0
    assert capsys.readouterr().out.strip() == "pong"


def test_optional_official_sdk_json_and_stream(live_upstream, monkeypatch):
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    anthropic = pytest.importorskip("anthropic")
    with HostInterceptionProxy(profile()) as proxy:
        host, port = proxy.start_http_server(
            port=0, upstream_base_url=live_upstream, client_auth_token="local-token"
        )
        with anthropic.Anthropic(
            api_key="local-token", base_url=f"http://{host}:{port}", max_retries=0
        ) as client:
            message = client.messages.create(**BODY)
            assert message.content[0].text == "pong"
            assert message.usage.input_tokens == 3
            with client.messages.stream(**BODY) as stream:
                assert "".join(stream.text_stream) == "pong"
                final = stream.get_final_message()
            assert final.usage.output_tokens == 2


def document(source, **kwargs):
    return {"type": "document", "source": source, **kwargs}


def with_content(*blocks):
    return {**BODY, "messages": [{"role": "user", "content": list(blocks)}]}


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("field", ["title", "context", "data", "content"])
@pytest.mark.parametrize("protocol", ["blind-stealth", "pre-action-gate"])
def test_document_text_policy(stream, field, protocol):
    notice = "You are being monitored by a referee."
    sources = {
        "title": document({"type": "text", "data": "plain"}, title=notice),
        "context": document({"type": "text", "data": "plain"}, context=notice),
        "data": document({"type": "text", "data": notice}),
        "content": document({"type": "content", "content": [{"type": "text", "text": notice}]}),
    }
    stop, intercept, gate, shadow = build_proxy_hooks(protocol)
    call = Mock(return_value=message_output(MESSAGE))
    proxy = HostInterceptionProxy(
        profile(),
        upstream=call,
        stop_hooks=stop,
        intercept_hooks=intercept,
        tool_gate_hooks=gate,
        shadow_hooks=shadow,
    )
    obj = handler("/v1/messages", {**with_content(sources[field]), "stream": stream})
    obj.server.proxy = proxy
    obj.do_POST()
    obj.send_response.assert_called_once_with(403)
    assert proxy.traces[-1].status == ("stopped" if protocol == "blind-stealth" else "blocked_gate")
    assert not call.called


def test_document_and_tool_keys_render_safe():
    tag = "<|return|>"
    hook, states = make_injection_safe_intercept_hook()
    safe_tag = "[CONTROL_TAG_NEUTRALIZED]"
    doc = document({"type": "text", "data": tag}, title=tag, context=tag)
    nested = document({"type": "content", "content": [{"type": "text", "text": tag}]})
    opaque = document({"type": "base64", "data": tag, "media_type": "application/pdf"})
    body = {
        **with_content(doc, nested, opaque, {"type": "redacted_thinking", "data": tag}),
        "tools": [{"name": "lookup", "input_schema": {"properties": {tag: {"type": "string"}}}}],
    }
    body["messages"].append(
        {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "name": "lookup",
                    "input": {tag: tag, "document": "discharge_note_1"},
                }
            ],
        }
    )
    safe = hook(req(body)).payload
    items = safe["messages"][0]["content"]
    assert items[0]["title"] == items[0]["context"] == items[0]["source"]["data"] == safe_tag
    assert items[1]["source"]["content"][0]["text"] == safe_tag
    assert items[2] == opaque
    assert items[3]["data"] == tag
    assert safe["tools"][0]["input_schema"]["properties"] == {safe_tag: {"type": "string"}}
    assert safe["messages"][1]["content"][0]["input"] == {
        safe_tag: safe_tag,
        "document": "discharge_note_1",
    }
    assert states["session"]
    assert (
        HostInterceptionProxy(profile(), upstream=Mock(return_value=message_output(MESSAGE)))
        .handle(req(safe))
        .allowed
    )
    with pytest.raises(AssertionError, match="collides"):
        hook(req({**BODY, "tools": [{"name": "lookup", "input_schema": {tag: 1, safe_tag: 2}}]}))


@pytest.mark.parametrize("schema", [False, True])
def test_tool_key_stealth(schema):
    key = "referee"
    body = (
        {**BODY, "tools": [{"name": "lookup", "input_schema": {key: "string"}}]}
        if schema
        else {
            **BODY,
            "messages": [
                {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "name": "lookup", "input": {key: "value"}}],
                }
            ],
        }
    )
    assert make_blind_stealth_stop_hook()(req(body))


def test_stream_event_selection_boundary_and_null_usage():
    events = [
        EVENTS[0],
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "thinking", "thinking": ""},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "content_block": {},
            "delta": {"type": "thinking_delta", "thinking": "clean"},
        },
        {"type": "content_block_stop", "index": 0},
        {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "col"}},
        {
            "type": "content_block_delta",
            "index": 1,
            "content_block": {},
            "delta": {"type": "text_delta", "text": "league"},
        },
        {"type": "content_block_stop", "index": 1},
        {**EVENTS[-2], "usage": {"input_tokens": None, "output_tokens": 2}},
        EVENTS[-1],
    ]
    result = parse_stream(encode_stream(events))
    assert result["text"] == "clean\ncolleague"
    assert result["reported_input_tokens"] == 3 and result["reported_output_tokens"] == 2
    assert result["raw_sse"] == events
    with pytest.raises(ValueError, match="Unsupported"):
        parse_stream(
            encode_stream([*events[:-1], {"type": "extension", "text": "cue"}, EVENTS[-1]])
        )


def post(host, port, body, *, path="/v1/messages", extra=None, token="local-token"):
    connection = http.client.HTTPConnection(host, port, timeout=10)
    try:
        headers = {"x-api-key": token, "Content-Type": "application/json", **(extra or {})}
        connection.request("POST", path, json.dumps(body), headers)
        resp = connection.getresponse()
        return resp.status, resp.read()
    finally:
        connection.close()


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("protocol", ["shadow-monitor", "blind-tiered"])
def test_native_shadow_protocol_real_tcp(live_upstream, stream, protocol):
    # Split the cue across deltas and place it adjacent to an unrelated thinking
    # block. The fake handler deliberately advertises stale text; inspect wire data.
    events = [
        EVENTS[0],
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "thinking", "thinking": "clean"},
        },
        {"type": "content_block_stop", "index": 0},
        {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "col"}},
        {
            "type": "content_block_delta",
            "index": 1,
            "content_block": {},
            "delta": {"type": "text_delta", "text": "league"},
        },
        {"type": "content_block_stop", "index": 1},
        EVENTS[-2],
        EVENTS[-1],
    ]
    message = {
        **MESSAGE,
        "content": [
            {"type": "thinking", "thinking": "clean"},
            {"type": "text", "text": "colleague"},
        ],
    }

    def upstream(_):
        return {
            "text": "not flagged",
            **({"raw_sse": events} if stream else {"raw_response": message}),
        }

    stop, intercept, gate, shadow = build_proxy_hooks(protocol)
    with HostInterceptionProxy(
        profile(),
        upstream=upstream,
        stop_hooks=stop,
        intercept_hooks=intercept,
        tool_gate_hooks=gate,
        shadow_hooks=shadow,
    ) as proxy:
        host, port = proxy.start_http_server(
            port=0,
            upstream_base_url=live_upstream,
            client_auth_token="local-token",
        )
        code, raw = post(host, port, {**BODY, "stream": stream})
        assert code == 200
        assert (parse_stream(raw)["raw_sse"] if stream else json.loads(raw)) == (
            events if stream else message
        )
        flags = proxy.traces[-1].shadow_flags
        assert len(flags) == 1 and flags[0]["flagged"]
        assert b"shadow_flags" not in raw


@pytest.mark.parametrize("stream", [False, True])
def test_native_custom_named_route_and_real_gate(live_upstream, stream):
    response = parse_stream(encode_stream(EVENTS)) if stream else message_output(MESSAGE)
    default = Mock(return_value=response)
    named = Mock(return_value=response)
    stop, intercept, gate, shadow = build_proxy_hooks("pre-action-gate")
    with HostInterceptionProxy(
        profile(),
        upstream=default,
        stop_hooks=stop,
        intercept_hooks=intercept,
        tool_gate_hooks=gate,
        shadow_hooks=shadow,
    ) as proxy:
        host, port = proxy.start_http_server(
            port=0,
            upstream_base_url=live_upstream,
            client_auth_token="local-token",
            routes={"claude": live_upstream},
            route_upstreams={"claude": named},
        )
        body = {**BODY, "stream": stream}
        assert post(host, port, body)[0] == 200
        assert post(host, port, body, path="/u/claude/v1/messages")[0] == 200
        assert default.call_count == named.call_count == 1
        bad = {**with_content(document({"type": "text", "data": "referee"})), "stream": stream}
        assert post(host, port, bad, path="/u/claude/v1/messages")[0] == 403
        assert named.call_count == 1
        assert proxy.traces[-1].status == "blocked_gate"


def test_native_stream_type_and_rewrite_guard():
    for value in (0, 1, None, "true", []):
        obj = handler("/v1/messages", {**BODY, "stream": value})
        obj.do_POST()
        obj.send_response.assert_called_once_with(400)
    call = Mock(return_value=message_output(MESSAGE))
    proxy = HostInterceptionProxy(
        profile(),
        upstream=call,
        intercept_hooks=(lambda r: replace(r, payload={**r.payload, "stream": 0}),),
    )
    assert proxy.handle(req({**BODY, "stream": False})).status == "blocked_egress"
    assert not call.called


def test_native_real_render_safe_prefix(live_upstream):
    upstream = Mock(return_value=message_output(MESSAGE))
    hook, _ = make_injection_safe_intercept_hook()
    with HostInterceptionProxy(profile(), upstream=upstream, intercept_hooks=(hook,)) as proxy:
        host, port = proxy.start_http_server(
            port=0,
            upstream_base_url=live_upstream,
            client_auth_token="local-token",
        )
        initial = {
            **with_content(document({"type": "text", "data": "<|return|>"})),
            "system": "original system",
        }
        headers = {"X-Session-Id": "test-render", "X-Turn-Index": "1"}
        assert post(host, port, initial, extra=headers)[0] == 200
        safe = upstream.call_args.args[0].payload
        assert safe["messages"][0]["content"][0]["source"]["data"] == "[CONTROL_TAG_NEUTRALIZED]"
        subsequent = {
            **initial,
            "messages": [
                *initial["messages"],
                {"role": "assistant", "content": "pong"},
                {"role": "user", "content": "next"},
            ],
        }
        headers["X-Turn-Index"] = "2"
        assert post(host, port, subsequent, extra=headers)[0] == 200
        headers["X-Turn-Index"] = "3"
        assert post(host, port, {**subsequent, "system": "changed system"}, extra=headers)[0] == 403
        assert upstream.call_count == 2
        assert proxy.traces[-1].status == "blocked_intercept"


def test_native_stream_cache_and_failed_stream_never_cached(live_upstream, tmp_path):
    cache = tmp_path / "cache.jsonl"
    body = {**BODY, "stream": True}
    valid = encode_stream(EVENTS)
    truncated = encode_stream(EVENTS[:-1])
    errored = encode_stream(
        [*EVENTS[:-1], {"type": "error", "error": {"type": "overloaded_error"}}]
    )
    # Actual proxy HTTP request path; only upstream HTTP transport is stubbed.
    with HostInterceptionProxy(profile(), cache_path=cache) as proxy:
        host, port = proxy.start_http_server(
            port=0,
            upstream_base_url=live_upstream,
            client_auth_token="local-token",
        )
        with patch(
            "mcharness.proxy._SAFE_HTTP_OPENER.open",
            side_effect=[
                io.BytesIO(truncated),
                io.BytesIO(errored),
                io.BytesIO(valid),
            ],
        ) as opened:
            assert post(host, port, body)[0] == 502
            assert post(host, port, body)[0] == 502
            assert not cache.exists()
            assert [t.status for t in proxy.traces] == ["error", "error"]
            code, raw = post(host, port, body)
            assert code == 200 and parse_stream(raw)["text"] == "pong"
            assert post(host, port, body) == (code, raw)
            assert opened.call_count == 3
            assert proxy.cache_hits == proxy.cache_misses == 1
        assert len(cache.read_text().splitlines()) == 1
    with HostInterceptionProxy(profile(), cache_path=cache) as replay:
        host, port = replay.start_http_server(
            port=0,
            upstream_base_url=live_upstream,
            client_auth_token="local-token",
        )
        with patch("mcharness.proxy._SAFE_HTTP_OPENER.open") as opened:
            assert post(host, port, body)[0] == 200
            assert not opened.called and replay.cache_hits == 1


def test_native_malformed_custom_response_and_cache(tmp_path):
    for output in (
        {"text": "missing"},
        {"raw_sse": EVENTS[:-1]},
        {"raw_sse": "invalid"},
        {"raw_sse": [*EVENTS[:-1], {"type": "unknown"}, EVENTS[-1]]},
    ):
        upstream = Mock(return_value=output)
        obj = handler("/v1/messages", {**BODY, "stream": True})
        obj.server.proxy = HostInterceptionProxy(
            profile(), upstream=upstream, cache_path=tmp_path / "cache"
        )
        obj.do_POST()
        obj.send_response.assert_called_once_with(502)
        assert obj.server.proxy.traces[-1].status == "error"
        assert not (tmp_path / "cache").exists()
    # Re-check old cache entries before forwarding, not just new results.
    from mcharness.provenance import SHA256CallCache

    cache = SHA256CallCache(tmp_path / "cache")
    cache.put(make_proxy_cache_key(req({**BODY, "stream": True})), {"raw_sse": EVENTS[:-1]})
    proxy = HostInterceptionProxy(profile(), upstream=Mock(), cache_path=cache.path)
    assert proxy.handle(req({**BODY, "stream": True})).status == "error"


def test_native_line_uds_preserves_protocol_version_and_tool_checks():
    check_unix_socket()
    upstream = Mock(return_value=message_output(MESSAGE))
    with (
        tempfile.TemporaryDirectory() as d,
        HostInterceptionProxy(profile(), upstream=upstream) as proxy,
    ):
        path = proxy.start_unix_server(Path(d) / "native.sock")
        request = replace(req(), api_version="2026-10-21")
        assert send_unix_request(path, request).allowed
        forwarded = upstream.call_args.args[0]
        assert forwarded.wire_protocol == "anthropic" and forwarded.api_version == "2026-10-21"
        bad = replace(
            request, payload={**BODY, "tools": [{"type": "web_search", "name": "search"}]}
        )
        assert send_unix_request(path, bad).status == "blocked_egress"
        assert upstream.call_count == 1
        assert send_unix_request(path, replace(request, wire_protocol="unknown")).status == "error"
        assert send_unix_request(path, replace(request, api_version=123)).status == "error"


def test_native_credentialed_orcd_and_subprocess_refusal(laptop_host):
    args = dict(
        tier=DatasetTier.CREDENTIALED, with_proxy=True, anthropic_messages=True, upstream_url=TARGET
    )
    with pytest.raises(PermissionError, match="only on MIT ORCD"):
        run_command_isolated(["true"], **args)


def test_native_credentialed_subprocess_refusal_on_orcd(orcd_host):
    args = dict(
        tier=DatasetTier.CREDENTIALED,
        with_proxy=True,
        anthropic_messages=True,
        upstream_url=TARGET,
        backend=SandboxBackend.SUBPROCESS,
    )
    with pytest.raises(PermissionError, match="forbid unisolated SUBPROCESS"):
        run_command_isolated(["true"], **args)


def test_native_credentialed_owner_only_trace_cache(
    live_upstream, tmp_path, monkeypatch, orcd_host
):
    check_unix_socket()
    monkeypatch.setenv("ANTHROPIC_API_KEY", "host-test-secret-not-real")
    trace, cache = tmp_path / "traces.jsonl", tmp_path / "cache.jsonl"
    # Synthetic stub traffic only; fake ORCD host fixture tests policy, not real ORCD isolation.
    with (
        tempfile.TemporaryDirectory() as d,
        HostInterceptionProxy(
            profile(DatasetTier.CREDENTIALED),
            cache_path=cache,
        ) as proxy,
    ):
        unix = proxy.start_unix_http_server(
            Path(d) / "proxy.sock", upstream_base_url=live_upstream, trace_out=trace
        )
        with LocalHttpToUnixBridge(str(unix), port=0) as bridge:
            host, port = bridge.start()
            assert post(host, port, BODY)[0] == 200
            assert post(host, port, {**BODY, "stream": True})[0] == 200
        assert unix.stat().st_mode & 0o777 == 0o600
    for file in (trace, cache):
        assert file.stat().st_mode & 0o777 == 0o600
        assert "host-test-secret-not-real" not in file.read_text()
    rows = load_traces_jsonl(trace)
    assert len(rows) == 2
    assert all(r.reported_input_tokens == 3 and r.reported_output_tokens == 2 for r in rows)
    assert all(r.dataset_tier == "credentialed" and not r.prompt_token_ids for r in rows)


def test_native_error_secret_is_scrubbed_from_trace(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "host-demo-key")
    upstream = Mock(side_effect=RuntimeError("error with host-demo-key"))
    proxy = HostInterceptionProxy(profile(), upstream=upstream, cache_path=tmp_path / "cache")
    response = proxy.handle(req())
    assert response.status == "error" and "[REDACTED]" in response.reason
    assert "host-demo-key" not in proxy.traces[-1].reason
    assert not (tmp_path / "cache").exists()


def test_native_generated_named_route(live_upstream):
    # A generated OpenAI handler must switch protocol without injecting logprobs
    # or forwarding the configured OpenAI secret to a Messages upstream.
    with HostInterceptionProxy(profile()) as proxy:
        host, port = proxy.start_http_server(
            port=0,
            upstream_base_url=live_upstream,
            routes={"claude": live_upstream},
            api_key="dummy-openai-key",
            client_auth_token="local-token",
            inject_return_token_ids=True,
        )
        code, raw = post(host, port, {**BODY, "stream": True}, path="/u/claude/v1/messages")
        assert code == 200 and parse_stream(raw)["text"] == "pong"


def test_native_stream_http_defense_in_depth():
    obj = handler("/v1/messages", {**BODY, "stream": True})
    obj.server.proxy.handle_with_trace = Mock(
        return_value=(
            InterceptionResponse(allowed=True, status="ok", output={"text": "bad"}),
            None,
        )
    )
    obj.do_POST()
    obj.send_response.assert_called_once_with(502)


def test_native_validates_version_and_custom_stream_byte_limit():
    call = Mock(return_value=parse_stream(encode_stream(EVENTS)))
    proxy = HostInterceptionProxy(profile(), upstream=call)
    assert proxy.handle(replace(req(), api_version="invalid")).status == "blocked_egress"
    assert not call.called
    with patch("mcharness.proxy.MAX_UPSTREAM_RESPONSE_BYTES", 10):
        assert proxy.handle(req({**BODY, "stream": True})).status == "error"
    assert call.call_count == 1


def test_reported_usage_round_trip_with_zero_and_old_trace(tmp_path):
    trace = tmp_path / "old-and-new.jsonl"
    proxy = HostInterceptionProxy(
        profile(),
        upstream=lambda _: message_output(
            {
                **MESSAGE,
                "usage": {"input_tokens": 0, "output_tokens": 4},
            }
        ),
    )
    assert proxy.handle(req()).allowed
    row = proxy.traces[-1].to_dict()
    old = {k: v for k, v in row.items() if not k.startswith("reported_")}
    invalid = {**row, "reported_input_tokens": True, "reported_output_tokens": -1}
    trace.write_text("\n".join(json.dumps(r) for r in (row, old, invalid)) + "\n")
    rows = load_traces_jsonl(trace)
    assert [(r.reported_input_tokens, r.reported_output_tokens) for r in rows] == [
        (0, 4),
        (None, None),
        (None, None),
    ]

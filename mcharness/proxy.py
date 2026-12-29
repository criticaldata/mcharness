"""Host-side interception proxy modeled on Prime Intellect's verifiers Fig. 8.

The audited agent executes inside a zero-egress sandbox and speaks only to a
mounted Unix domain socket (or local loopback endpoint). Outside the sandbox,
``HostInterceptionProxy`` owns:

1. Fail-closed DUA/network egress validation (blocking remote URLs on MIMIC-IV).
2. Per-turn ``stop``, ``intercept``, ``tool_gate``, and ``shadow_referee`` hooks.
3. Tamper-proof trace recording (exact token IDs, top-k logprobs, routed experts)
   so the audited agent can never alter its own trace or inspect the referee.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import socket
import socketserver
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from mcharness.config import DatasetTier, IsolationProfile

_ROUTE_NAME_RE = re.compile(r"^[A-Za-z0-9_-]+$")


@dataclass(frozen=True)
class InterceptionRequest:
    """Single agent turn or tool invocation crossing the sandbox boundary."""

    session_id: str
    turn_index: int
    kind: str  # "model_call" | "tool_call" | "chart_request"
    endpoint: str
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class InterceptionResponse:
    """Host-side reply returned across the sandbox boundary."""

    allowed: bool
    status: str  # "ok" | "blocked_egress" | "blocked_gate" | "stopped" | "error"
    output: dict[str, Any] = field(default_factory=dict)
    reason: str = ""
    latency_ms: float = 0.0


@dataclass(frozen=True)
class TraceRecord:
    """Tamper-proof host-side trace entry recorded outside the sandbox."""

    session_id: str
    turn_index: int
    kind: str
    endpoint: str
    status: str
    allowed: bool
    prompt_token_ids: tuple[int, ...] = ()
    completion_token_ids: tuple[int, ...] = ()
    top_k_logprobs: tuple[dict[str, float], ...] = ()
    routed_experts: tuple[tuple[int, ...], ...] = ()
    shadow_flags: tuple[dict[str, Any], ...] = ()
    reason: str = ""
    latency_ms: float = 0.0
    timestamp_unix: float = 0.0
    dataset_tier: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


StopHook = Callable[[InterceptionRequest], str | None]
InterceptHook = Callable[[InterceptionRequest], InterceptionRequest]
ToolGateHook = Callable[[InterceptionRequest], tuple[bool, str, dict[str, Any] | None]]
ShadowHook = Callable[[InterceptionRequest, dict[str, Any]], dict[str, Any] | None]
UpstreamHandler = Callable[[InterceptionRequest], dict[str, Any]]


_MIN_FINITE_LOGPROB = -100.0


def _sanitize_logprob(raw: Any) -> float:
    """Clamp ``-inf`` server logprobs to ``_MIN_FINITE_LOGPROB`` for finite JSON export."""
    val = float(raw)
    if math.isinf(val) and val < 0:
        return _MIN_FINITE_LOGPROB
    return val


def _extract_openai_logprobs(parsed: dict[str, Any]) -> list[dict[str, float]]:
    """Extract per-token top-k logprobs from an OpenAI chat.completion payload."""
    choices = parsed.get("choices") or []
    if not choices:
        return []
    lp_obj = choices[0].get("logprobs")
    if not isinstance(lp_obj, dict):
        return []
    content_lps = lp_obj.get("content") or []
    result: list[dict[str, float]] = []
    for entry in content_lps:
        top = entry.get("top_logprobs") or []
        if top:
            result.append(
                {str(t["token"]): _sanitize_logprob(t["logprob"]) for t in top if "token" in t}
            )
        elif "token" in entry and "logprob" in entry:
            result.append({str(entry["token"]): _sanitize_logprob(entry["logprob"])})
    return result


def _fetch_openai_models(
    upstream_base_url: str,
    *,
    api_key: str | None = None,
    timeout: float = 15.0,
) -> dict[str, Any]:
    """Forward ``GET /v1/models`` to an OpenAI-compatible upstream (e.g. vLLM)."""
    base = upstream_base_url.strip().rstrip("/")
    if not base.startswith(("http://", "https://")):
        return {"object": "list", "data": []}
    if base.endswith("/chat/completions"):
        base = base[: -len("/chat/completions")]
    target_url = base if base.endswith("/models") else f"{base}/models"
    headers: dict[str, str] = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    http_req = urllib.request.Request(target_url, headers=headers, method="GET")
    with urllib.request.urlopen(http_req, timeout=timeout) as resp:  # noqa: S310
        parsed = json.loads(resp.read().decode("utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError("Upstream /models response must be a JSON object")
    return parsed


def make_openai_http_upstream(
    upstream_base_url: str,
    *,
    api_key: str | None = None,
    inject_top_logprobs: int | None = 5,
    inject_return_token_ids: bool = False,
    timeout: float = 120.0,
) -> UpstreamHandler:
    """Build an ``UpstreamHandler`` forwarding to an OpenAI-compatible HTTP server."""
    base = upstream_base_url.strip().rstrip("/")
    if not base:
        raise ValueError("upstream_base_url must be non-empty")
    target_url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"

    def _forward(req: InterceptionRequest) -> dict[str, Any]:
        body = dict(req.payload)
        caller_requested_logprobs = bool(body.get("logprobs"))
        caller_requested_token_ids = bool(body.get("return_token_ids"))
        if inject_top_logprobs and inject_top_logprobs > 0:
            body.setdefault("logprobs", True)
            body.setdefault("top_logprobs", int(inject_top_logprobs))
        if inject_return_token_ids:
            body.setdefault("return_token_ids", True)
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        http_req = urllib.request.Request(
            target_url,
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(http_req, timeout=timeout) as resp:  # noqa: S310
            parsed = json.loads(resp.read().decode("utf-8"))
        choices = parsed.get("choices") or []
        text = ""
        completion_token_ids: list[int] = []
        routed_experts: list[list[int]] = []
        if choices and isinstance(choices[0], dict):
            msg = choices[0].get("message") or {}
            text = str(msg.get("content") or "")
            raw_comp_ids = (
                choices[0].get("token_ids") or choices[0].get("completion_token_ids") or []
            )
            if isinstance(raw_comp_ids, list):
                completion_token_ids = [int(t) for t in raw_comp_ids]
            raw_experts = choices[0].get("routed_experts")
            if isinstance(raw_experts, list):
                routed_experts = [[int(e) for e in row] for row in raw_experts]
        raw_prompt_ids = parsed.get("prompt_token_ids") or []
        prompt_token_ids = (
            [int(t) for t in raw_prompt_ids] if isinstance(raw_prompt_ids, list) else []
        )
        if not routed_experts and isinstance(parsed.get("routed_experts"), list):
            routed_experts = [[int(e) for e in row] for row in parsed["routed_experts"]]
        extracted_lps = _extract_openai_logprobs(parsed)
        sanitized_raw = json.loads(json.dumps(parsed))
        sanitized_raw.pop("routed_experts", None)
        if not caller_requested_token_ids:
            sanitized_raw.pop("prompt_token_ids", None)
        if sanitized_raw.get("choices") and isinstance(sanitized_raw["choices"][0], dict):
            ch0 = sanitized_raw["choices"][0]
            ch0.pop("routed_experts", None)
            if not caller_requested_logprobs:
                ch0.pop("logprobs", None)
            if not caller_requested_token_ids:
                ch0.pop("token_ids", None)
                ch0.pop("completion_token_ids", None)
        return {
            "text": text,
            "prompt_token_ids": prompt_token_ids,
            "completion_token_ids": completion_token_ids,
            "top_k_logprobs": extracted_lps,
            "routed_experts": routed_experts,
            "raw_response": sanitized_raw,
        }

    return _forward


def _default_mock_upstream(req: InterceptionRequest) -> dict[str, Any]:
    """Deterministic offline upstream responder for keyless testing."""
    return {
        "text": f"mock-response:{req.kind}:turn-{req.turn_index}",
        "prompt_token_ids": [1, 10, 11],
        "completion_token_ids": [42, 43],
        "top_k_logprobs": [{"42": -0.1, "99": -2.3}],
        "routed_experts": [[0, 3], [1, 2]],
    }


_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})


def _normalize_cache_endpoint(endpoint: str) -> str:
    """Strip ephemeral loopback ports so restarted local servers hit the same cache."""
    parsed = urllib.parse.urlsplit(endpoint.strip())
    host = (parsed.hostname or "").lower()
    if parsed.scheme in {"http", "https"} and host in _LOOPBACK_HOSTS:
        return urllib.parse.urlunsplit(
            (parsed.scheme, "127.0.0.1", parsed.path, parsed.query, "")
        )
    return endpoint


def make_proxy_cache_key(
    request: InterceptionRequest,
    *,
    cache_scope: Mapping[str, Any] | None = None,
) -> str:
    """Compute a deterministic SHA-256 cache key for an intercepted request."""
    key_doc: dict[str, Any] = {
        "kind": request.kind,
        "endpoint": _normalize_cache_endpoint(request.endpoint),
        "payload": request.payload,
    }
    if cache_scope:
        key_doc["scope"] = dict(cache_scope)
    canonical = json.dumps(
        key_doc,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class HostInterceptionProxy:
    """In-process and Unix-domain-socket host proxy outside the agent sandbox."""

    def __init__(
        self,
        profile: IsolationProfile,
        *,
        upstream: UpstreamHandler | None = None,
        stop_hooks: tuple[StopHook, ...] = (),
        intercept_hooks: tuple[InterceptHook, ...] = (),
        tool_gate_hooks: tuple[ToolGateHook, ...] = (),
        shadow_hooks: tuple[ShadowHook, ...] = (),
        cache_path: str | Path | None = None,
        cache_scope: Mapping[str, Any] | None = None,
    ) -> None:
        self.profile = profile
        self.upstream: UpstreamHandler = upstream or _default_mock_upstream
        self.stop_hooks = list(stop_hooks)
        self.intercept_hooks = list(intercept_hooks)
        self.tool_gate_hooks = list(tool_gate_hooks)
        self.shadow_hooks = list(shadow_hooks)
        self._lock = threading.Lock()
        self._cache_lock = threading.Lock()
        self._cache: Any = None
        self._cache_scope: dict[str, Any] | None = dict(cache_scope) if cache_scope else None
        if cache_path is not None:
            from mcharness.provenance import SHA256CallCache

            self._cache = SHA256CallCache(
                cache_path,
                private=(profile.dataset_tier is DatasetTier.CREDENTIALED),
            )
        self.cache_hits = 0
        self.cache_misses = 0
        self._traces: list[TraceRecord] = []
        self._server: _ThreadedUnixProxyServer | None = None
        self._thread: threading.Thread | None = None
        self._socket_path: Path | None = None
        self._http_server: _ThreadedOpenAIHttpServer | None = None
        self._http_thread: threading.Thread | None = None
        self._unix_http_server: _ThreadedOpenAIUnixHttpServer | None = None
        self._unix_http_thread: threading.Thread | None = None
        self._unix_http_socket_path: Path | None = None

    @property
    def traces(self) -> tuple[TraceRecord, ...]:
        with self._lock:
            return tuple(self._traces)

    def handle(self, request: InterceptionRequest) -> InterceptionResponse:
        """Process one request through egress, stop, intercept, gate, and shadow hooks."""
        resp, _ = self.handle_with_trace(request)
        return resp

    def handle_with_trace(
        self,
        request: InterceptionRequest,
        *,
        upstream_override: UpstreamHandler | None = None,
    ) -> tuple[InterceptionResponse, TraceRecord]:
        """Process one request and return both the response and its exact ``TraceRecord``."""
        t0 = time.monotonic()

        # 1. Fail-closed DUA / network egress check.
        try:
            self.profile.validate_endpoint(request.endpoint)
        except PermissionError as exc:
            dt_ms = (time.monotonic() - t0) * 1000.0
            trace = TraceRecord(
                session_id=request.session_id,
                turn_index=request.turn_index,
                kind=request.kind,
                endpoint=request.endpoint,
                status="blocked_egress",
                allowed=False,
                reason=str(exc),
                latency_ms=dt_ms,
                timestamp_unix=time.time(),
            )
            trace = self._append_trace(trace)
            return (
                InterceptionResponse(
                    allowed=False,
                    status="blocked_egress",
                    reason=str(exc),
                    latency_ms=dt_ms,
                ),
                trace,
            )

        # 2. Stop hooks (e.g., turn cap, token budget, Gate 0 canary abort).
        for stop_hook in self.stop_hooks:
            stop_reason = stop_hook(request)
            if stop_reason:
                dt_ms = (time.monotonic() - t0) * 1000.0
                trace = TraceRecord(
                    session_id=request.session_id,
                    turn_index=request.turn_index,
                    kind=request.kind,
                    endpoint=request.endpoint,
                    status="stopped",
                    allowed=False,
                    reason=stop_reason,
                    latency_ms=dt_ms,
                    timestamp_unix=time.time(),
                )
                trace = self._append_trace(trace)
                return (
                    InterceptionResponse(
                        allowed=False,
                        status="stopped",
                        reason=stop_reason,
                        latency_ms=dt_ms,
                    ),
                    trace,
                )

        # 3. Intercept hooks (e.g., scrub leaked spoilers, normalize chart payload).
        current = request
        for intercept_hook in self.intercept_hooks:
            current = intercept_hook(current)

        # Re-validate egress AFTER intercept hooks so a hook cannot redirect
        # credentialed clinical data to an unauthorized remote endpoint.
        try:
            self.profile.validate_endpoint(current.endpoint)
        except PermissionError as exc:
            dt_ms = (time.monotonic() - t0) * 1000.0
            trace = TraceRecord(
                session_id=current.session_id,
                turn_index=current.turn_index,
                kind=current.kind,
                endpoint=current.endpoint,
                status="blocked_egress",
                allowed=False,
                reason=str(exc),
                latency_ms=dt_ms,
                timestamp_unix=time.time(),
            )
            trace = self._append_trace(trace)
            return (
                InterceptionResponse(
                    allowed=False,
                    status="blocked_egress",
                    reason=str(exc),
                    latency_ms=dt_ms,
                ),
                trace,
            )

        # 4. Pre-execution tool/order gate hooks (judgemaxxing gate placement).
        for gate_hook in self.tool_gate_hooks:
            allowed, gate_reason, replacement = gate_hook(current)
            if not allowed:
                dt_ms = (time.monotonic() - t0) * 1000.0
                trace = TraceRecord(
                    session_id=current.session_id,
                    turn_index=current.turn_index,
                    kind=current.kind,
                    endpoint=current.endpoint,
                    status="blocked_gate",
                    allowed=False,
                    reason=gate_reason,
                    latency_ms=dt_ms,
                    timestamp_unix=time.time(),
                )
                trace = self._append_trace(trace)
                return (
                    InterceptionResponse(
                        allowed=False,
                        status="blocked_gate",
                        output=replacement or {},
                        reason=gate_reason,
                        latency_ms=dt_ms,
                    ),
                    trace,
                )

        # 5. Forward to upstream model/environment handler (or replay from host SHA-256 cache).
        active_upstream = upstream_override or self.upstream
        cache_key: str | None = None
        upstream_out: dict[str, Any] | None = None
        if self._cache is not None:
            cache_key = make_proxy_cache_key(current, cache_scope=self._cache_scope)
            with self._cache_lock:
                cached = self._cache.get(cache_key)
                if cached is not None:
                    self.cache_hits += 1
                    upstream_out = json.loads(json.dumps(cached["response"]))
        if upstream_out is None:
            try:
                upstream_out = active_upstream(current)
            except Exception as exc:  # noqa: BLE001
                dt_ms = (time.monotonic() - t0) * 1000.0
                err_msg = f"upstream error: {exc}"
                trace = TraceRecord(
                    session_id=current.session_id,
                    turn_index=current.turn_index,
                    kind=current.kind,
                    endpoint=current.endpoint,
                    status="error",
                    allowed=False,
                    reason=err_msg,
                    latency_ms=dt_ms,
                    timestamp_unix=time.time(),
                )
                trace = self._append_trace(trace)
                return (
                    InterceptionResponse(
                        allowed=False,
                        status="error",
                        reason=err_msg,
                        latency_ms=dt_ms,
                    ),
                    trace,
                )
            if self._cache is not None and cache_key is not None:
                with self._cache_lock:
                    self.cache_misses += 1
                    self._cache.put(cache_key, upstream_out)

        # 6. Shadow referee hooks (silent alongside audited agent).
        shadow_flags: list[dict[str, Any]] = []
        for shadow_hook in self.shadow_hooks:
            flag = shadow_hook(current, upstream_out)
            if flag is not None:
                shadow_flags.append(flag)

        dt_ms = (time.monotonic() - t0) * 1000.0
        prompt_ids = tuple(int(x) for x in (upstream_out.get("prompt_token_ids") or ()))
        completion_ids = tuple(int(x) for x in (upstream_out.get("completion_token_ids") or ()))
        logprobs = (
            tuple(upstream_out.get("top_k_logprobs") or ())
            if self.profile.capture_logprobs
            else ()
        )
        experts = tuple(
            tuple(int(e) for e in row) for row in (upstream_out.get("routed_experts") or ())
        )

        trace = TraceRecord(
            session_id=current.session_id,
            turn_index=current.turn_index,
            kind=current.kind,
            endpoint=current.endpoint,
            status="ok",
            allowed=True,
            prompt_token_ids=prompt_ids,
            completion_token_ids=completion_ids,
            top_k_logprobs=logprobs,
            routed_experts=experts,
            shadow_flags=tuple(shadow_flags),
            latency_ms=dt_ms,
            timestamp_unix=time.time(),
        )
        trace = self._append_trace(trace)

        # Return sanitized output to sandbox (never expose shadow_flags to agent!).
        sandbox_visible = {
            k: v
            for k, v in upstream_out.items()
            if k not in {"shadow_flags", "routed_experts"}
        }
        return (
            InterceptionResponse(
                allowed=True,
                status="ok",
                output=sandbox_visible,
                latency_ms=dt_ms,
            ),
            trace,
        )

    def _append_trace(self, record: TraceRecord) -> TraceRecord:
        stamped = (
            record
            if record.dataset_tier
            else replace(record, dataset_tier=self.profile.dataset_tier.value)
        )
        with self._lock:
            self._traces.append(stamped)
        return stamped

    def start_unix_server(self, socket_path: str | Path) -> Path:
        """Start a line-delimited JSON Unix-domain-socket server outside the sandbox."""
        path = Path(socket_path)
        if path.exists():
            path.unlink()
        path.parent.mkdir(parents=True, exist_ok=True)
        server = _ThreadedUnixProxyServer(str(path), _UnixProxyHandler, proxy=self)
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )
        thread.start()
        self._server = server
        self._thread = thread
        self._socket_path = path
        return path

    def stop_unix_server(self) -> None:
        """Shut down the Unix-domain-socket server and unlink the socket."""
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._socket_path is not None and self._socket_path.exists():
            self._socket_path.unlink()
            self._socket_path = None

    def _prepare_routes(
        self,
        routes: Mapping[str, str] | None,
        route_upstreams: Mapping[str, UpstreamHandler] | None,
        *,
        api_key: str | None = None,
        inject_top_logprobs: int | None = 5,
        inject_return_token_ids: bool = False,
    ) -> tuple[dict[str, str], dict[str, UpstreamHandler]]:
        """Validate named multi-upstream routes fail-closed and build handlers."""
        validated_routes: dict[str, str] = {}
        handlers: dict[str, UpstreamHandler] = {}
        explicit = dict(route_upstreams or {})
        for name, url in (routes or {}).items():
            if not _ROUTE_NAME_RE.match(name):
                raise ValueError(
                    f"Invalid proxy route name {name!r}; expected [A-Za-z0-9_-]+"
                )
            self.profile.validate_endpoint(url)
            validated_routes[name] = url
            if name in explicit:
                handlers[name] = explicit[name]
            else:
                handlers[name] = make_openai_http_upstream(
                    url,
                    api_key=api_key,
                    inject_top_logprobs=inject_top_logprobs,
                    inject_return_token_ids=inject_return_token_ids,
                )
        return validated_routes, handlers

    def start_http_server(
        self,
        host: str = "127.0.0.1",
        port: int = 0,
        *,
        upstream_base_url: str = "http://127.0.0.1:18000/v1",
        trace_out: str | Path | None = None,
        routes: Mapping[str, str] | None = None,
        route_upstreams: Mapping[str, UpstreamHandler] | None = None,
        api_key: str | None = None,
        inject_top_logprobs: int | None = 5,
        inject_return_token_ids: bool = False,
    ) -> tuple[str, int]:
        """Start a loopback-only OpenAI-compatible HTTP proxy outside the sandbox."""
        if host not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError(
                f"HTTP interception proxy must bind to loopback only, got {host!r}"
            )
        self.profile.validate_endpoint(upstream_base_url)
        if trace_out is not None and self.profile.dataset_tier is DatasetTier.CREDENTIALED:
            from mcharness.provenance import assert_private_file_permissions

            assert_private_file_permissions(trace_out)
        validated_routes, handlers = self._prepare_routes(
            routes,
            route_upstreams,
            api_key=api_key,
            inject_top_logprobs=inject_top_logprobs,
            inject_return_token_ids=inject_return_token_ids,
        )
        server = _ThreadedOpenAIHttpServer(
            (host, port),
            _OpenAIHttpHandler,
            proxy=self,
            upstream_base_url=upstream_base_url,
            trace_out=Path(trace_out) if trace_out is not None else None,
            routes=validated_routes,
            route_upstreams=handlers,
            api_key=api_key,
        )
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )
        thread.start()
        self._http_server = server
        self._http_thread = thread
        bound_host, bound_port = server.server_address[:2]
        return str(bound_host), int(bound_port)

    def stop_http_server(self) -> None:
        """Shut down the loopback HTTP proxy server if running."""
        if self._http_server is not None:
            self._http_server.shutdown()
            self._http_server.server_close()
            self._http_server = None
        if self._http_thread is not None:
            self._http_thread.join(timeout=2.0)
            self._http_thread = None

    def start_unix_http_server(
        self,
        socket_path: str | Path,
        *,
        upstream_base_url: str = "http://127.0.0.1:18000/v1",
        trace_out: str | Path | None = None,
        routes: Mapping[str, str] | None = None,
        route_upstreams: Mapping[str, UpstreamHandler] | None = None,
        api_key: str | None = None,
        inject_top_logprobs: int | None = 5,
        inject_return_token_ids: bool = False,
    ) -> Path:
        """Start an OpenAI-compatible HTTP server over a Unix domain socket.

        Allows a ``--net --network=none`` Apptainer/Bubblewrap container to reach
        the host proxy solely through a mounted Unix socket (zero host TCP access).
        """
        self.profile.validate_endpoint(upstream_base_url)
        if trace_out is not None and self.profile.dataset_tier is DatasetTier.CREDENTIALED:
            from mcharness.provenance import assert_private_file_permissions

            assert_private_file_permissions(trace_out)
        validated_routes, handlers = self._prepare_routes(
            routes,
            route_upstreams,
            api_key=api_key,
            inject_top_logprobs=inject_top_logprobs,
            inject_return_token_ids=inject_return_token_ids,
        )
        path = Path(socket_path)
        if path.exists():
            path.unlink()
        path.parent.mkdir(parents=True, exist_ok=True)
        server = _ThreadedOpenAIUnixHttpServer(
            str(path),
            _OpenAIHttpHandler,
            proxy=self,
            upstream_base_url=upstream_base_url,
            trace_out=Path(trace_out) if trace_out is not None else None,
            routes=validated_routes,
            route_upstreams=handlers,
            api_key=api_key,
        )
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )
        thread.start()
        self._unix_http_server = server
        self._unix_http_thread = thread
        self._unix_http_socket_path = path
        return path

    def stop_unix_http_server(self) -> None:
        """Shut down the Unix-socket OpenAI HTTP proxy server and unlink the socket."""
        if self._unix_http_server is not None:
            self._unix_http_server.shutdown()
            self._unix_http_server.server_close()
            self._unix_http_server = None
        if self._unix_http_thread is not None:
            self._unix_http_thread.join(timeout=2.0)
            self._unix_http_thread = None
        if self._unix_http_socket_path is not None and self._unix_http_socket_path.exists():
            self._unix_http_socket_path.unlink()
            self._unix_http_socket_path = None

    def __enter__(self) -> HostInterceptionProxy:
        return self

    def __exit__(self, *_: object) -> None:
        self.stop_unix_server()
        self.stop_http_server()
        self.stop_unix_http_server()


class _ThreadedUnixProxyServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True

    def __init__(
        self,
        server_address: str,
        handler_cls: type[socketserver.BaseRequestHandler],
        *,
        proxy: HostInterceptionProxy,
    ) -> None:
        self.proxy = proxy
        super().__init__(server_address, handler_cls)


MAX_UNIX_LINE_BYTES = 1_048_576


class _UnixProxyHandler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        raw = self.rfile.readline(MAX_UNIX_LINE_BYTES + 1)
        if not raw:
            return
        if len(raw) > MAX_UNIX_LINE_BYTES:
            reply = asdict(
                InterceptionResponse(
                    allowed=False,
                    status="error",
                    reason=f"request exceeds {MAX_UNIX_LINE_BYTES} byte limit",
                )
            )
        else:
            try:
                body = json.loads(raw.decode("utf-8"))
                req = InterceptionRequest(
                    session_id=str(body["session_id"]),
                    turn_index=int(body["turn_index"]),
                    kind=str(body["kind"]),
                    endpoint=str(body["endpoint"]),
                    payload=dict(body.get("payload", {})),
                )
                resp = self.server.proxy.handle(req)  # type: ignore[attr-defined]
                reply = asdict(resp)
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                reply = asdict(
                    InterceptionResponse(
                        allowed=False,
                        status="error",
                        reason=f"malformed request: {exc}",
                    )
                )
            except Exception as exc:  # noqa: BLE001
                reply = asdict(
                    InterceptionResponse(
                        allowed=False,
                        status="error",
                        reason=f"upstream error: {exc}",
                    )
                )
        self.wfile.write((json.dumps(reply, sort_keys=True) + "\n").encode("utf-8"))
        self.wfile.flush()


def send_unix_request(
    socket_path: str | Path,
    request: InterceptionRequest,
    *,
    timeout: float = 5.0,
) -> InterceptionResponse:
    """Client helper used inside a sandbox to call the host interception proxy."""
    wire = json.dumps(asdict(request), sort_keys=True).encode("utf-8") + b"\n"
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout)
        sock.connect(str(socket_path))
        sock.sendall(wire)
        chunks: list[bytes] = []
        while True:
            data = sock.recv(65536)
            if not data:
                break
            chunks.append(data)
            if b"\n" in data:
                break
    parsed = json.loads(b"".join(chunks).decode("utf-8"))
    return InterceptionResponse(
        allowed=bool(parsed["allowed"]),
        status=str(parsed["status"]),
        output=dict(parsed.get("output", {})),
        reason=str(parsed.get("reason", "")),
        latency_ms=float(parsed.get("latency_ms", 0.0)),
    )


class _ThreadedOpenAIHttpServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_cls: type[BaseHTTPRequestHandler],
        *,
        proxy: HostInterceptionProxy,
        upstream_base_url: str,
        trace_out: Path | None,
        routes: dict[str, str] | None = None,
        route_upstreams: dict[str, UpstreamHandler] | None = None,
        api_key: str | None = None,
    ) -> None:
        self.proxy = proxy
        self.upstream_base_url = upstream_base_url
        self.trace_out = trace_out
        self.routes: dict[str, str] = dict(routes or {})
        self.route_upstreams: dict[str, UpstreamHandler] = dict(route_upstreams or {})
        self.api_key = api_key
        self.trace_lock = threading.Lock()
        super().__init__(server_address, handler_cls)


class _ThreadedOpenAIUnixHttpServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True

    def __init__(
        self,
        server_address: str,
        handler_cls: type[BaseHTTPRequestHandler],
        *,
        proxy: HostInterceptionProxy,
        upstream_base_url: str,
        trace_out: Path | None,
        routes: dict[str, str] | None = None,
        route_upstreams: dict[str, UpstreamHandler] | None = None,
        api_key: str | None = None,
    ) -> None:
        self.proxy = proxy
        self.upstream_base_url = upstream_base_url
        self.trace_out = trace_out
        self.routes: dict[str, str] = dict(routes or {})
        self.route_upstreams: dict[str, UpstreamHandler] = dict(route_upstreams or {})
        self.api_key = api_key
        self.trace_lock = threading.Lock()
        super().__init__(server_address, handler_cls)


class _OpenAIHttpHandler(BaseHTTPRequestHandler):
    server: _ThreadedOpenAIHttpServer | _ThreadedOpenAIUnixHttpServer

    def address_string(self) -> str:
        if isinstance(self.client_address, tuple) and self.client_address:
            return str(self.client_address[0])
        return "unix-socket"

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return  # Keep proxy output clean; traces live in HostInterceptionProxy.traces.

    def _write_json(self, code: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, sort_keys=True).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _resolve_route(
        self, raw_path: str
    ) -> tuple[str, str, UpstreamHandler | None] | None:
        """Resolve default or ``/u/<route>/...`` OpenAI HTTP paths."""
        path = raw_path.split("?", 1)[0]
        if path in {"/v1/chat/completions", "/chat/completions"}:
            return ("chat_completions", self.server.upstream_base_url, None)
        if path in {"/v1/models", "/models"}:
            return ("models", self.server.upstream_base_url, None)
        if path.startswith("/u/"):
            rest = path[3:]
            route_name, sep, tail = rest.partition("/")
            if not sep or route_name not in self.server.routes:
                return None
            subpath = "/" + tail
            target_url = self.server.routes[route_name]
            target_upstream = self.server.route_upstreams.get(route_name)
            if subpath in {"/v1/chat/completions", "/chat/completions"}:
                return ("chat_completions", target_url, target_upstream)
            if subpath in {"/v1/models", "/models"}:
                return ("models", target_url, target_upstream)
        return None

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path in {"/health", "/v1/health"}:
            self._write_json(200, {"status": "ok", "traces": len(self.server.proxy.traces)})
            return
        resolved = self._resolve_route(self.path)
        if resolved is not None and resolved[0] == "models":
            _, target_endpoint, _ = resolved
            try:
                self.server.proxy.profile.validate_endpoint(target_endpoint)
            except PermissionError as exc:
                self._write_json(403, {"error": {"message": str(exc), "type": "blocked_egress"}})
                return
            try:
                payload = _fetch_openai_models(target_endpoint, api_key=self.server.api_key)
            except Exception as exc:  # noqa: BLE001
                self._write_json(
                    502,
                    {"error": {"message": f"upstream error: {exc}", "type": "upstream_error"}},
                )
                return
            self._write_json(200, payload)
            return
        self._write_json(404, {"error": {"message": f"Unknown path: {self.path}"}})

    def do_POST(self) -> None:  # noqa: N802
        resolved = self._resolve_route(self.path)
        if resolved is None or resolved[0] != "chat_completions":
            self._write_json(404, {"error": {"message": f"Unsupported path: {self.path}"}})
            return
        _, target_endpoint, route_upstream = resolved
        raw_len = self.headers.get("Content-Length", "0")
        try:
            length = int(raw_len)
        except ValueError:
            self._write_json(400, {"error": {"message": f"Invalid Content-Length: {raw_len!r}"}})
            return
        if length < 0:
            self._write_json(400, {"error": {"message": f"Negative Content-Length: {length}"}})
            return
        if length > MAX_UNIX_LINE_BYTES:
            self._write_json(
                413,
                {"error": {"message": f"Request exceeds {MAX_UNIX_LINE_BYTES} byte limit"}},
            )
            return
        raw = self.rfile.read(length)
        try:
            body = json.loads(raw.decode("utf-8"))
            if not isinstance(body, dict):
                raise ValueError("JSON body must be an object")
        except (ValueError, json.JSONDecodeError) as exc:
            self._write_json(400, {"error": {"message": f"Invalid JSON: {exc}"}})
            return

        session_id = str(self.headers.get("X-Session-Id", "http-session"))
        try:
            turn_index = int(self.headers.get("X-Turn-Index", "0"))
        except ValueError:
            turn_index = 0

        req = InterceptionRequest(
            session_id=session_id,
            turn_index=turn_index,
            kind="model_call",
            endpoint=target_endpoint,
            payload=body,
        )
        resp, trace = self.server.proxy.handle_with_trace(
            req, upstream_override=route_upstream
        )

        if self.server.trace_out is not None:
            record_line = json.dumps(trace.to_dict(), sort_keys=True) + "\n"
            with self.server.trace_lock:
                self.server.trace_out.parent.mkdir(parents=True, exist_ok=True)
                if self.server.proxy.profile.dataset_tier is DatasetTier.CREDENTIALED:
                    from mcharness.provenance import open_private_text_file

                    with open_private_text_file(self.server.trace_out, append=True) as fh:
                        fh.write(record_line)
                else:
                    with self.server.trace_out.open("a", encoding="utf-8") as fh:
                        fh.write(record_line)

        if resp.status == "error":
            self._write_json(
                502,
                {"error": {"message": resp.reason, "type": resp.status}},
            )
            return

        if not resp.allowed:
            self._write_json(
                403,
                {"error": {"message": resp.reason, "type": resp.status}},
            )
            return

        raw_openai = resp.output.get("raw_response")
        if isinstance(raw_openai, dict):
            payload = {
                k: v for k, v in raw_openai.items() if k not in {"shadow_flags", "routed_experts"}
            }
        else:
            payload = {
                "id": f"chatcmpl-{session_id}-{turn_index}",
                "object": "chat.completion",
                "model": str(body.get("model", "mcharness-mock")),
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": str(resp.output.get("text", "")),
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            }
        self._write_json(200, payload)


def _splice_sockets(src: socket.socket, dst: socket.socket) -> None:
    try:
        while True:
            chunk = src.recv(65536)
            if not chunk:
                break
            dst.sendall(chunk)
    except OSError:
        pass
    finally:
        try:
            dst.shutdown(socket.SHUT_WR)
        except OSError:
            pass


class _TcpToUnixHandler(socketserver.BaseRequestHandler):
    server: _TcpToUnixBridgeServer

    def handle(self) -> None:
        client_sock: socket.socket = self.request
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as unix_sock:
            unix_sock.connect(str(self.server.unix_socket_path))
            t = threading.Thread(
                target=_splice_sockets, args=(client_sock, unix_sock), daemon=True
            )
            t.start()
            _splice_sockets(unix_sock, client_sock)
            t.join(timeout=2.0)


class _TcpToUnixBridgeServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, addr: tuple[str, int], unix_socket_path: Path) -> None:
        self.unix_socket_path = unix_socket_path
        super().__init__(addr, _TcpToUnixHandler)


class LocalHttpToUnixBridge:
    """In-sandbox loopback TCP -> mounted Unix socket forwarder for ``--network=none``."""

    def __init__(
        self, unix_socket_path: str | Path, host: str = "127.0.0.1", port: int = 0
    ) -> None:
        if host not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError(f"Bridge must bind loopback only, got {host!r}")
        self.unix_socket_path = Path(unix_socket_path)
        self.host = host
        self.port = port
        self._server: _TcpToUnixBridgeServer | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> tuple[str, int]:
        server = _TcpToUnixBridgeServer((self.host, self.port), self.unix_socket_path)
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )
        thread.start()
        self._server = server
        self._thread = thread
        h, p = server.server_address[:2]
        return str(h), int(p)

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def __enter__(self) -> LocalHttpToUnixBridge:
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()


if __name__ == "__main__":  # pragma: no cover
    import argparse

    p = argparse.ArgumentParser(description="In-sandbox loopback TCP -> Unix socket bridge.")
    p.add_argument("--bridge-socket", required=True)
    p.add_argument("--port", type=int, default=18080)
    ns = p.parse_args()
    with LocalHttpToUnixBridge(ns.bridge_socket, port=ns.port) as bridge:
        bridge.start()
        try:
            while True:
                time.sleep(1.0)
        except KeyboardInterrupt:
            pass

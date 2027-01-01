"""Native Anthropic Messages wire helpers (no SDK/runtime dependency).

The host buffers a bounded complete SSE response before releasing it so the
same interception, trace and cache policy applies to streaming and JSON calls.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

DEFAULT_VERSION = "2023-06-01"
_SSE_EVENTS = frozenset(
    {
        "message_start",
        "content_block_start",
        "content_block_delta",
        "content_block_stop",
        "message_delta",
        "message_stop",
        "ping",
    }
)


def reported_tokens(usage: Any, field: str) -> int | None:
    """Return a provider-reported count, never confuse it with captured token IDs."""
    value = usage.get(field) if isinstance(usage, Mapping) else None
    return value if type(value) is int and value >= 0 else None


def message_output(message: Any) -> dict[str, Any]:
    if not isinstance(message, dict) or message.get("type") != "message":
        raise ValueError("Expected an Anthropic message object")
    blocks = message.get("content")
    if not isinstance(blocks, list) or any(not isinstance(b, dict) for b in blocks):
        raise ValueError("Expected Anthropic content blocks")
    text = []
    for block in blocks:
        for key in ("text", "thinking", "name", "input"):
            if key in block:
                value = block[key]
                text.append(value if isinstance(value, str) else json.dumps(value))
    usage = message.get("usage")
    return {
        "text": "\n".join(text),
        "reported_input_tokens": reported_tokens(usage, "input_tokens"),
        "reported_output_tokens": reported_tokens(usage, "output_tokens"),
        "raw_response": message,
    }


def parse_stream(raw: bytes) -> dict[str, Any]:
    """Validate a complete event stream; errors/truncation must never be cached as success."""
    events: list[dict[str, Any]] = []
    message: dict[str, Any] | None = None
    usage: dict[str, Any] = {}
    text: list[str] = []
    stopped = False
    open_blocks: set[int] = set()
    seen_blocks: set[int] = set()
    event_name: str | None = None
    data: list[str] = []
    # A blank line terminates an SSE event. Unknown fields/comments are ignored
    # according to SSE framing; do not forward unparsed raw bytes.
    normalized = raw.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
    if not normalized.endswith("\n\n"):
        raise ValueError("Incomplete Anthropic SSE framing")
    for line in normalized.split("\n"):
        if line.startswith("event:"):
            event_name = line[6:].strip()
        elif line.startswith("data:"):
            data.append(line[5:].lstrip(" "))
        elif not line:
            if not data:
                event_name = None
                continue
            event = json.loads("\n".join(data))
            data = []
            if (
                not isinstance(event, dict)
                or not event_name
                or re.fullmatch(r"[a-zA-Z0-9_-]+", event_name) is None
                or event.get("type") != event_name
            ):
                raise ValueError("Invalid Anthropic SSE event")
            if event_name == "error" or stopped:
                raise ValueError("Anthropic SSE error or event after message_stop")
            if event_name not in _SSE_EVENTS:
                raise ValueError(f"Unsupported Anthropic SSE event: {event_name}")
            if event_name == "message_start":
                if message is not None:
                    raise ValueError("Duplicate Anthropic message_start")
                message = event.get("message")
                result = message_output(message)
                if result["text"]:
                    text.extend((result["text"], "\n"))
                if isinstance(message.get("usage"), dict):
                    usage.update(message["usage"])
            elif message is None and event_name != "ping":
                raise ValueError("Anthropic SSE event before message_start")
            elif event_name in {"content_block_start", "content_block_delta", "content_block_stop"}:
                index = event.get("index")
                if type(index) is not int or index < 0:
                    raise ValueError("Invalid Anthropic SSE block index")
                if event_name == "content_block_start":
                    if index in seen_blocks:
                        raise ValueError("Duplicate Anthropic SSE block")
                    seen_blocks.add(index)
                    open_blocks.add(index)
                elif index not in open_blocks:
                    raise ValueError("Anthropic SSE content event without open block")
                if event_name == "content_block_stop":
                    open_blocks.remove(index)
                    text.append("\n")
                    events.append(event)
                    event_name = None
                    continue
                block = event.get(
                    "content_block" if event_name == "content_block_start" else "delta"
                )
                if not isinstance(block, dict):
                    raise ValueError("Invalid Anthropic SSE content block")
                for key in ("text", "thinking", "name", "input", "partial_json"):
                    if key in block:
                        value = block[key]
                        text.append(value if isinstance(value, str) else json.dumps(value))
            elif event_name == "message_delta":
                if isinstance(event.get("usage"), dict):
                    usage.update({k: v for k, v in event["usage"].items() if v is not None})
            elif event_name == "message_stop":
                if open_blocks:
                    raise ValueError("Anthropic SSE ended with unclosed content blocks")
                stopped = True
            events.append(event)
            event_name = None
    if message is None or not stopped:
        raise ValueError("Incomplete Anthropic SSE response")
    if text and text[-1] == "\n":
        text.pop()  # drop only the final synthetic block separator
    return {
        # Join chunks without inserted whitespace: a policy keyword can span deltas.
        "text": "".join(text),
        "reported_input_tokens": reported_tokens(usage, "input_tokens"),
        "reported_output_tokens": reported_tokens(usage, "output_tokens"),
        "raw_sse": events,
    }


def encode_stream(events: list[dict[str, Any]]) -> bytes:
    return "".join(
        f"event: {event['type']}\ndata: {json.dumps(event, ensure_ascii=True)}\n\n"
        for event in events
    ).encode("utf-8")

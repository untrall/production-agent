"""Optional Langfuse exporter: JSONL events in, Langfuse trace out.

JSONL (trace.py) is the always-on local sink. When LANGFUSE_PUBLIC_KEY and
LANGFUSE_SECRET_KEY are set, the same events are *also* shipped to Langfuse
(Cloud or self-hosted) over its OpenTelemetry endpoint
(``POST {host}/api/public/otel/v1/traces``, OTLP/HTTP JSON, basic auth,
``x-langfuse-ingestion-version: 4``), so a run can be inspected in the
Langfuse UI: one agent run = one trace (root ``agent`` observation), model
calls = ``generation`` observations (model, input/output, token usage,
cost), tool calls = ``tool`` observations (args, result, status — denials
included), approvals/guardrails/compactions = ``event``/``guardrail``
observations.

Note: Langfuse removed the legacy ``/api/public/ingestion`` batch API from
Cloud on 2026-11-16; OTLP is the current write path (verified against
Langfuse Cloud v4.107, 2026-12-30).

Design choices, deliberately boring:

- **Stdlib HTTP, no SDK dependency.** The exporter builds standard OTLP
  JSON itself; pulling in the Langfuse SDK + OpenTelemetry stack to send
  one batch per run is weight this repo doesn't need. The event→span
  mapping below is the part that matters and is identical either way —
  the same payload would go through an OTel Collector unchanged.
- **Batch at run_end, never block the loop.** Events buffer in memory and
  flush once when the run finishes. Observability must not add latency to
  every model/tool call, and a Langfuse outage must never break the agent:
  export errors are captured in ``last_error``, not raised.
- **Keys from the environment only.** Absent keys = exporter disabled,
  runs and tests behave exactly as before.
"""

from __future__ import annotations

import base64
import json
import os
import urllib.error
import urllib.request
import uuid
from typing import Any, Protocol

DEFAULT_HOST = "https://cloud.langfuse.com"


def _nanos(ts: float) -> str:
    return str(int(ts * 1_000_000_000))


def _attr(key: str, value: Any) -> dict[str, Any]:
    if isinstance(value, bool):
        encoded: dict[str, Any] = {"boolValue": value}
    elif isinstance(value, int):
        encoded = {"intValue": str(value)}
    elif isinstance(value, float):
        encoded = {"doubleValue": value}
    elif isinstance(value, (list, tuple)):
        encoded = {"arrayValue": {"values": [_attr("", v)["value"] for v in value]}}
    else:
        encoded = {"stringValue": value if isinstance(value, str) else json.dumps(value)}
    return {"key": key, "value": encoded}


def _attrs(pairs: dict[str, Any]) -> list[dict[str, Any]]:
    return [_attr(k, v) for k, v in pairs.items() if v is not None]


class OtlpClient(Protocol):
    """Anything that can accept one OTLP/HTTP JSON traces payload."""

    def send_spans(self, payload: dict[str, Any]) -> None: ...


class HttpLangfuseClient:
    """POSTs OTLP JSON to {host}/api/public/otel/v1/traces with basic auth."""

    def __init__(self, public_key: str, secret_key: str, host: str = DEFAULT_HOST,
                 timeout: float = 15.0) -> None:
        self.host = host.rstrip("/")
        self.timeout = timeout
        token = base64.b64encode(f"{public_key}:{secret_key}".encode()).decode()
        self._auth = f"Basic {token}"

    def send_spans(self, payload: dict[str, Any]) -> None:
        req = urllib.request.Request(
            f"{self.host}/api/public/otel/v1/traces",
            data=json.dumps(payload).encode(),
            headers={
                "Content-Type": "application/json",
                "Authorization": self._auth,
                "x-langfuse-ingestion-version": "4",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                resp.read()
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")[:300]
            raise RuntimeError(f"Langfuse OTLP HTTP {exc.code}: {body}") from exc


class LangfuseExporter:
    """Buffers trace events for one run and flushes them as one trace.

    Attach to a TraceRecorder (``exporters=[exporter]``); it receives every
    event the recorder emits. ``last_trace_id`` is set after a successful
    flush so callers can link straight to the trace in the UI.
    """

    def __init__(self, client: OtlpClient, trace_name: str = "agent_run") -> None:
        self.client = client
        self.trace_name = trace_name
        self._events: list[dict[str, Any]] = []
        self.last_trace_id: str | None = None
        self.last_error: str | None = None

    # ------------------------------------------------------------- intake

    def on_event(self, event: dict[str, Any]) -> None:
        self._events.append(event)
        if event.get("kind") == "run_end":
            self.flush()

    def flush(self) -> bool:
        """Send buffered events as one trace. Never raises."""
        if not self._events:
            return False
        events, self._events = self._events, []
        try:
            payload, trace_id = self._build_payload(events)
            self.client.send_spans(payload)
        except Exception as exc:  # observability must not break the run
            self.last_error = f"{type(exc).__name__}: {exc}"
            return False
        self.last_trace_id = trace_id
        self.last_error = None
        return True

    # ------------------------------------------------------------ mapping

    def _build_payload(self, events: list[dict[str, Any]]) -> tuple[dict[str, Any], str]:
        trace_id = uuid.uuid4().hex  # 32 hex chars, as OTLP requires
        root_id = uuid.uuid4().hex[:16]
        start = next((e for e in events if e["kind"] == "run_start"), events[0])
        end = next((e for e in reversed(events) if e["kind"] == "run_end"), events[-1])

        # Langfuse v4 queries observations directly, so trace-level
        # attributes are copied onto every span, not just the root.
        trace_attrs = {
            "langfuse.trace.name": self.trace_name,
            "langfuse.session.id": start.get("session"),
            "langfuse.trace.tags": ["prod-agent"],
            "langfuse.trace.metadata.status": end.get("status"),
            "langfuse.trace.metadata.turns": end.get("turns"),
            "langfuse.trace.metadata.total_tokens": end.get("total_tokens"),
            "langfuse.trace.metadata.total_cost_usd": end.get("total_cost_usd"),
            "langfuse.trace.metadata.mode": start.get("mode"),
            "langfuse.trace.metadata.model": start.get("model"),
        }

        def span(name: str, start_ts: float, end_ts: float,
                 attrs: dict[str, Any], parent: str | None = root_id,
                 status_code: int = 1, status_msg: str | None = None) -> dict[str, Any]:
            return {
                "traceId": trace_id,
                "spanId": uuid.uuid4().hex[:16],
                **({"parentSpanId": parent} if parent else {}),
                "name": name,
                "kind": 1,  # INTERNAL
                "startTimeUnixNano": _nanos(start_ts),
                "endTimeUnixNano": _nanos(max(end_ts, start_ts)),
                "attributes": _attrs({**trace_attrs, **attrs}),
                "status": {"code": status_code,
                           **({"message": status_msg} if status_msg else {})},
            }

        root = span(
            self.trace_name, start["ts"], end["ts"],
            {
                "langfuse.observation.type": "agent",
                "langfuse.observation.input": start.get("user_text"),
                "langfuse.observation.output": end.get("output"),
            },
            parent=None,
        )
        root["spanId"] = root_id
        spans = [root]

        pending_tool: dict[str, Any] | None = None
        for e in events:
            kind = e["kind"]
            if kind == "model_call":
                usage = {
                    "input": e.get("prompt_tokens") or 0,
                    "output": e.get("completion_tokens") or 0,
                }
                usage["total"] = usage["input"] + usage["output"]
                spans.append(span(
                    "model_call", e["ts"], e["ts"] + (e.get("latency_ms") or 0) / 1000,
                    {
                        "langfuse.observation.type": "generation",
                        "langfuse.observation.model.name": e.get("model"),
                        "langfuse.observation.input": e.get("input"),
                        "langfuse.observation.output": json.dumps(e.get("output")),
                        "langfuse.observation.usage_details": json.dumps(usage),
                        "langfuse.observation.cost_details":
                            json.dumps({"total": e.get("cost_usd") or 0}),
                        "langfuse.observation.metadata.latency_ms": e.get("latency_ms"),
                    },
                ))
            elif kind == "tool_call":
                pending_tool = e
            elif kind == "tool_result":
                status = e.get("status")
                level = {"ok": "DEFAULT", "denied": "WARNING"}.get(status, "ERROR")
                spans.append(span(
                    f"tool:{e.get('tool')}",
                    pending_tool["ts"] if pending_tool else e["ts"], e["ts"],
                    {
                        "langfuse.observation.type": "tool",
                        "langfuse.observation.input":
                            pending_tool.get("args") if pending_tool else None,
                        "langfuse.observation.output": e.get("content"),
                        "langfuse.observation.level": level,
                        "langfuse.observation.status_message":
                            None if status == "ok" else status,
                        "langfuse.observation.metadata.tool": e.get("tool"),
                        "langfuse.observation.metadata.status": status,
                    },
                    status_code=1 if status == "ok" else 2,
                    status_msg=None if status == "ok" else status,
                ))
                pending_tool = None
            elif kind in ("approval", "guardrail", "compaction"):
                name = {
                    "approval": f"approval:{e.get('tool')}",
                    "guardrail": f"guardrail:{e.get('check')}",
                    "compaction": "compaction",
                }[kind]
                denied = kind == "approval" and not e.get("approved", True)
                meta = {f"langfuse.observation.metadata.{k}": v
                        for k, v in e.items() if k not in ("ts", "session", "kind")}
                spans.append(span(
                    name, e["ts"], e["ts"],
                    {
                        "langfuse.observation.type":
                            "guardrail" if kind == "guardrail" else "event",
                        "langfuse.observation.level":
                            "WARNING" if denied or kind == "guardrail" else "DEFAULT",
                        **meta,
                    },
                ))

        payload = {
            "resourceSpans": [{
                "resource": {"attributes": _attrs({"service.name": "prod-agent"})},
                "scopeSpans": [{
                    "scope": {"name": "prod-agent", "version": "0.1.0"},
                    "spans": spans,
                }],
            }]
        }
        return payload, trace_id


def exporter_from_env() -> LangfuseExporter | None:
    """Build an exporter iff both keys are in the environment.

    Host: LANGFUSE_HOST (or LANGFUSE_BASE_URL), default Langfuse Cloud.
    Returns None when unconfigured — callers treat that as 'JSONL only'.
    """
    public = os.environ.get("LANGFUSE_PUBLIC_KEY")
    secret = os.environ.get("LANGFUSE_SECRET_KEY")
    if not public or not secret:
        return None
    host = (os.environ.get("LANGFUSE_HOST")
            or os.environ.get("LANGFUSE_BASE_URL")
            or DEFAULT_HOST)
    return LangfuseExporter(HttpLangfuseClient(public, secret, host))

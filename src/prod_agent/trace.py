"""Observability: structured trace events, one JSON object per line.

Every model call, tool call, approval, denial, guardrail hit, and compaction
is an event with a timestamp, session id, and accounting fields. JSONL is the
lowest-common-denominator format: grep-able today, and in production the same
events map 1:1 onto OpenTelemetry spans exported to Langfuse/Jaeger (see
docs/DESIGN.md). The rule that matters: if it isn't in the trace, it didn't
happen — debugging an agent without a trace is guessing.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any


class TraceRecorder:
    """Append-only JSONL sink, plus optional fan-out to exporters.

    Exporters (e.g. langfuse_export.LangfuseExporter) receive every event
    via ``on_event``; JSONL stays the always-on local record regardless of
    whether any exporter is configured or reachable.
    """

    def __init__(self, path: str | Path | None, session_id: str,
                 exporters: list[Any] | None = None) -> None:
        self.path = Path(path) if path else None
        self.session_id = session_id
        self.exporters = exporters or []
        self.events: list[dict[str, Any]] = []
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def emit(self, kind: str, **fields: Any) -> dict[str, Any]:
        event = {
            "ts": round(time.time(), 3),
            "session": self.session_id,
            "kind": kind,
            **fields,
        }
        self.events.append(event)
        if self.path:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(event, ensure_ascii=False) + "\n")
        for exporter in self.exporters:
            exporter.on_event(event)
        return event

    def kinds(self) -> list[str]:
        return [e["kind"] for e in self.events]


def load_trace(path: str | Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def format_trace(events: list[dict[str, Any]]) -> str:
    """Render events as an indented tree a human can scan in a terminal."""
    lines: list[str] = []
    for e in events:
        kind = e["kind"]
        if kind == "model_call":
            lines.append(
                f"model_call  {e.get('model')}  "
                f"in={e.get('prompt_tokens')} out={e.get('completion_tokens')} "
                f"cost=${e.get('cost_usd', 0):.6f}  {e.get('latency_ms', 0):.0f}ms"
            )
        elif kind == "tool_call":
            lines.append(f"  tool_call   {e.get('tool')}({ _short(e.get('args')) })")
        elif kind == "tool_result":
            lines.append(
                f"  tool_result {e.get('tool')} status={e.get('status')} "
                f"{_short(e.get('content'))}"
            )
        elif kind == "approval":
            lines.append(
                f"  approval    {e.get('tool')} -> "
                f"{'approved' if e.get('approved') else 'DENIED'}"
                + (f" ({e['reason']})" if e.get("reason") else "")
            )
        elif kind == "guardrail":
            lines.append(f"  guardrail   {e.get('check')} hit: {e.get('detail')}")
        elif kind == "compaction":
            lines.append(
                f"compaction  {e.get('before_tokens')} -> {e.get('after_tokens')} "
                f"tokens via {e.get('method')}"
            )
        elif kind == "run_start":
            lines.append(f"run_start   {_short(e.get('user_text'))}")
        elif kind == "run_end":
            lines.append(
                f"run_end     status={e.get('status')} turns={e.get('turns')} "
                f"tokens={e.get('total_tokens')} cost=${e.get('total_cost_usd', 0):.6f}"
            )
        else:
            lines.append(f"{kind}  {_short({k: v for k, v in e.items() if k not in ('ts', 'session', 'kind')})}")
    return "\n".join(lines)


def _short(value: Any, limit: int = 90) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    text = text.replace("\n", " ")
    return text if len(text) <= limit else text[: limit - 1] + "…"

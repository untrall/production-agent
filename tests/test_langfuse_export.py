"""Langfuse exporter mapping, with a fake OTLP client (no network)."""

import json

from prod_agent.harness import Agent, AgentConfig
from prod_agent.langfuse_export import LangfuseExporter, exporter_from_env
from prod_agent.model import ScriptedModel
from prod_agent.tools import builtin_tools
from prod_agent.trace import TraceRecorder


class FakeClient:
    def __init__(self):
        self.payloads = []

    def send_spans(self, payload):
        self.payloads.append(payload)


class BrokenClient:
    def send_spans(self, payload):
        raise RuntimeError("langfuse is down")


def _run(tmp_path, client):
    exporter = LangfuseExporter(client)
    trace = TraceRecorder(None, "s-langfuse", exporters=[exporter])
    (tmp_path / "notes.txt").write_text("hello langfuse", encoding="utf-8")
    agent = Agent(
        model=ScriptedModel([
            {"tool": "read_file", "args": {"path": "notes.txt"}},
            {"tool": "run_shell", "args": {"command": "rm -rf /"}},
            {"tool": "write_file", "args": {"path": "out.txt", "content": "x"}},
            {"text": "done"},
        ]),
        tools=builtin_tools(tmp_path),
        config=AgentConfig(mode="confirm"),
        approve=lambda name, args: (False, "not today"),
        trace=trace,
        session_id="s-langfuse",
    )
    result = agent.send("read notes, clean up, write out")
    return result, exporter


def _spans(payload):
    return payload["resourceSpans"][0]["scopeSpans"][0]["spans"]


def _attrs(span):
    out = {}
    for a in span["attributes"]:
        (kind, value), = a["value"].items()
        out[a["key"]] = value
    return out


def test_exporter_maps_run_to_otlp_spans(tmp_path):
    client = FakeClient()
    result, exporter = _run(tmp_path, client)
    assert result.status == "ok"
    assert exporter.last_error is None
    assert exporter.last_trace_id and len(exporter.last_trace_id) == 32
    assert len(client.payloads) == 1  # one flush, at run_end

    spans = _spans(client.payloads[0])
    assert all(s["traceId"] == exporter.last_trace_id for s in spans)
    assert all(len(s["spanId"]) == 16 for s in spans)
    by_name = {}
    for s in spans:
        by_name.setdefault(s["name"], []).append(s)

    (root,) = by_name["agent_run"]
    root_attrs = _attrs(root)
    assert "parentSpanId" not in root
    assert root_attrs["langfuse.observation.type"] == "agent"
    assert root_attrs["langfuse.observation.input"] == "read notes, clean up, write out"
    assert root_attrs["langfuse.observation.output"] == "done"
    assert root_attrs["langfuse.session.id"] == "s-langfuse"
    assert root_attrs["langfuse.trace.metadata.status"] == "ok"

    generations = by_name["model_call"]
    assert len(generations) == 4
    gen_attrs = _attrs(generations[0])
    assert generations[0]["parentSpanId"] == root["spanId"]
    assert gen_attrs["langfuse.observation.type"] == "generation"
    assert gen_attrs["langfuse.observation.model.name"] == "scripted"
    usage = json.loads(gen_attrs["langfuse.observation.usage_details"])
    assert usage["total"] == usage["input"] + usage["output"] > 0
    # Trace-level attributes are copied onto every span (Langfuse v4).
    assert gen_attrs["langfuse.trace.name"] == "agent_run"

    read_attrs = _attrs(by_name["tool:read_file"][0])
    assert read_attrs["langfuse.observation.type"] == "tool"
    assert read_attrs["langfuse.observation.level"] == "DEFAULT"
    # Guardrail denial and approval denial both land as WARNING tool spans.
    shell_attrs = _attrs(by_name["tool:run_shell"][0])
    assert shell_attrs["langfuse.observation.level"] == "WARNING"
    assert shell_attrs["langfuse.observation.metadata.status"] == "denied"
    write_attrs = _attrs(by_name["tool:write_file"][0])
    assert write_attrs["langfuse.observation.level"] == "WARNING"
    assert "not today" in write_attrs["langfuse.observation.output"]

    assert "guardrail:deny_rules" in by_name
    assert _attrs(by_name["guardrail:deny_rules"][0])[
        "langfuse.observation.type"] == "guardrail"
    assert "approval:write_file" in by_name


def test_exporter_failure_never_breaks_the_run(tmp_path):
    result, exporter = _run(tmp_path, BrokenClient())
    assert result.status == "ok"
    assert result.text == "done"
    assert exporter.last_trace_id is None
    assert "langfuse is down" in exporter.last_error


def test_exporter_from_env_requires_both_keys(monkeypatch):
    for var in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY",
                "LANGFUSE_HOST", "LANGFUSE_BASE_URL"):
        monkeypatch.delenv(var, raising=False)
    assert exporter_from_env() is None
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-test")
    assert exporter_from_env() is None  # secret missing: still disabled
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-test")
    monkeypatch.setenv("LANGFUSE_HOST", "https://us.cloud.langfuse.com")
    exporter = exporter_from_env()
    assert exporter is not None
    assert exporter.client.host == "https://us.cloud.langfuse.com"

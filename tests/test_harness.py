import json

from prod_agent.harness import Agent, AgentConfig
from prod_agent.model import ScriptedModel
from prod_agent.tools import builtin_tools
from prod_agent.trace import TraceRecorder


def make_agent(tmp_path, steps, **kwargs):
    trace = TraceRecorder(None, "test")
    agent = Agent(
        model=ScriptedModel(steps),
        tools=builtin_tools(tmp_path, ask_user_fn=lambda q: "blue"),
        trace=trace,
        **kwargs,
    )
    return agent, trace


def statuses(trace):
    return [(e["tool"], e["status"]) for e in trace.events if e["kind"] == "tool_result"]


def test_plain_answer(tmp_path):
    agent, _ = make_agent(tmp_path, [{"text": "hello"}])
    result = agent.send("hi")
    assert result.status == "ok" and result.text == "hello" and result.turns == 1


def test_tool_round_trip(tmp_path):
    (tmp_path / "a.txt").write_text("contents-123", encoding="utf-8")
    agent, trace = make_agent(tmp_path, [
        {"tool": "read_file", "args": {"path": "a.txt"}},
        {"text": "it says contents-123"},
    ], config=AgentConfig(mode="auto"))
    result = agent.send("read a.txt")
    assert result.status == "ok"
    assert ("read_file", "ok") in statuses(trace)
    # tool result reached the model on the second call
    second_call = agent.model.calls[1]
    assert any(m.get("role") == "tool" and "contents-123" in m["content"] for m in second_call)


def test_tool_error_is_data_not_crash(tmp_path):
    agent, trace = make_agent(tmp_path, [
        {"tool": "read_file", "args": {"path": "missing.txt"}},
        {"text": "that file does not exist"},
    ], config=AgentConfig(mode="auto"))
    result = agent.send("read missing.txt")
    assert result.status == "ok"
    assert ("read_file", "tool_error") in statuses(trace)


def test_malformed_stops_after_three(tmp_path):
    steps = [{"tool": "nope", "args": {}}] * 3
    agent, _ = make_agent(tmp_path, steps, config=AgentConfig(mode="auto"))
    result = agent.send("go")
    assert result.status == "malformed" and result.turns == 3


def test_bad_json_args_count_as_malformed(tmp_path):
    raw = {
        "role": "assistant",
        "content": None,
        "tool_calls": [{
            "id": "c1", "type": "function",
            "function": {"name": "read_file", "arguments": "{not json"},
        }],
    }
    agent, trace = make_agent(tmp_path, [{"raw": raw}, {"text": "recovered"}],
                              config=AgentConfig(mode="auto"))
    result = agent.send("go")
    assert result.status == "ok"
    assert ("read_file", "invalid_args") in statuses(trace)


def test_max_turns_budget(tmp_path):
    steps = [{"tool": "ask_user", "args": {"question": "?"}}] * 5
    agent, _ = make_agent(tmp_path, steps, config=AgentConfig(mode="auto", max_turns=2))
    result = agent.send("loop forever")
    assert result.status == "max_turns" and result.turns == 2


def test_token_budget(tmp_path):
    agent, _ = make_agent(tmp_path, [{"text": "x" * 4000}],
                          config=AgentConfig(mode="auto", token_budget=10))
    result = agent.send("hi")
    assert result.status == "token_budget"


def test_approval_only_for_writes_in_confirm_mode(tmp_path):
    (tmp_path / "a.txt").write_text("data", encoding="utf-8")
    asked = []

    def approve(name, args):
        asked.append(name)
        return True, ""

    agent, _ = make_agent(tmp_path, [
        {"tool": "read_file", "args": {"path": "a.txt"}},
        {"tool": "write_file", "args": {"path": "b.txt", "content": "new"}},
        {"text": "done"},
    ], config=AgentConfig(mode="confirm"), approve=approve)
    result = agent.send("copy a to b")
    assert result.status == "ok"
    assert asked == ["write_file"]  # read never prompts
    assert (tmp_path / "b.txt").read_text() == "new"


def test_auto_mode_never_asks(tmp_path):
    def approve(name, args):  # pragma: no cover - must not be called
        raise AssertionError("approve called in auto mode")

    agent, _ = make_agent(tmp_path, [
        {"tool": "write_file", "args": {"path": "b.txt", "content": "new"}},
        {"text": "done"},
    ], config=AgentConfig(mode="auto"), approve=approve)
    assert agent.send("write").status == "ok"


def test_denial_reason_reaches_model(tmp_path):
    agent, _ = make_agent(tmp_path, [
        {"tool": "write_file", "args": {"path": "b.txt", "content": "new"}},
        {"text": "ok, skipping"},
    ], config=AgentConfig(mode="confirm"),
        approve=lambda name, args: (False, "freeze this week"))
    agent.send("write")
    second_call = agent.model.calls[1]
    tool_msgs = [m["content"] for m in second_call if m.get("role") == "tool"]
    assert any("DENIED by user: freeze this week" in c for c in tool_msgs)
    assert not (tmp_path / "b.txt").exists()


def test_compaction_summarizes_old_turns(tmp_path):
    aux = ScriptedModel([{"text": "summary: user likes tea"}])
    agent, trace = make_agent(
        tmp_path,
        [{"text": "noted"}, {"text": "you like tea"}],
        config=AgentConfig(mode="auto", context_budget=200),
        aux_model=aux,
    )
    agent.messages.append({"role": "user", "content": "I like tea. " * 200})
    agent.messages.append({"role": "assistant", "content": "ok " * 200})
    result = agent.send("what do I like?")
    assert result.status == "ok"
    assert "compaction" in trace.kinds()
    assert any("summary of earlier conversation" in (m.get("content") or "")
               for m in agent.messages)
    # current user message survives compaction verbatim
    assert any(m.get("content") == "what do I like?" for m in agent.messages)


def test_compaction_truncation_fallback_without_aux(tmp_path):
    agent, trace = make_agent(
        tmp_path,
        [{"text": "done"}],
        config=AgentConfig(mode="auto", context_budget=200),
    )
    agent.messages.append({"role": "user", "content": "old " * 300})
    agent.messages.append({"role": "assistant", "content": "reply " * 300})
    assert agent.send("now?").status == "ok"
    compactions = [e for e in trace.events if e["kind"] == "compaction"]
    assert compactions and compactions[0]["method"] == "truncation"


def test_usage_and_cost_accounted(tmp_path):
    agent, trace = make_agent(tmp_path, [{"text": "hello"}])
    result = agent.send("hi")
    assert result.usage.total > 0
    assert result.cost_usd == 0.0  # scripted model is free
    model_calls = [e for e in trace.events if e["kind"] == "model_call"]
    assert model_calls and model_calls[0]["prompt_tokens"] > 0


def test_path_escape_rejected(tmp_path):
    agent, trace = make_agent(tmp_path, [
        {"tool": "read_file", "args": {"path": "../secret.txt"}},
        {"text": "blocked"},
    ], config=AgentConfig(mode="auto"))
    agent.send("read outside")
    assert ("read_file", "tool_error") in statuses(trace)

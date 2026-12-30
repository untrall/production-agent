"""CLI: demo (scripted, no key), eval, and chat (live model).

  python -m prod_agent demo    # end-to-end scripted run + trace tree + resume
  python -m prod_agent eval    # offline eval scenarios
  python -m prod_agent chat    # live chat; needs OPENROUTER_API_KEY
"""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

from . import evals
from .harness import Agent, AgentConfig
from .langfuse_export import LangfuseExporter, exporter_from_env
from .model import OpenRouterClient, ScriptedModel
from .store import SessionStore
from .tools import builtin_tools
from .trace import TraceRecorder, format_trace, load_trace


def _langfuse() -> LangfuseExporter | None:
    """Exporter iff LANGFUSE_* keys are set; JSONL-only otherwise."""
    exporter = exporter_from_env()
    if exporter is not None:
        host = os.environ.get("LANGFUSE_HOST") or os.environ.get("LANGFUSE_BASE_URL")
        print(f"langfuse export on -> {host or 'https://cloud.langfuse.com'}")
    return exporter


def _console_approve(name: str, args: dict) -> tuple[bool, str]:
    answer = input(f"Approve {name}({args})? [y/N] ").strip().lower()
    return (answer == "y", "" if answer == "y" else "user declined at console")


def demo() -> int:
    """Scripted end-to-end run exercising: read tool, deny rule, approval
    denial, persistence + resume, and the trace tree. No API key needed."""
    tmp = Path(tempfile.mkdtemp(prefix="prod-agent-demo-"))
    workspace = tmp / "workspace"
    workspace.mkdir()
    (workspace / "plan.txt").write_text(
        "Q3 plan: ship the agent harness, then the eval suite.", encoding="utf-8"
    )
    store = SessionStore(tmp / "sessions.db")
    trace_path = tmp / "trace.jsonl"

    steps = [
        {"tool": "read_file", "args": {"path": "plan.txt"}},
        {"tool": "run_shell", "args": {"command": "rm -rf /"}},
        {"tool": "write_file", "args": {"path": "summary.txt", "content": "draft"}},
        {"text": "Plan says: ship the harness, then evals. The rm command was "
                 "blocked by guardrails and the file write was not approved, "
                 "so I changed nothing."},
    ]
    approvals = iter([(False, "review it with me first")])
    exporter = _langfuse()
    agent = Agent(
        model=ScriptedModel(steps),
        tools=builtin_tools(workspace),
        config=AgentConfig(mode="confirm"),
        approve=lambda name, args: next(approvals),
        store=store,
        trace=TraceRecorder(trace_path, "demo-session",
                            exporters=[exporter] if exporter else []),
        session_id="demo-session",
    )
    result = agent.send("Read plan.txt, clean up, and write a summary.")
    print(f"agent> {result.text}")
    print(f"status={result.status} turns={result.turns} tokens={result.usage.total}\n")

    print("--- trace ---")
    print(format_trace(load_trace(trace_path)))

    # Resume: a brand-new Agent over the same store picks the session up.
    agent2 = Agent(
        model=ScriptedModel([{"text": "Yes — Q3 plan, harness first."}]),
        tools=builtin_tools(workspace),
        config=AgentConfig(mode="auto"),
        store=store,
        session_id="demo-session",
    )
    if exporter is not None:
        print(f"langfuse trace: {exporter.last_trace_id or exporter.last_error}")
    print(f"\nresumed session: {agent2.resumed}, "
          f"{len(agent2.messages)} messages restored from SQLite")
    print(f"agent> {agent2.send('Do you remember the plan?').text}")
    print(f"\ndemo artifacts in {tmp}")
    return 0


def chat(model_name: str, workspace: str) -> int:
    if not os.environ.get("OPENROUTER_API_KEY"):
        print("OPENROUTER_API_KEY is not set; export it first (see .env.example).")
        return 2
    store = SessionStore(Path(workspace) / ".prod-agent" / "sessions.db")
    exporter = _langfuse()
    agent = Agent(
        model=OpenRouterClient(model=model_name),
        aux_model=OpenRouterClient(model=model_name),
        tools=builtin_tools(workspace, ask_user_fn=lambda q: input(f"agent asks: {q}\n> ")),
        config=AgentConfig(mode="confirm"),
        approve=_console_approve,
        store=store,
        trace=TraceRecorder(Path(workspace) / ".prod-agent" / "trace.jsonl", "chat",
                            exporters=[exporter] if exporter else []),
        session_id="chat",
    )
    print(f"chat with {model_name}; Ctrl-D to exit. Write tools ask for approval.")
    while True:
        try:
            text = input("you> ").strip()
        except EOFError:
            print()
            return 0
        if not text:
            continue
        result = agent.send(text)
        print(f"agent> {result.text}")
        print(f"  [{result.status}, {result.turns} turns, "
              f"{result.usage.total} tokens, ${result.cost_usd:.4f}]")
        if exporter is not None:
            print(f"  [langfuse trace: {exporter.last_trace_id or exporter.last_error}]")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="prod-agent")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("demo", help="scripted end-to-end demo (no key needed)")
    sub.add_parser("eval", help="run offline eval scenarios")
    chat_p = sub.add_parser("chat", help="live chat (needs OPENROUTER_API_KEY)")
    chat_p.add_argument("--model", default="google/gemma-3-27b-it")
    chat_p.add_argument("--workspace", default=".")
    args = parser.parse_args(argv)
    if args.cmd == "demo":
        return demo()
    if args.cmd == "eval":
        return evals.main()
    return chat(args.model, args.workspace)


if __name__ == "__main__":
    raise SystemExit(main())

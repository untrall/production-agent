"""CLI: demo/eval/chat (single-node) + enqueue/worker/result/steer/mcp.

  python -m prod_agent demo    # scripted end-to-end run + trace tree + resume
  python -m prod_agent eval    # offline eval scenarios
  python -m prod_agent chat    # live chat; needs OPENROUTER_API_KEY
  python -m prod_agent enqueue "task" --session s   # async run via queue
  python -m prod_agent worker --once                # execute queued jobs
  python -m prod_agent result <job-id>              # poll a job result
  python -m prod_agent steer --session s "also check X"
  python -m prod_agent mcp                          # MCP server over stdio

Service mode is env-selected: DATABASE_URL -> Postgres store + pgvector
memory, REDIS_URL -> Redis queue/steering. Without them, SQLite + file
memory + in-process queue (single-node defaults).
"""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

from . import evals
from .harness import Agent, AgentConfig
from .langfuse_export import LangfuseExporter, exporter_from_env
from .memory import memory_from_env, memory_tools
from .model import OpenRouterClient, ScriptedModel
from .queue import JobQueue, new_job, queue_from_env, run_worker
from .store import SessionStore, store_from_env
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
    agent = _build_agent("chat", workspace, model_name, _console_approve)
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
        for exporter in agent.trace.exporters:
            print(f"  [langfuse trace: "
                  f"{exporter.last_trace_id or exporter.last_error}]")


def _build_agent(session_id: str, workspace: str, model_name: str,
                 approve, job_queue: JobQueue | None = None) -> Agent:
    """Wire an agent from environment: store, memory, trace, steering."""
    ws = Path(workspace)
    store = store_from_env(ws / ".prod-agent" / "sessions.db")
    memory = memory_from_env(ws / ".prod-agent" / "memory.jsonl")
    exporter = _langfuse()
    tools = builtin_tools(
        workspace,
        ask_user_fn=lambda q: input(f"agent asks: {q}\n> "),
    ) + memory_tools(memory, session_id)
    return Agent(
        model=OpenRouterClient(model=model_name),
        aux_model=OpenRouterClient(model=model_name),
        tools=tools,
        # remember is a write, but risk-tiered: auto-approved (traced).
        config=AgentConfig(mode="confirm",
                           auto_approve_tools=frozenset({"remember"})),
        approve=approve,
        store=store,
        trace=TraceRecorder(ws / ".prod-agent" / "trace.jsonl", session_id,
                            exporters=[exporter] if exporter else []),
        session_id=session_id,
        steering_fn=(lambda: job_queue.pop_steering(session_id))
        if job_queue is not None else None,
    )


def enqueue(text: str, session_id: str, approve_writes: bool) -> int:
    job_queue = queue_from_env()
    job = new_job(session_id, text, approve_writes=approve_writes)
    job_queue.enqueue(job)
    backend = "redis" if os.environ.get("REDIS_URL") else "in-process"
    print(f"job {job['id']} queued ({backend}) session={session_id}")
    return 0


def worker(model_name: str, workspace: str, once: bool) -> int:
    if not os.environ.get("OPENROUTER_API_KEY"):
        print("OPENROUTER_API_KEY is not set; export it first (see .env.example).")
        return 2
    job_queue = queue_from_env()

    def factory(job: dict) -> Agent:
        # Consent is captured at enqueue time: approve_writes on the job
        # means the submitter pre-approved write tools for this run.
        if job.get("approve_writes"):
            approve = lambda name, args: (True, "")
        else:
            approve = lambda name, args: (
                False, "worker mode: writes need approve_writes on the job")
        return _build_agent(job["session_id"], workspace, model_name,
                            approve, job_queue=job_queue)

    backend = "redis" if os.environ.get("REDIS_URL") else "in-process"
    print(f"worker up ({backend} queue, model={model_name})")
    run_worker(job_queue, factory, once=once)
    return 0


def result(job_id: str) -> int:
    import json

    entry = queue_from_env().get_result(job_id)
    if entry is None:
        print(f"job {job_id} not found")
        return 1
    print(json.dumps(entry, ensure_ascii=False, indent=2))
    return 0


def steer(session_id: str, text: str) -> int:
    queue_from_env().steer(session_id, text)
    print(f"steering queued for session={session_id}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="prod-agent")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("demo", help="scripted end-to-end demo (no key needed)")
    sub.add_parser("eval", help="run offline eval scenarios")
    chat_p = sub.add_parser("chat", help="live chat (needs OPENROUTER_API_KEY)")
    chat_p.add_argument("--model", default="google/gemma-4-31b-it")
    chat_p.add_argument("--workspace", default=".")
    enq_p = sub.add_parser("enqueue", help="queue an async run")
    enq_p.add_argument("text")
    enq_p.add_argument("--session", default="chat")
    enq_p.add_argument("--approve-writes", action="store_true",
                       help="pre-approve write tools for this job")
    work_p = sub.add_parser("worker", help="execute queued jobs")
    work_p.add_argument("--model", default="google/gemma-4-31b-it")
    work_p.add_argument("--workspace", default=".")
    work_p.add_argument("--once", action="store_true",
                        help="process at most one job, then exit")
    res_p = sub.add_parser("result", help="poll a job result")
    res_p.add_argument("job_id")
    steer_p = sub.add_parser("steer", help="push a steering message to a session")
    steer_p.add_argument("text")
    steer_p.add_argument("--session", default="chat")
    mcp_p = sub.add_parser("mcp", help="serve tools over MCP (stdio)")
    mcp_p.add_argument("--workspace", default=".")
    args = parser.parse_args(argv)
    if args.cmd == "demo":
        return demo()
    if args.cmd == "eval":
        return evals.main()
    if args.cmd == "chat":
        return chat(args.model, args.workspace)
    if args.cmd == "enqueue":
        return enqueue(args.text, args.session, args.approve_writes)
    if args.cmd == "worker":
        return worker(args.model, args.workspace, args.once)
    if args.cmd == "result":
        return result(args.job_id)
    if args.cmd == "steer":
        return steer(args.session, args.text)
    from .mcp_server import serve_stdio

    return serve_stdio(args.workspace)


if __name__ == "__main__":
    raise SystemExit(main())

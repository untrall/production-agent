# production-agent

A small, production-shaped agent harness in Python. Not a framework and
not a toy: every layer a real deployment needs exists in code — model
abstraction with cost accounting, a tool registry with read/write
classification, approval for write actions, regex guardrails, context
compaction, session persistence, long-term memory, structured JSONL
tracing with optional Langfuse export, and an offline eval suite.

It runs two ways, same code, selected by environment: **single-node**
(SQLite + file memory + in-process queue, zero infra) or **service mode**
(Postgres/pgvector + Redis queue/steering + MCP server, via
docker-compose).

Design rationale, trade-offs, and failure modes: [docs/DESIGN.md](docs/DESIGN.md).

## Quickstart

```bash
pip install -e ".[dev]"

python -m prod_agent demo   # scripted end-to-end run, no API key needed
python -m prod_agent eval   # 6 offline eval scenarios, programmatic checks
pytest                      # unit tests; infra integration tests skip w/o services

export OPENROUTER_API_KEY=...        # never commit this; see .env.example
python -m prod_agent chat --model google/gemma-4-31b-it

# Optional Langfuse export (free Hobby tier is plenty): with both keys set,
# every run also lands in Langfuse as a trace. JSONL stays on either way.
export LANGFUSE_PUBLIC_KEY=pk-lf-...
export LANGFUSE_SECRET_KEY=sk-lf-...
export LANGFUSE_HOST=https://us.cloud.langfuse.com   # or EU / self-hosted
python -m prod_agent demo   # scripted run, now visible in Langfuse too
```

The demo exercises the interesting paths deterministically: a read tool, a
guardrail-denied `rm -rf /`, an approval-denied file write, the trace tree,
and session resume from SQLite after a "restart" (new process object, same
store).

## Service mode (Docker)

```bash
cp .env.example .env        # fill in OPENROUTER_API_KEY (+ Langfuse keys)
docker compose up --build   # worker + Postgres/pgvector + Redis

docker compose run --rm app enqueue "summarize notes.txt" \
    --session demo --approve-writes
docker compose run --rm app result <job-id>     # poll the async result
docker compose run --rm app steer --session demo "also check the dates"
```

Or without Docker, against your own Postgres/Redis:

```bash
pip install -e ".[infra]"
export DATABASE_URL=postgresql://prod_agent:...@localhost:5432/prod_agent
export REDIS_URL=redis://localhost:6379/0
python -m prod_agent worker          # executes queued jobs, steering-aware
python -m prod_agent mcp             # expose tools to any MCP client (stdio)
```

With `DATABASE_URL` set, sessions + audit transcript + long-term memory
(pgvector cosine recall, `remember`/`recall` tools) live in Postgres.
With `REDIS_URL` set, runs are queued jobs and steering messages reach a
running agent before its next model call. The MCP server publishes the
tool registry with `readOnlyHint` annotations; write tools are denied by
default there (no human attached to approve) unless
`PROD_AGENT_MCP_APPROVE_WRITES=1`.

## Architecture

```
user ──► harness ──► model layer ──► LLM API (OpenRouter / any OpenAI-compatible)
           │  ▲            │
           │  │            └─ usage + cost accounting per call
           │  │
           │  ├─ guardrails: deny rules (pre-approval), injection scan
           │  ├─ approval: write tools prompt in confirm mode
           │  ├─ tools: read_file / write_file / run_shell / ask_user
           │  │         + remember / recall (long-term memory)
           │  ├─ compaction: aux-model summary, truncation fallback
           │  ├─ store: SQLite ──or── Postgres sessions + transcript
           │  ├─ memory: file+keyword ──or── pgvector cosine recall
           │  └─ trace: JSONL events ──► Langfuse exporter (optional, env-gated)
           ├──── queue: in-process ──or── Redis jobs + steering (worker mode)
           ├──── mcp: tool registry over MCP stdio (same policy path)
           └──── evals: scripted scenarios + programmatic checks
```

| Module | Responsibility |
|---|---|
| `model.py` | `ModelClient` protocol; OpenRouter client; deterministic `ScriptedModel`; token/cost accounting |
| `harness.py` | Agent loop: budgets (turns/tokens/dollars), malformed handling, compaction, approval, dispatch |
| `tools.py` | Registry; every tool declares `read_only`; workspace-confined file/shell tools |
| `guardrails.py` | Deny-rule regexes on shell commands; pattern-based injection scan (honest stub) |
| `trace.py` | JSONL trace events + terminal trace-tree renderer; fans out to exporters |
| `langfuse_export.py` | Optional Langfuse exporter: run→trace, model calls→generations, tool calls→spans |
| `store.py` / `pg_store.py` | Session persistence: SQLite default, Postgres (JSONB + transcript table) via `DATABASE_URL` |
| `memory.py` | Long-term memory: file+keyword fallback, pgvector cosine recall; `remember`/`recall` tools |
| `queue.py` | Async jobs + steering: in-process or Redis; worker loop |
| `mcp_server.py` | MCP stdio server over the registry; writes denied by default |
| `evals.py` | Offline scenarios: tool called / denied / answer contains / trace checks |
| `cli.py` | `demo`, `eval`, `chat`, `enqueue`, `worker`, `result`, `steer`, `mcp` |

## Key properties

- **Errors are data.** Unknown tools, bad JSON, tool exceptions, guardrail
  denials, and user denials all return to the model as tool results with a
  reason, so it can adapt instead of crashing the run. Only repeated
  *model* malformation (3 in a row) stops the loop.
- **Guardrails before approval.** A deny-rule match never reaches the user
  prompt; approval fatigue is a security issue, so reads never prompt and
  known-bad writes never ask.
- **Budgets are fuses, not estimates.** Turns, tokens, and dollars are all
  enforced per run; cost uses provider-reported usage.
- **Trace or it didn't happen.** Every model call, tool call, approval,
  denial, and compaction is a structured event.
- **Deterministic core.** The scripted model makes tests and evals
  reproducible; the live model is a drop-in behind the same interface.
- **One policy path.** The agent loop and the MCP server execute tools
  through the same dispatch — deny rules, approval, injection scan, caps
  cannot drift between entry points.
- **Env-selected infra.** Postgres/Redis/MCP are optional extras behind
  environment checks; the core install stays one dependency.

## Live run (verified 2026-12-30)

`google/gemma-4-31b-it` via OpenRouter, task: read `notes.txt`, write a
two-sentence summary to `summary.txt` (confirm mode, write approved).

```
status=ok turns=3 tokens=1406 cost=$0.000088
model_call  in=349 out=17   → read_file(notes.txt)      ok
model_call  in=418 out=63   → write_file(summary.txt)   approval: approved, ok
model_call  in=503 out=56   → final answer
```

With Langfuse keys set, the same run shape was verified end-to-end against
Langfuse Cloud (2026-12-30): 3 turns, 1429 tokens, $0.000090, exported as
one trace with 7 observations (1 `agent` root, 3 `generation`s with model/
usage/cost, 2 `tool`s, 1 approval `event`), confirmed via the
`/api/public/v2/observations` API.

Service mode was verified the same day against real Postgres 16 +
pgvector 0.6 and Redis 7 (apt-installed; no Docker in that environment, so
the compose file itself is syntax-validated but not yet run): a job was
enqueued to Redis, a steering message pushed mid-flight, and a worker ran
it with `google/gemma-4-31b-it` — read notes, `remember` a fact into
pgvector (bge-m3 embeddings), write a summary, and answer including the
steered launch date (3 turns, $0.000178). A second job in a new session
recalled the fact from long-term memory ($0.000076). Sessions, transcript
events, and the memory row were confirmed in Postgres; both runs landed
in Langfuse as traces. Test suite: 36 passed with infra configured
(integration tests included), 33 passed + 3 skipped without.

## License

MIT

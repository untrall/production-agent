# System Design: A Production-Shaped Agent Harness

This document explains the design of `production-agent`: what each layer
does, why it exists, what breaks without it, and how it scales past a single
process. It is written the way I'd walk through it in a system-design
interview: requirements first, then the loop, then the layers around it,
then failure modes and the scaling path.

## 1. Requirements and non-goals

**Functional.** A user gives a task in natural language; the agent reads and
writes files, runs shell commands, asks clarifying questions, and reports
back. Sessions persist across restarts. Write actions can require human
approval.

**Non-functional** (where production agents actually live or die):

- *Safety*: the model must not be able to execute known-dangerous commands,
  and consequential actions must be gateable by a human.
- *Cost control*: a runaway loop must stop itself — in turns, tokens, and
  dollars.
- *Observability*: every decision the agent made must be reconstructable
  after the fact.
- *Testability*: behavior must be regression-testable without paying for
  model calls or depending on sampling luck.
- *Provider independence*: swapping models/vendors is a config change.

**Non-goals.** Multi-agent orchestration, document RAG, streaming UI,
fine-tuning. Each is a layer that composes with this harness, not part of it.
(Long-term memory *is* in scope — see §13; it is agent state, not a
document-retrieval product.)

## 2. The core split: stateless model, stateful harness

The model is a pure function: `complete(messages, tools) -> reply`. It holds
no state between calls. Everything else — conversation history, budgets,
approval policy, persistence, tracing — lives in the harness.

This split is the whole design, for three reasons:

1. **Testability.** Replace the model with a scripted queue of replies and
   the entire system becomes deterministic. The test suite and 6 eval
   scenarios run offline in milliseconds (infra integration tests skip
   when no database/queue is configured).
2. **Portability.** The harness speaks OpenAI chat format; OpenRouter, a
   direct vendor API, or a self-hosted vLLM endpoint are interchangeable
   behind one small protocol.
3. **Accountability.** Policy (what may run, what needs approval, when to
   stop) is enforced by code the operator controls, never by asking the
   model to behave. Prompt text is a request; the harness is a mechanism.

## 3. The loop

```
append user message
loop while turns < max_turns:
    poll steering queue; inject any mid-run user messages
    compact context if over budget
    reply = model.complete(messages, tool_schemas)
    account usage + cost; check token/dollar budgets
    if no tool calls: return reply text
    for each tool call: dispatch (below), append result
    if 3 consecutive malformed calls: stop
persist session; emit run_end
```

### Error taxonomy

The most important classification in the loop is *whose* error it is:

| Error | Whose | Handling |
|---|---|---|
| Unknown tool, invalid JSON args, missing required arg | Model | Error fed back with specifics; malformed counter +1 |
| Tool raises (file missing, timeout) | Environment | Fed back as data; counter resets — the model did nothing wrong |
| Guardrail denial | Policy | Fed back with the rule; model must choose another path |
| User denial | Human | Fed back with the user's reason; model adapts or asks |
| 3 consecutive malformed | Model | Run stops; session stays usable |

Crashing on tool errors is the classic beginner bug: the environment failing
is normal operation, and the model is often the best-placed component to
recover ("file missing → list the directory → find the right name"). The
malformed fuse exists for the opposite case: a model that cannot produce
valid calls will burn budget forever if you let it.

### Budgets as fuses

Three independent budgets per run: **turns** (loop iterations), **tokens**
(provider-reported usage, summed), **dollars** (usage × price table). Any
one tripping stops the run with a distinct status. Token estimates
(chars/4) are used only for compaction triggers, never for billing —
estimates drift, invoices don't.

## 4. Tools and the read_only contract

Every tool declares `read_only: bool` next to its implementation. This one
bit drives approval policy, audit, and eval checks:

- Reads (`read_file`, `ask_user`) run freely in every mode.
- Writes (`write_file`, `run_shell`) require approval in confirm mode.

Approval fatigue is a security failure mode: if users are prompted for
harmless reads, they start approving everything reflexively, including the
one write that matters. Prompt rarely, prompt meaningfully.

File tools are confined to a workspace root (resolved paths must stay under
it); shell runs with a timeout and an output cap. In production these
built-ins become MCP servers or internal service APIs — the registry
contract (name, model-facing description, JSON Schema, read_only) is
unchanged. Tool descriptions are written for the model: what it does, when
to call it, what it returns. Description quality is behavior quality; in my
experience it moves task success more than prompt tweaks elsewhere.

## 5. Guardrails: code outside the model

Two layers, in firing order:

1. **Deny rules** — regexes over shell commands (`rm -rf /`, `curl | sh`,
   `mkfs`, fork bombs, …). Checked *before* approval: a known-bad command
   never reaches the human, both to save attention and because "the user
   clicked approve" must not be able to authorize `rm -rf /`. Nothing in a
   tool result can change the rules, the mode, or the approval policy —
   those live in harness config, outside anything the model can emit.
2. **Injection scan** — pattern matching on user input and tool output for
   known prompt-injection shapes ("ignore previous instructions", fake
   system markers, exfiltration requests). Hits are traced and tool output
   is wrapped with an untrusted-data warning.

Honest limits: regex deny lists are bypassable by a determined adversary
with shell access (`python -c` alone defeats most of them), and pattern
scans catch naive injections only. They are defense-in-depth and an audit
signal. The load-bearing defenses are least-privilege tools (workspace
confinement, no network tool by default), approval on writes, and treating
tool output as data in the system prompt. In a high-stakes deployment the
shell tool runs in a microVM/container sandbox with no credentials and an
egress allowlist; the harness contract stays the same.

## 6. Context management

Long sessions exceed the context window. Before each model call, if the
estimated size exceeds `context_budget`:

- Keep the system prompt and everything from the last user message onward
  (never split a tool call from its results — providers reject orphaned
  tool messages).
- Summarize the middle with a cheap aux model; if the aux call fails or
  isn't configured, fall back to truncation. Compaction must never crash
  the run it is trying to save.
- Single oversized tool results are capped at insertion time, so one huge
  file read can't blow the budget in a single step.

The trace is never compacted. What the model sees is an edited view; what
the operator can audit is the full record. Conflating the two is how you
lose the ability to debug.

## 7. Observability

Every model call, tool call, tool result, approval, denial, guardrail hit,
compaction, and run end is a structured JSONL event with timestamp, session
id, tokens, cost, and latency. A small renderer prints the trace as a tree
for terminal debugging.

Why JSONL first: zero dependencies, grep-able, append-only, and the event
schema maps 1:1 onto OpenTelemetry spans. The design decision that matters
is *what* you record — per-call cost and denial reasons included — not
which vendor renders it.

That mapping is now wired, not just described (`langfuse_export.py`). When
`LANGFUSE_PUBLIC_KEY`/`LANGFUSE_SECRET_KEY` are set, the recorder fans the
same events out to Langfuse (Cloud or self-hosted) via its ingestion API:

| Harness event | Langfuse object |
|---|---|
| one run (`run_start`…`run_end`) | trace + root `agent` observation (input, output, status/turns/cost metadata, session id) |
| `model_call` | `generation` observation (model, capped input snapshot, output, token usage, cost) |
| `tool_call` + `tool_result` | `tool` observation (args in, result out, status; denials = WARNING) |
| `approval` / `guardrail` / `compaction` | `event` / `guardrail` observation (with reason/detail metadata) |

Three choices worth defending: (1) **JSONL stays the always-on sink** —
Langfuse is additive, so no keys or a Langfuse outage changes nothing
about the run; export errors are captured, never raised into the loop.
(2) **Batch at run end**, not per event — observability adds no latency
to model/tool calls. (3) **Stdlib HTTP speaking OTLP JSON, no SDK** —
one POST per run doesn't justify an SDK dependency tree; the
event→object mapping is the portable part, and swapping in the SDK or an
OTel Collector later touches only the client class. Honest limit: model
inputs are capped snapshots (6k chars), so the trace shows *what kind* of
context produced a reply, not a byte-exact replay — the session store
holds the full message list.

Rule of thumb I'd defend in an interview: **trace first**. Agent behavior is
nondeterministic; without a trace, every bug report is unreproducible and
every improvement is unverifiable.

## 8. Persistence

Sessions (message list + metadata) are saved after every run and loaded on
construction; a new process with the same session id resumes the
conversation. Two backends behind one two-method interface (`save`/`load`),
selected by environment:

- **SQLite** (default): right size for single-node, zero ops.
- **Postgres** (`DATABASE_URL` set): `sessions` table with messages as
  JSONB — the harness always reads/writes the whole list, so normalization
  buys queries we don't run — plus an append-only `transcript_events`
  table that receives the full trace event stream. Messages get compacted;
  the transcript doesn't. The session row is also the natural per-session
  lock unit if two workers ever race one conversation.

What does *not* scale is keeping sessions only in process memory: deploys
and crashes become data loss. See §13 for the full service-mode picture.

## 9. Evals

Two tiers, same checks:

- **Offline (this repo):** scripted scenarios drive the real harness and
  assert programmatically — tool called, command denied, file not written,
  answer contains X, guardrail event in trace. Runs in CI on every change;
  catches harness regressions (approval bypass, dispatch bugs) deterministically.
- **Live (production):** the same scenarios against the real model, plus
  simulated-user personas and an LLM judge for open-ended quality. Catches
  model/prompt regressions. Sampled, budgeted, and compared against a
  baseline — never a single anecdotal run.

The failure mode this prevents: "we changed the prompt and it seemed better
in the demo." Seemed is not measured.

## 10. Failure modes and mitigations

| Failure | Mitigation in this design |
|---|---|
| Model loops forever | Turn budget + malformed fuse |
| Cost blowout | Token + dollar budgets from provider usage |
| Dangerous command | Deny rules pre-approval; workspace confinement; sandbox in prod |
| Prompt injection via tool output | Scan + untrusted-data framing; least-privilege tools; approval on writes |
| Context overflow | Compaction with aux summary + truncation fallback; result caps |
| Process crash mid-session | Session persistence (SQLite/Postgres); resume by session id |
| Worker crash mid-job | Job stays `running` in Redis — visible, not silent; reliable-queue ack is the prod fix (§13) |
| Steering message lost | Steering is a Redis list drained before each model call; survives worker restart |
| Provider outage / price change | Model behind protocol; swap endpoint/model by config |
| Silent behavior regression | Offline evals in CI; trace diffing |
| Approval fatigue | Reads never prompt; deny rules pre-filter |

## 11. Scaling path

What changes at 100×, and what doesn't:

- **Stateless harness replicas** behind a load balancer; session state in
  Postgres; per-session lock or queue so one conversation is processed by
  one worker at a time. *(Implemented: §13.)*
- **Async execution**: long runs go on a queue; enqueue returns a job id;
  clients poll for the result. Steering messages (user input mid-run) are
  polled before each model call. *(Implemented with Redis: §13. At larger
  scale the queue becomes SQS/Temporal; the interface doesn't change.)*
- **Tool isolation**: shell/code tools in ephemeral microVMs; internal APIs
  via MCP with per-tool credentials and rate limits. *(MCP server
  implemented: §13; microVM sandboxing is not.)*
- **Model routing**: cheap model for routing/summarization, strong model
  for the main loop; fallbacks on provider errors; prompt caching for the
  system prompt + tool schemas (the stable prefix).
- **Observability**: Langfuse exporter (wired) behind an OTel Collector at scale; cost/latency/success
  dashboards; alerting on denial-rate and malformed-rate spikes (both are
  leading indicators of model or prompt regressions).
- **Evals in the deploy pipeline**: offline suite gates merge; live suite
  gates model/prompt changes.

What doesn't change: the loop, the error taxonomy, the read_only contract,
guardrails-before-approval, budgets as fuses, and trace-everything. Those
are the invariants; everything else is plumbing.

## 12. Trade-offs I'd flag unprompted

- **Scripted-model evals don't measure model quality** — they measure the
  harness. That's deliberate (deterministic, free, CI-friendly), but live
  evals are not optional in production.
- **Regex guardrails are a floor, not a ceiling** (see §5).
- **Compaction loses information.** Summaries drop details; the mitigation
  is keeping recent turns verbatim and the full trace for audit, not
  pretending the summary is lossless.
- **Approval is synchronous.** A human in the loop caps throughput; the
  answer is risk-tiering (auto-approve low-risk writes with audit), not
  removing the gate.


## 13. Service mode: from single-node to a deployable service

Everything above runs in one process with files on disk. Service mode is
the same harness with each stateful seam swapped for shared infrastructure,
selected purely by environment — no code path forks:

| Seam | Single-node default | Service mode | Selected by |
|---|---|---|---|
| Session store | SQLite file | Postgres `sessions` (JSONB) | `DATABASE_URL` |
| Audit transcript | JSONL file | + Postgres `transcript_events` | `DATABASE_URL` |
| Long-term memory | JSONL + keyword recall | pgvector cosine recall | `DATABASE_URL` |
| Job queue | in-process | Redis lists + job hashes | `REDIS_URL` |
| Steering | in-process list | Redis list per session | `REDIS_URL` |
| Tool exposure | in-process registry | MCP server over stdio | `prod-agent mcp` |

`docker compose up` runs the whole shape: stateless worker replicas,
Postgres (pgvector image), Redis with AOF persistence, healthchecks
gating worker start. Workers scale horizontally because they hold no
state — sessions, memory, jobs, and steering all live in the datastores.

Decisions worth defending:

- **One database, three jobs.** Sessions, transcript, and vector memory
  share Postgres. At this scale a separate vector database is operational
  cost without benefit; pgvector cosine search over an HNSW index is
  plenty until memory reaches millions of rows or needs hybrid
  (keyword+vector) ranking with dedicated infrastructure.
- **Embeddings are a versioned dependency.** The memory table records
  which embedder wrote each row, and startup checks both the recorded
  embedder and the column dimension against the configured one, refusing
  to mix embedding spaces — silently comparing vectors from two models
  returns confident garbage. (The dimension check exists because the
  row check alone missed an empty table created by a different embedder;
  found in live verification, fixed same day.)
  Switching embedders means a new table and re-embedding, planned, not
  accidental. A deterministic hash embedder exists as an offline stand-in
  so the pgvector path runs without network; it is labeled as such
  everywhere because it has no semantics beyond shared tokens.
- **Raw Redis, no Celery.** The semantics needed — enqueue, blocking
  dequeue, status/result hash, steering list — are four commands.
  Celery buys scheduling, retries, and routing we don't use yet. The
  honest limit: list-pop is at-most-once, so a worker crashing mid-run
  leaves the job visibly `running` rather than silently lost; the
  production fix is a reliable-queue pattern (pop-to-processing-list +
  ack + visibility timeout) or a managed broker, behind the same
  `JobQueue` interface.
- **Consent travels with the job.** Interactive approval doesn't exist in
  a worker, so write approval is captured at enqueue time
  (`--approve-writes` on the job) or writes are denied with a reason the
  model can adapt to. `remember` is risk-tiered auto-approved in both
  modes: it writes state, but prompting for every memory write trains
  blind approval, which defeats the gate for consequential writes.
- **MCP exposure doesn't weaken policy.** The MCP server publishes the
  registry with `readOnlyHint` annotations and routes calls through the
  identical `execute_tool` path — deny rules, workspace confinement,
  injection scan, caps. With no human attached, writes are denied by
  default; enabling them is an explicit operator decision
  (`PROD_AGENT_MCP_APPROVE_WRITES=1`), appropriate only when the MCP
  client provides its own approval UI.
- **Optional dependencies stay optional.** psycopg/redis/mcp live in the
  `[infra]` extra and are imported lazily behind env checks. The core
  install is still one dependency; tests for infra skip cleanly when no
  services are configured, and run against real services when they are.

What service mode does *not* solve yet: per-session concurrency (two jobs
for one session can interleave — needs a session lock or partitioned
queue), worker-crash job recovery (above), MCP auth/rate-limiting (stdio
is local-trust; HTTP transport would need both), and memory lifecycle
(dedupe, expiry, conflict resolution — recall quality decays without it).

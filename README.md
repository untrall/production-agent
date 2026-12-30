# production-agent

A small, production-shaped agent harness in Python (~1,100 lines with tests).
Not a framework and not a toy: every layer a real deployment needs exists in
code — model abstraction with cost accounting, a tool registry with
read/write classification, approval for write actions, regex guardrails,
context compaction, SQLite session persistence, structured JSONL tracing,
and an offline eval suite.

Design rationale, trade-offs, and failure modes: [docs/DESIGN.md](docs/DESIGN.md).

## Quickstart

```bash
pip install -e ".[dev]"

python -m prod_agent demo   # scripted end-to-end run, no API key needed
python -m prod_agent eval   # 6 offline eval scenarios, programmatic checks
pytest                      # 21 tests

export OPENROUTER_API_KEY=...        # never commit this; see .env.example
python -m prod_agent chat --model google/gemma-4-31b-it
```

The demo exercises the interesting paths deterministically: a read tool, a
guardrail-denied `rm -rf /`, an approval-denied file write, the trace tree,
and session resume from SQLite after a "restart" (new process object, same
store).

## Architecture

```
user ──► harness ──► model layer ──► LLM API (OpenRouter / any OpenAI-compatible)
           │  ▲            │
           │  │            └─ usage + cost accounting per call
           │  │
           │  ├─ guardrails: deny rules (pre-approval), injection scan
           │  ├─ approval: write tools prompt in confirm mode
           │  ├─ tools: read_file / write_file / run_shell / ask_user
           │  ├─ compaction: aux-model summary, truncation fallback
           │  ├─ store: SQLite sessions (survive restart)
           │  └─ trace: JSONL events ──► OTel/Langfuse in production
           └──── evals: scripted scenarios + programmatic checks
```

| Module | Responsibility |
|---|---|
| `model.py` | `ModelClient` protocol; OpenRouter client; deterministic `ScriptedModel`; token/cost accounting |
| `harness.py` | Agent loop: budgets (turns/tokens/dollars), malformed handling, compaction, approval, dispatch |
| `tools.py` | Registry; every tool declares `read_only`; workspace-confined file/shell tools |
| `guardrails.py` | Deny-rule regexes on shell commands; pattern-based injection scan (honest stub) |
| `trace.py` | JSONL trace events + terminal trace-tree renderer |
| `store.py` | SQLite session persistence and resume |
| `evals.py` | Offline scenarios: tool called / denied / answer contains / trace checks |
| `cli.py` | `demo`, `eval`, `chat` commands |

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

## Live run (verified 2026-12-30)

`google/gemma-4-31b-it` via OpenRouter, task: read `notes.txt`, write a
two-sentence summary to `summary.txt` (confirm mode, write approved).

```
status=ok turns=3 tokens=1406 cost=$0.000088
model_call  in=349 out=17   → read_file(notes.txt)      ok
model_call  in=418 out=63   → write_file(summary.txt)   approval: approved, ok
model_call  in=503 out=56   → final answer
```

## License

MIT

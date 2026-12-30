"""prod_agent: a small production-shaped agent harness.

Layers: model (provider abstraction + accounting), harness (loop, budgets,
compaction, approval, steering), tools (read_only-classified registry, one
policy dispatch path), guardrails (deny rules + injection scan), trace
(JSONL observability + Langfuse export), store (SQLite/Postgres sessions),
memory (file/pgvector long-term memory), queue (in-process/Redis jobs),
mcp_server (registry over MCP), evals (offline scenario checks).
Infra backends are env-selected and lazily imported; see docs/DESIGN.md §13.
"""

from .harness import Agent, AgentConfig, RunResult
from .model import OpenRouterClient, ScriptedModel, Usage
from .tools import ToolRegistry, ToolSpec, builtin_tools, execute_tool

__all__ = [
    "Agent",
    "AgentConfig",
    "RunResult",
    "OpenRouterClient",
    "ScriptedModel",
    "Usage",
    "ToolRegistry",
    "ToolSpec",
    "builtin_tools",
    "execute_tool",
]

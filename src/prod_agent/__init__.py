"""prod_agent: a small production-shaped agent harness.

Layers: model (provider abstraction + accounting), harness (loop, budgets,
compaction, approval), tools (read_only-classified registry), guardrails
(deny rules + injection scan), trace (JSONL observability), store (SQLite
session persistence), evals (offline scenario checks).
"""

from .harness import Agent, AgentConfig, RunResult
from .model import OpenRouterClient, ScriptedModel, Usage
from .tools import ToolRegistry, ToolSpec, builtin_tools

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
]

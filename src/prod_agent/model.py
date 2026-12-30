"""Model layer: one interface, two implementations.

Production agents should never call a vendor SDK from the loop. The harness
depends only on ``ModelClient.complete(messages, tools) -> ModelReply``, so
the provider, the model, and the test double are all swappable.

- ``OpenRouterClient``: real calls via the OpenAI SDK pointed at
  openrouter.ai (any OpenAI-compatible endpoint works the same way).
- ``ScriptedModel``: deterministic queue of replies for tests, evals, and
  offline demos. No network, no key, reproducible.

Every reply carries token usage; cost is computed from a price table so the
harness can enforce a dollar budget, not just a token budget.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

# USD per 1M tokens (input, output), from openrouter.ai/api/v1/models
# (checked 2026-12-30). Prices drift; treat cost as an estimate and keep a
# hard token/turn budget as the real fuse.
PRICES: dict[str, tuple[float, float]] = {
    "google/gemma-4-31b-it": (0.059, 0.098),
    "google/gemma-3-27b-it": (0.08, 0.45),
    "scripted": (0.0, 0.0),
}


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def cost_usd(self, model: str) -> float:
        pin, pout = PRICES.get(model, (0.0, 0.0))
        return (self.prompt_tokens * pin + self.completion_tokens * pout) / 1_000_000

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            self.prompt_tokens + other.prompt_tokens,
            self.completion_tokens + other.completion_tokens,
        )


@dataclass
class ModelReply:
    """One assistant message in OpenAI chat format, plus accounting."""

    message: dict[str, Any]
    usage: Usage = field(default_factory=Usage)
    latency_ms: float = 0.0


class ModelClient(Protocol):
    model: str

    def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> ModelReply: ...


def estimate_tokens(text: str) -> int:
    """Cheap chars/4 heuristic. Good enough for budget/compaction triggers;
    billing uses provider-reported usage, never this estimate."""
    return max(1, len(text) // 4)


class OpenRouterClient:
    """Real model access. Key comes from the environment only — never from
    code, never committed. ``.env`` is gitignored; see ``.env.example``."""

    def __init__(
        self,
        model: str = "google/gemma-3-27b-it",
        api_key: str | None = None,
        base_url: str = "https://openrouter.ai/api/v1",
    ) -> None:
        from openai import OpenAI  # local import: scripted mode needs no SDK

        key = api_key or os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise RuntimeError(
                "OPENROUTER_API_KEY is not set. Export it or use ScriptedModel."
            )
        self.model = model
        self._client = OpenAI(base_url=base_url, api_key=key)

    def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> ModelReply:
        start = time.perf_counter()
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            tools=tools or None,
        )
        latency = (time.perf_counter() - start) * 1000
        msg = resp.choices[0].message
        message: dict[str, Any] = {"role": "assistant", "content": msg.content}
        if msg.tool_calls:
            message["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in msg.tool_calls
            ]
        usage = Usage(
            prompt_tokens=resp.usage.prompt_tokens if resp.usage else 0,
            completion_tokens=resp.usage.completion_tokens if resp.usage else 0,
        )
        return ModelReply(message=message, usage=usage, latency_ms=latency)


class ScriptedModel:
    """Deterministic model for tests/evals/demos.

    Each step is one of:
      {"text": "..."}                      -> plain assistant reply
      {"tool": "read_file", "args": {...}} -> one tool call
      {"raw": {...message dict...}}        -> verbatim message (malformed tests)
    """

    model = "scripted"

    def __init__(self, steps: list[dict[str, Any]]) -> None:
        self._steps = list(steps)
        self.calls: list[list[dict[str, Any]]] = []  # messages seen, for asserts
        self._n = 0

    def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> ModelReply:
        self.calls.append([dict(m) for m in messages])
        if not self._steps:
            raise RuntimeError("ScriptedModel ran out of steps")
        step = self._steps.pop(0)
        self._n += 1
        if "raw" in step:
            message = dict(step["raw"])
        elif "tool" in step:
            message = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": f"call_{self._n}",
                        "type": "function",
                        "function": {
                            "name": step["tool"],
                            "arguments": json.dumps(step.get("args", {})),
                        },
                    }
                ],
            }
        else:
            message = {"role": "assistant", "content": step.get("text", "")}
        prompt = sum(estimate_tokens(json.dumps(m)) for m in messages)
        completion = estimate_tokens(json.dumps(message))
        return ModelReply(
            message=message,
            usage=Usage(prompt_tokens=prompt, completion_tokens=completion),
            latency_ms=0.0,
        )

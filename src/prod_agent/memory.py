"""Long-term memory: facts that survive across sessions.

Three kinds of memory, kept separate on purpose (see docs/DESIGN.md):

- working memory — the message list, managed by compaction, in the store;
- long-term memory — this module: ``remember`` writes a fact, ``recall``
  retrieves by similarity, across sessions;
- audit transcript — append-only trace events, never edited.

Backends, selected by environment like the store:

- ``PgVectorMemory`` when ``DATABASE_URL`` is set: facts + embeddings in
  Postgres/pgvector, recall is a cosine-similarity query. This is the
  service-mode answer: one database for sessions, transcript, and memory.
- ``FileMemory`` otherwise: JSONL on disk, recall by token overlap.
  Honest fallback for single-node use — keyword matching misses paraphrases
  ("which team am I on" vs "works on the Firmware team"), which is exactly
  what embeddings fix.

Embedders: ``OpenRouterEmbedder`` (real embeddings API, fractions of a
cent per fact) when ``OPENROUTER_API_KEY`` is set; ``HashEmbedder``
otherwise — a deterministic bag-of-words hashing vector. The hash embedder
is a labeled stand-in so the pgvector path runs offline; it has no semantic
understanding beyond shared tokens. The embedding dimension is fixed when
the table is created; switching embedders means a new table (the code
refuses to mix dimensions silently).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any, Protocol

from .tools import ToolSpec, _schema

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = {"the", "a", "an", "is", "are", "does", "do", "what", "which", "user"}


def _tokens(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


class Embedder(Protocol):
    dim: int
    name: str

    def embed(self, text: str) -> list[float]: ...


class HashEmbedder:
    """Deterministic hashing bag-of-words vectors. Offline stand-in only."""

    name = "hash-bow"

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for tok in _tokens(text):
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            vec[h % self.dim] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]


# Verified against OpenRouter 2026-12-30: baai/bge-m3 works (1024-dim,
# multilingual); openai/text-embedding-3-* and google/gemini-embedding-001
# returned provider-ToS 403s on this account. Override with
# PROD_AGENT_EMBED_MODEL (+ PROD_AGENT_EMBED_DIM if not 1024).
_DEFAULT_EMBED_MODEL = "baai/bge-m3"
_DEFAULT_EMBED_DIM = 1024


class OpenRouterEmbedder:
    """Real embeddings via OpenRouter's OpenAI-compatible endpoint."""

    def __init__(
        self,
        model: str | None = None,
        dim: int | None = None,
        api_key: str | None = None,
        base_url: str = "https://openrouter.ai/api/v1",
    ) -> None:
        from openai import OpenAI

        key = api_key or os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise RuntimeError("OPENROUTER_API_KEY is not set")
        self.model = model or os.environ.get(
            "PROD_AGENT_EMBED_MODEL", _DEFAULT_EMBED_MODEL)
        self.name = self.model
        self.dim = dim or int(os.environ.get(
            "PROD_AGENT_EMBED_DIM", _DEFAULT_EMBED_DIM))
        self._client = OpenAI(base_url=base_url, api_key=key)

    def embed(self, text: str) -> list[float]:
        resp = self._client.embeddings.create(model=self.model, input=text)
        return list(resp.data[0].embedding)


def embedder_from_env() -> Embedder:
    if os.environ.get("OPENROUTER_API_KEY"):
        return OpenRouterEmbedder()
    return HashEmbedder()


class LongTermMemory(Protocol):
    def remember(self, fact: str, session_id: str = "") -> str: ...

    def recall(self, query: str, k: int = 5) -> list[str]: ...


class FileMemory:
    """JSONL facts + token-overlap recall. Single-node fallback."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _facts(self) -> list[str]:
        if not self.path.exists():
            return []
        return [
            json.loads(line)["fact"]
            for line in self.path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def remember(self, fact: str, session_id: str = "") -> str:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(
                {"fact": fact, "session": session_id, "ts": time.time()},
                ensure_ascii=False,
            ) + "\n")
        return f"stored: {fact}"

    def recall(self, query: str, k: int = 5) -> list[str]:
        q = set(_tokens(query))
        scored = []
        for fact in self._facts():
            overlap = len(q & set(_tokens(fact)))
            if overlap:
                scored.append((overlap, fact))
        scored.sort(key=lambda s: -s[0])
        return [fact for _, fact in scored[:k]]


class PgVectorMemory:
    """Facts + embeddings in Postgres/pgvector; recall = cosine top-k."""

    def __init__(
        self,
        dsn: str,
        embedder: Embedder | None = None,
        *,
        table: str = "memories",
        connect: Any = None,
    ) -> None:
        if not re.fullmatch(r"[a-z_][a-z0-9_]*", table):
            raise ValueError(f"bad table name: {table!r}")
        self.table = table
        self.embedder = embedder or embedder_from_env()
        if connect is None:
            try:
                import psycopg
            except ImportError as exc:
                raise RuntimeError(
                    "DATABASE_URL is set but psycopg is not installed; "
                    'pip install "prod-agent[infra]"'
                ) from exc
            connect = psycopg.connect
        self._db = connect(dsn)
        with self._db.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {table} (
                    id BIGSERIAL PRIMARY KEY,
                    session_id TEXT NOT NULL DEFAULT '',
                    fact TEXT NOT NULL,
                    embedding vector({self.embedder.dim}) NOT NULL,
                    embedder TEXT NOT NULL,
                    created_at DOUBLE PRECISION NOT NULL
                )
                """
            )
            # Refuse to mix embedding spaces in one table. Check the
            # column dimension itself, not just existing rows: an empty
            # table created by another embedder is still the wrong shape
            # (found live: hash-embedder table, bge-m3 inserts).
            cur.execute(
                "SELECT atttypmod FROM pg_attribute "
                "WHERE attrelid = %s::regclass AND attname = 'embedding'",
                (table,),
            )
            row = cur.fetchone()
            if row is not None and row[0] not in (-1, self.embedder.dim):
                raise RuntimeError(
                    f"table {table} has vector({row[0]}) embeddings, "
                    f"current embedder {self.embedder.name!r} produces "
                    f"{self.embedder.dim}; drop the table or use a new one "
                    "when switching embedders"
                )
            cur.execute(f"SELECT DISTINCT embedder FROM {table}")
            existing = {row[0] for row in cur.fetchall()}
            if existing and existing != {self.embedder.name}:
                raise RuntimeError(
                    f"table {table} holds embeddings from {existing}, "
                    f"current embedder is {self.embedder.name!r}; "
                    "use a new table when switching embedders"
                )
        self._db.commit()

    @staticmethod
    def _vec_literal(vec: list[float]) -> str:
        return "[" + ",".join(f"{v:.6f}" for v in vec) + "]"

    def remember(self, fact: str, session_id: str = "") -> str:
        vec = self._vec_literal(self.embedder.embed(fact))
        with self._db.cursor() as cur:
            cur.execute(
                f"INSERT INTO {self.table} "
                "(session_id, fact, embedding, embedder, created_at) "
                "VALUES (%s, %s, %s::vector, %s, %s)",
                (session_id, fact, vec, self.embedder.name, time.time()),
            )
        self._db.commit()
        return f"stored: {fact}"

    def recall(self, query: str, k: int = 5) -> list[str]:
        vec = self._vec_literal(self.embedder.embed(query))
        with self._db.cursor() as cur:
            cur.execute(
                f"SELECT fact FROM {self.table} "
                "ORDER BY embedding <=> %s::vector LIMIT %s",
                (vec, k),
            )
            return [row[0] for row in cur.fetchall()]

    def close(self) -> None:
        self._db.close()


def memory_from_env(fallback_path: str | Path) -> LongTermMemory:
    dsn = os.environ.get("DATABASE_URL")
    if dsn:
        return PgVectorMemory(dsn)
    return FileMemory(fallback_path)


def memory_tools(memory: LongTermMemory, session_id: str = "") -> list[ToolSpec]:
    """remember/recall as tools.

    ``recall`` is read-only. ``remember`` writes state, so it is classified
    as a write — but it belongs on the config's auto-approve list
    (risk-tiered approval): prompting for every memory write trains users
    to click approve blindly, which defeats the gate for real writes.
    """

    def remember(fact: str) -> str:
        return memory.remember(fact, session_id)

    def recall(query: str) -> str:
        facts = memory.recall(query)
        if not facts:
            return "No relevant memories stored."
        return "Relevant memories:\n" + "\n".join(f"- {f}" for f in facts)

    return [
        ToolSpec(
            name="remember",
            description=(
                "Save a fact about the user or their work to long-term memory "
                "so future sessions can recall it. Use when the user states a "
                "durable fact, preference, or decision, even if not asked."
            ),
            parameters=_schema({"fact": {"type": "string"}}, ["fact"]),
            read_only=False,
            fn=remember,
        ),
        ToolSpec(
            name="recall",
            description=(
                "Search long-term memory for facts relevant to the query. "
                "Use first when the question is about the user, their team, "
                "or anything they may have said in earlier sessions."
            ),
            parameters=_schema({"query": {"type": "string"}}, ["query"]),
            read_only=True,
            fn=recall,
        ),
    ]

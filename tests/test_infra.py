"""Infra tests: Postgres store, pgvector memory, Redis queue, MCP server.

Unit tests run anywhere (fakes for PG/Redis clients, in-process queue,
file memory, hash embedder). Integration tests run only when DATABASE_URL
/ REDIS_URL point at real services — that is how CI stays green without
infra while service mode still gets exercised where infra exists.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

import pytest

from prod_agent.harness import Agent, AgentConfig
from prod_agent.memory import FileMemory, HashEmbedder, memory_tools
from prod_agent.model import ScriptedModel
from prod_agent.pg_store import PostgresSessionStore
from prod_agent.queue import InProcessQueue, RedisQueue, new_job, run_worker
from prod_agent.tools import ToolRegistry, builtin_tools, execute_tool

DATABASE_URL = os.environ.get("DATABASE_URL")
REDIS_URL = os.environ.get("REDIS_URL")
needs_pg = pytest.mark.skipif(not DATABASE_URL, reason="DATABASE_URL not set")
needs_redis = pytest.mark.skipif(not REDIS_URL, reason="REDIS_URL not set")


# ------------------------------------------------------------------ fakes


class FakeCursor:
    def __init__(self, db: "FakeDB") -> None:
        self.db = db
        self._row = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=None):
        self.db.calls.append(("execute", sql, params))
        if "SELECT messages" in sql:
            self._row = self.db.sessions.get(params[0])
        elif "INSERT INTO sessions" in sql:
            self.db.sessions[params[0]] = (params[3],)
        elif "SELECT DISTINCT embedder" in sql:
            self._row = None

    def executemany(self, sql, rows):
        self.db.calls.append(("executemany", sql, list(rows)))

    def fetchone(self):
        return self._row

    def fetchall(self):
        return []

    def close(self):
        pass


class FakeDB:
    def __init__(self):
        self.calls = []
        self.sessions = {}
        self.commits = 0

    def cursor(self):
        return FakeCursor(self)

    def commit(self):
        self.commits += 1

    def close(self):
        pass


class FakeRedis:
    """Just enough redis-py surface for RedisQueue."""

    def __init__(self):
        self.lists: dict[str, list[str]] = {}
        self.hashes: dict[str, dict[str, str]] = {}

    def pipeline(self):
        return _FakePipeline(self)

    def hset(self, key, field=None, value=None, mapping=None):
        h = self.hashes.setdefault(key, {})
        if mapping:
            h.update(mapping)
        else:
            h[field] = value

    def hgetall(self, key):
        return dict(self.hashes.get(key, {}))

    def rpush(self, key, value):
        self.lists.setdefault(key, []).append(value)

    def blpop(self, key, timeout=0):
        lst = self.lists.get(key, [])
        return (key, lst.pop(0)) if lst else None

    def lrange(self, key, start, end):
        return list(self.lists.get(key, []))

    def delete(self, key):
        self.lists.pop(key, None)


class _FakePipeline:
    def __init__(self, redis):
        self.redis = redis
        self.ops = []

    def hset(self, *a, **kw):
        self.ops.append(lambda: self.redis.hset(*a, **kw))
        return self

    def rpush(self, *a, **kw):
        self.ops.append(lambda: self.redis.rpush(*a, **kw))
        return self

    def lrange(self, *a, **kw):
        self.ops.append(lambda: self.redis.lrange(*a, **kw))
        return self

    def delete(self, *a, **kw):
        self.ops.append(lambda: self.redis.delete(*a, **kw))
        return self

    def execute(self):
        return [op() for op in self.ops]


# ------------------------------------------------------------- pg store


def test_pg_store_roundtrip_with_fake():
    db = FakeDB()
    store = PostgresSessionStore("postgresql://fake", connect=lambda dsn: db)
    messages = [{"role": "user", "content": "hi"}]
    store.save("s1", messages)
    assert store.load("s1") == messages
    assert store.load("missing") is None
    store.append_events("s1", [{"ts": 1.0, "kind": "run_start"}])
    sqls = " ".join(c[1] for c in db.calls)
    assert "transcript_events" in sqls and "ON CONFLICT" in sqls


@needs_pg
def test_pg_store_integration():
    store = PostgresSessionStore(DATABASE_URL)
    messages = [{"role": "system", "content": "x"}, {"role": "user", "content": "y"}]
    store.save("pytest-session", messages, meta={"test": True})
    assert store.load("pytest-session") == messages
    store.append_events("pytest-session", [{"ts": 1.0, "kind": "run_start"}])
    # A second store instance (new connection) sees the same session.
    store2 = PostgresSessionStore(DATABASE_URL)
    assert store2.load("pytest-session") == messages
    store.close()
    store2.close()


# ---------------------------------------------------------------- memory


def test_file_memory_recall_ranks_by_overlap(tmp_path: Path):
    mem = FileMemory(tmp_path / "memory.jsonl")
    mem.remember("the user works on the Firmware team")
    mem.remember("the user drinks tea")
    assert mem.recall("which team does the user work on") == [
        "the user works on the Firmware team"
    ]
    assert mem.recall("unrelated zebra question") == []


def test_hash_embedder_deterministic_and_similar():
    emb = HashEmbedder()
    a = emb.embed("firmware team standup")
    assert a == emb.embed("firmware team standup")
    assert len(a) == emb.dim
    cos = sum(x * y for x, y in zip(a, emb.embed("firmware team lunch")))
    cos_far = sum(x * y for x, y in zip(a, emb.embed("zebra quantum banana")))
    assert cos > cos_far


def test_memory_tools_classification(tmp_path: Path):
    tools = {t.name: t for t in memory_tools(FileMemory(tmp_path / "m.jsonl"))}
    assert tools["recall"].read_only is True
    assert tools["remember"].read_only is False


@needs_pg
def test_pgvector_memory_integration():
    from prod_agent.memory import PgVectorMemory

    mem = PgVectorMemory(
        DATABASE_URL, embedder=HashEmbedder(), table="memories_pytest"
    )
    mem.remember("the user works on the Firmware team", "pytest")
    mem.remember("the user drinks green tea", "pytest")
    hits = mem.recall("which team does the user work on", k=1)
    assert hits == ["the user works on the Firmware team"]
    mem.close()


# ----------------------------------------------------------------- queue


def test_inprocess_queue_and_worker(tmp_path: Path):
    q = InProcessQueue()
    job = new_job("s1", "say hi")
    q.enqueue(job)
    assert q.get_result(job["id"])["status"] == "queued"

    def factory(j):
        return Agent(
            model=ScriptedModel([{"text": "hi there"}]),
            tools=builtin_tools(tmp_path),
            config=AgentConfig(mode="auto"),
            session_id=j["session_id"],
            steering_fn=lambda: q.pop_steering(j["session_id"]),
        )

    assert run_worker(q, factory, once=True, log=lambda m: None) == 1
    entry = q.get_result(job["id"])
    assert entry["status"] == "done"
    assert entry["result"]["text"] == "hi there"


def test_steering_reaches_running_agent(tmp_path: Path):
    q = InProcessQueue()
    q.steer("s1", "also mention the deadline")
    agent = Agent(
        model=ScriptedModel([{"text": "done"}]),
        tools=builtin_tools(tmp_path),
        config=AgentConfig(mode="auto"),
        session_id="s1",
        steering_fn=lambda: q.pop_steering("s1"),
    )
    agent.send("write the summary")
    contents = [m.get("content") or "" for m in agent.messages]
    assert any("[steering] also mention the deadline" in c for c in contents)
    assert "steering" in agent.trace.kinds()


def test_redis_queue_with_fake_client():
    q = RedisQueue("redis://fake", client=FakeRedis())
    job = new_job("s1", "hello")
    q.enqueue(job)
    assert q.get_result(job["id"])["status"] == "queued"
    got = q.dequeue(timeout=1)
    assert got["id"] == job["id"]
    assert q.get_result(job["id"])["status"] == "running"
    q.complete(job["id"], {"status": "ok", "text": "done"})
    entry = q.get_result(job["id"])
    assert entry["status"] == "done" and entry["result"]["text"] == "done"
    q.steer("s1", "note one")
    q.steer("s1", "note two")
    assert q.pop_steering("s1") == ["note one", "note two"]
    assert q.pop_steering("s1") == []


@needs_redis
def test_redis_queue_integration():
    q = RedisQueue(REDIS_URL, prefix="prod-agent-pytest")
    job = new_job("pytest-session", "ping")
    q.enqueue(job)
    got = q.dequeue(timeout=5)
    assert got["id"] == job["id"]
    q.complete(job["id"], {"status": "ok", "text": "pong"})
    assert q.get_result(job["id"])["result"]["text"] == "pong"
    q.steer("pytest-session", "steer-note")
    assert q.pop_steering("pytest-session") == ["steer-note"]


# ------------------------------------------------------- dispatch policy


def test_auto_approve_tier_skips_prompt(tmp_path: Path):
    registry = ToolRegistry(builtin_tools(tmp_path) + memory_tools(
        FileMemory(tmp_path / "m.jsonl")))
    prompts = []
    status, content, _ = execute_tool(
        registry, "remember", {"fact": "user likes tea"},
        approve=lambda n, a: prompts.append(n) or (False, "no"),
        mode="confirm", auto_approve=frozenset({"remember"}),
    )
    assert status == "ok" and prompts == []
    # A non-tiered write still prompts and can be denied.
    status, content, _ = execute_tool(
        registry, "write_file", {"path": "x.txt", "content": "y"},
        approve=lambda n, a: (False, "no"),
        mode="confirm", auto_approve=frozenset({"remember"}),
    )
    assert status == "denied"


# -------------------------------------------------------------------- mcp


def test_mcp_server_smoke(tmp_path: Path):
    """Spawn the MCP server over stdio: list tools, call read, write denied."""
    pytest.importorskip("mcp")
    (tmp_path / "note.txt").write_text("hello mcp", encoding="utf-8")
    src = Path(__file__).resolve().parent.parent / "src"

    async def run():
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "prod_agent", "mcp", "--workspace", str(tmp_path)],
            # Strip infra env: the smoke test must not touch real
            # Postgres/Redis just because the test runner has them set.
            env={k: v for k, v in os.environ.items()
                 if k not in ("DATABASE_URL", "REDIS_URL")} | {
                     "PYTHONPATH": str(src)},
        )
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools = {t.name: t for t in (await session.list_tools()).tools}
                assert tools["read_file"].annotations.read_only_hint is True
                assert tools["write_file"].annotations.read_only_hint is False
                r = await session.call_tool("read_file", {"path": "note.txt"})
                assert not r.is_error and "hello mcp" in r.content[0].text
                r = await session.call_tool(
                    "write_file", {"path": "x.txt", "content": "y"})
                assert r.is_error and "DENIED" in r.content[0].text
                r = await session.call_tool(
                    "run_shell", {"command": "rm -rf /"})
                assert r.is_error and "guardrail" in r.content[0].text

    asyncio.run(run())

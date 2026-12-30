"""Async runs: job queue + steering channel.

Synchronous request/response caps an agent service: runs take seconds to
minutes, clients disconnect, and deploys shouldn't kill in-flight work.
Service mode splits enqueue from execution:

- ``enqueue(job)`` returns a job id immediately; a worker process picks
  jobs up, runs the agent, and stores the result for polling.
- Steering: while a run is in flight, the user can push a message onto
  the session's steering list; the harness polls it before each model
  call (``Agent(steering_fn=...)``) and injects it as a user message.
  That is how "wait, also check X" reaches a running agent.

Backends, selected by ``REDIS_URL``: ``RedisQueue`` (raw redis-py, lists +
hashes — no Celery; the semantics we need fit in four commands) or
``InProcessQueue`` for single-node/dev. Same interface either way.

Delivery semantics, honestly: Redis list pop is at-most-once — a worker
that crashes mid-run loses the job (result stays ``running``). Production
would use a reliable-queue pattern (BRPOPLPUSH to a processing list +
ack) or a real broker; the interface here is where that swap happens.
"""

from __future__ import annotations

import json
import os
import queue as queue_module
import threading
import time
import uuid
from typing import Any, Callable, Protocol


def new_job(session_id: str, text: str, **extra: Any) -> dict[str, Any]:
    return {
        "id": uuid.uuid4().hex[:16],
        "session_id": session_id,
        "text": text,
        "enqueued_at": time.time(),
        **extra,
    }


class JobQueue(Protocol):
    def enqueue(self, job: dict[str, Any]) -> str: ...

    def dequeue(self, timeout: float = 5.0) -> dict[str, Any] | None: ...

    def complete(self, job_id: str, result: dict[str, Any]) -> None: ...

    def get_result(self, job_id: str) -> dict[str, Any] | None: ...

    def steer(self, session_id: str, text: str) -> None: ...

    def pop_steering(self, session_id: str) -> list[str]: ...


class InProcessQueue:
    """Single-node fallback: same semantics, no broker, no durability."""

    def __init__(self) -> None:
        self._jobs: queue_module.Queue[dict[str, Any]] = queue_module.Queue()
        self._results: dict[str, dict[str, Any]] = {}
        self._steering: dict[str, list[str]] = {}
        self._lock = threading.Lock()

    def enqueue(self, job: dict[str, Any]) -> str:
        with self._lock:
            self._results[job["id"]] = {"status": "queued", "job": job}
        self._jobs.put(job)
        return job["id"]

    def dequeue(self, timeout: float = 5.0) -> dict[str, Any] | None:
        try:
            job = self._jobs.get(timeout=timeout)
        except queue_module.Empty:
            return None
        with self._lock:
            self._results[job["id"]]["status"] = "running"
        return job

    def complete(self, job_id: str, result: dict[str, Any]) -> None:
        with self._lock:
            entry = self._results.setdefault(job_id, {})
            entry.update(status="done", result=result, finished_at=time.time())

    def get_result(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            entry = self._results.get(job_id)
            return dict(entry) if entry else None

    def steer(self, session_id: str, text: str) -> None:
        with self._lock:
            self._steering.setdefault(session_id, []).append(text)

    def pop_steering(self, session_id: str) -> list[str]:
        with self._lock:
            return self._steering.pop(session_id, [])


class RedisQueue:
    """Redis lists for jobs/steering, a hash per job for status+result."""

    def __init__(self, url: str, *, client: Any = None, prefix: str = "prod-agent") -> None:
        if client is None:
            try:
                import redis
            except ImportError as exc:
                raise RuntimeError(
                    "REDIS_URL is set but redis-py is not installed; "
                    'pip install "prod-agent[infra]"'
                ) from exc
            client = redis.Redis.from_url(url, decode_responses=True)
        self._r = client
        self._prefix = prefix

    def _jobs_key(self) -> str:
        return f"{self._prefix}:jobs"

    def _job_key(self, job_id: str) -> str:
        return f"{self._prefix}:job:{job_id}"

    def _steer_key(self, session_id: str) -> str:
        return f"{self._prefix}:steer:{session_id}"

    def enqueue(self, job: dict[str, Any]) -> str:
        pipe = self._r.pipeline()
        pipe.hset(self._job_key(job["id"]), mapping={
            "status": "queued",
            "job": json.dumps(job, ensure_ascii=False),
        })
        pipe.rpush(self._jobs_key(), json.dumps(job, ensure_ascii=False))
        pipe.execute()
        return job["id"]

    def dequeue(self, timeout: float = 5.0) -> dict[str, Any] | None:
        item = self._r.blpop(self._jobs_key(), timeout=max(1, int(timeout)))
        if item is None:
            return None
        job = json.loads(item[1])
        self._r.hset(self._job_key(job["id"]), "status", "running")
        return job

    def complete(self, job_id: str, result: dict[str, Any]) -> None:
        self._r.hset(self._job_key(job_id), mapping={
            "status": "done",
            "result": json.dumps(result, ensure_ascii=False),
            "finished_at": str(time.time()),
        })

    def get_result(self, job_id: str) -> dict[str, Any] | None:
        raw = self._r.hgetall(self._job_key(job_id))
        if not raw:
            return None
        entry: dict[str, Any] = {"status": raw.get("status", "unknown")}
        if "job" in raw:
            entry["job"] = json.loads(raw["job"])
        if "result" in raw:
            entry["result"] = json.loads(raw["result"])
        if "finished_at" in raw:
            entry["finished_at"] = float(raw["finished_at"])
        return entry

    def steer(self, session_id: str, text: str) -> None:
        self._r.rpush(self._steer_key(session_id), text)

    def pop_steering(self, session_id: str) -> list[str]:
        key = self._steer_key(session_id)
        pipe = self._r.pipeline()
        pipe.lrange(key, 0, -1)
        pipe.delete(key)
        messages, _ = pipe.execute()
        return list(messages)


def queue_from_env() -> JobQueue:
    url = os.environ.get("REDIS_URL")
    if url:
        return RedisQueue(url)
    return InProcessQueue()


def run_worker(
    job_queue: JobQueue,
    agent_factory: Callable[[dict[str, Any]], Any],
    *,
    once: bool = False,
    poll_timeout: float = 5.0,
    log: Callable[[str], None] = print,
) -> int:
    """Worker loop: dequeue -> build agent for the job -> run -> store result.

    ``agent_factory(job)`` returns a configured Agent (its steering_fn
    should read from this queue). Returns number of jobs processed.
    A failing job is recorded as an error result, never kills the worker.
    """
    processed = 0
    while True:
        job = job_queue.dequeue(timeout=poll_timeout)
        if job is None:
            if once:
                return processed
            continue
        log(f"worker: job {job['id']} session={job['session_id']}")
        try:
            agent = agent_factory(job)
            result = agent.send(job["text"])
            payload = {
                "status": result.status,
                "text": result.text,
                "turns": result.turns,
                "tokens": result.usage.total,
                "cost_usd": round(result.cost_usd, 6),
            }
        except Exception as exc:  # one bad job must not kill the worker
            payload = {"status": "error", "text": f"{type(exc).__name__}: {exc}"}
        job_queue.complete(job["id"], payload)
        processed += 1
        log(f"worker: job {job['id']} done status={payload['status']}")
        if once:
            return processed

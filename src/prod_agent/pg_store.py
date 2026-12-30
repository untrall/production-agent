"""Postgres session store: the multi-replica version of store.py.

Same contract as the SQLite ``SessionStore`` (save/load/close), selected by
``DATABASE_URL``. Two tables:

- ``sessions`` — one row per session: message list + metadata as JSONB.
  JSONB (not normalized message rows) because the harness always reads and
  writes the whole list; normalization buys queries we don't run and costs
  a join on every resume. The row is also the natural per-session lock
  unit if two workers ever race one conversation.
- ``transcript_events`` — append-only trace events, one row per event.
  This is the audit trail: messages get compacted, the transcript doesn't.

psycopg is imported lazily so the default (SQLite) install needs no
database driver. Install with ``pip install "prod-agent[infra]"``.
"""

from __future__ import annotations

import json
import time
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    created_at DOUBLE PRECISION NOT NULL,
    updated_at DOUBLE PRECISION NOT NULL,
    messages JSONB NOT NULL,
    meta JSONB NOT NULL DEFAULT '{}'::jsonb
);
CREATE TABLE IF NOT EXISTS transcript_events (
    id BIGSERIAL PRIMARY KEY,
    session_id TEXT NOT NULL,
    ts DOUBLE PRECISION NOT NULL,
    kind TEXT NOT NULL,
    event JSONB NOT NULL
);
CREATE INDEX IF NOT EXISTS transcript_events_session_idx
    ON transcript_events (session_id, id);
"""


class PostgresSessionStore:
    """SessionStore interface backed by Postgres (psycopg 3)."""

    def __init__(self, dsn: str, *, connect: Any = None) -> None:
        # ``connect`` is injectable for unit tests with a fake connection.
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
            cur.execute(SCHEMA)
        self._db.commit()

    def save(
        self,
        session_id: str,
        messages: list[dict[str, Any]],
        meta: dict[str, Any] | None = None,
    ) -> None:
        now = time.time()
        with self._db.cursor() as cur:
            cur.execute(
                """
                INSERT INTO sessions (id, created_at, updated_at, messages, meta)
                VALUES (%s, %s, %s, %s::jsonb, %s::jsonb)
                ON CONFLICT (id) DO UPDATE SET
                    updated_at = EXCLUDED.updated_at,
                    messages = EXCLUDED.messages,
                    meta = EXCLUDED.meta
                """,
                (
                    session_id,
                    now,
                    now,
                    json.dumps(messages, ensure_ascii=False),
                    json.dumps(meta or {}, ensure_ascii=False),
                ),
            )
        self._db.commit()

    def load(self, session_id: str) -> list[dict[str, Any]] | None:
        with self._db.cursor() as cur:
            cur.execute("SELECT messages FROM sessions WHERE id = %s", (session_id,))
            row = cur.fetchone()
        if row is None:
            return None
        messages = row[0]
        # psycopg returns JSONB already parsed; tolerate text from fakes.
        return json.loads(messages) if isinstance(messages, str) else messages

    def append_events(self, session_id: str, events: list[dict[str, Any]]) -> None:
        """Append trace events to the transcript table (audit trail)."""
        if not events:
            return
        with self._db.cursor() as cur:
            cur.executemany(
                "INSERT INTO transcript_events (session_id, ts, kind, event) "
                "VALUES (%s, %s, %s, %s::jsonb)",
                [
                    (
                        session_id,
                        float(e.get("ts", time.time())),
                        str(e.get("kind", "")),
                        json.dumps(e, ensure_ascii=False),
                    )
                    for e in events
                ],
            )
        self._db.commit()

    def close(self) -> None:
        self._db.close()

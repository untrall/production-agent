"""Session persistence: SQLite, so a session survives process restart.

In-memory message lists are fine for a demo and fatal for a product: deploys,
crashes, and multi-replica serving all kill them. The contract here is
minimal — save/load the message list plus metadata per session id — which is
exactly the seam where production swaps SQLite for Postgres/Redis without
touching the harness.
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any


class SessionStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(self.path)
        self._db.execute(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL,
                messages TEXT NOT NULL,
                meta TEXT NOT NULL DEFAULT '{}'
            )
            """
        )
        self._db.commit()

    def save(
        self,
        session_id: str,
        messages: list[dict[str, Any]],
        meta: dict[str, Any] | None = None,
    ) -> None:
        now = time.time()
        self._db.execute(
            """
            INSERT INTO sessions (id, created_at, updated_at, messages, meta)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                updated_at = excluded.updated_at,
                messages = excluded.messages,
                meta = excluded.meta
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
        row = self._db.execute(
            "SELECT messages FROM sessions WHERE id = ?", (session_id,)
        ).fetchone()
        return json.loads(row[0]) if row else None

    def close(self) -> None:
        self._db.close()


def store_from_env(sqlite_path: str | Path):
    """Postgres when DATABASE_URL is set, SQLite otherwise.

    The harness only sees save/load, so swapping backends is a deployment
    decision, not a code change — that was the point of the seam.
    """
    import os

    dsn = os.environ.get("DATABASE_URL")
    if dsn:
        from .pg_store import PostgresSessionStore

        return PostgresSessionStore(dsn)
    return SessionStore(sqlite_path)

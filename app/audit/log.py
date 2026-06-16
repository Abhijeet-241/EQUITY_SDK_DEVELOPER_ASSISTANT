"""SQLite audit log for approved agent actions."""

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from app.config import config


def _connect() -> sqlite3.Connection:
    config.AUDIT_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(config.AUDIT_DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def init_audit_db() -> None:
    with _connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS audit_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                action TEXT NOT NULL,
                title TEXT,
                goal TEXT,
                draft_path TEXT,
                status TEXT NOT NULL,
                details TEXT
            )
            """
        )
        conn.commit()


def log_action(
    action: str,
    status: str,
    title: Optional[str] = None,
    goal: Optional[str] = None,
    draft_path: Optional[str] = None,
    details: Optional[str] = None,
) -> int:
    init_audit_db()
    with _connect() as conn:
        cur = conn.execute(
            """
            INSERT INTO audit_log (created_at, action, title, goal, draft_path, status, details)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now(timezone.utc).isoformat(),
                action,
                title,
                goal,
                draft_path,
                status,
                details,
            ),
        )
        conn.commit()
        return int(cur.lastrowid or 0)


def list_recent(limit: int = 20) -> List[dict]:
    init_audit_db()
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM audit_log ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]

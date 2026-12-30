"""SQLite state persistence for CreditMorrow simulated case review queue."""

from __future__ import annotations

import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class QueueStorage:
    """Thread-safe SQLite store for simulated borrower review queue and audit decisions."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS review_cases (
                    borrower_id INTEGER PRIMARY KEY,
                    limit_bal_ntd REAL NOT NULL,
                    age INTEGER NOT NULL,
                    limit_tier TEXT NOT NULL,
                    max_delinquency_months INTEGER NOT NULL,
                    utilization_sep REAL NOT NULL,
                    calibrated_pd REAL NOT NULL,
                    ead_proxy_ntd REAL NOT NULL,
                    expected_loss_proxy_ntd REAL NOT NULL,
                    decision TEXT NOT NULL DEFAULT 'flagged',
                    reviewer TEXT,
                    note TEXT,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS review_audit_log (
                    audit_id TEXT PRIMARY KEY,
                    idempotency_key TEXT UNIQUE,
                    borrower_id INTEGER NOT NULL,
                    decision TEXT NOT NULL,
                    reviewer TEXT NOT NULL,
                    note TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    def seed_queue_if_empty(self, rows: list[dict[str, Any]]) -> int:
        with self._connect() as conn:
            cnt = int(conn.execute("SELECT COUNT(*) FROM review_cases").fetchone()[0])
            if cnt > 0:
                return cnt
            now = utc_now_iso()
            for r in rows:
                conn.execute(
                    """
                    INSERT INTO review_cases (
                        borrower_id, limit_bal_ntd, age, limit_tier, max_delinquency_months,
                        utilization_sep, calibrated_pd, ead_proxy_ntd, expected_loss_proxy_ntd,
                        decision, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'flagged', ?)
                    """,
                    (
                        int(r["borrower_id"]),
                        float(r["limit_bal_ntd"]),
                        int(r["age"]),
                        str(r["limit_tier"]),
                        int(r["max_delinquency_months"]),
                        float(r["utilization_sep"]),
                        float(r["calibrated_pd"]),
                        float(r["ead_proxy_ntd"]),
                        float(r["expected_loss_proxy_ntd"]),
                        now,
                    ),
                )
            return len(rows)

    def list_cases(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM review_cases ORDER BY expected_loss_proxy_ntd DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]

    def record_decision(
        self,
        borrower_id: int,
        decision: str,
        reviewer: str,
        note: str,
        idempotency_key: str | None = None,
    ) -> tuple[dict[str, Any] | None, bool]:
        now = utc_now_iso()
        with self._connect() as conn:
            existing = conn.execute("SELECT * FROM review_cases WHERE borrower_id = ?", (borrower_id,)).fetchone()
            if not existing:
                return None, False
            if idempotency_key:
                dup = conn.execute(
                    "SELECT * FROM review_audit_log WHERE idempotency_key = ?", (idempotency_key,)
                ).fetchone()
                if dup:
                    return dict(existing), False

            conn.execute(
                """
                UPDATE review_cases SET decision = ?, reviewer = ?, note = ?, updated_at = ?
                WHERE borrower_id = ?
                """,
                (decision, reviewer, note, now, borrower_id),
            )
            conn.execute(
                """
                INSERT INTO review_audit_log (audit_id, idempotency_key, borrower_id, decision, reviewer, note, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (f"aud-{uuid.uuid4().hex[:10]}", idempotency_key, borrower_id, decision, reviewer, note, now),
            )
            updated = conn.execute("SELECT * FROM review_cases WHERE borrower_id = ?", (borrower_id,)).fetchone()
            return dict(updated), True

    def list_audit_log(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM review_audit_log ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]

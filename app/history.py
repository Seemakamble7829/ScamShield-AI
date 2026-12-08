import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from app.config import HISTORY_DATABASE_PATH, STORE_INVESTIGATION_INPUTS
from app.schemas import InvestigationHistoryRecord


class InvestigationHistoryStore:
    """SQLite persistence for validated completed reports and minimal failures."""

    def __init__(
        self,
        database_path: str | Path = HISTORY_DATABASE_PATH,
        store_submitted_content: bool = STORE_INVESTIGATION_INPUTS,
    ):
        self.database_path = Path(database_path)
        self.store_submitted_content = store_submitted_content
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=5)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout = 5000")
        return connection

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        connection = self._connect()
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def _initialize(self) -> None:
        with self._connection() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS investigations (
                    investigation_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    investigation_type TEXT NOT NULL,
                    investigation_mode TEXT NOT NULL DEFAULT 'live_ai',
                    submitted_content TEXT,
                    risk_category TEXT NOT NULL,
                    risk_score REAL,
                    scam_category TEXT,
                    status TEXT NOT NULL CHECK (status = 'completed'),
                    report_data TEXT NOT NULL
                )
                """
            )
            columns = {
                row["name"]
                for row in connection.execute(
                    "PRAGMA table_info(investigations)"
                ).fetchall()
            }
            if "investigation_mode" not in columns:
                connection.execute(
                    "ALTER TABLE investigations ADD COLUMN "
                    "investigation_mode TEXT NOT NULL DEFAULT 'live_ai'"
                )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS investigation_failures (
                    investigation_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    investigation_type TEXT NOT NULL,
                    request_id TEXT NOT NULL,
                    error_type TEXT NOT NULL
                )
                """
            )

    def save_completed(
        self,
        *,
        investigation_id: str,
        timestamp: str,
        investigation_type: str,
        investigation_mode: str,
        submitted_content: str | None,
        risk_category: str,
        risk_score: float | None,
        scam_category: str | None,
        report_data: dict[str, Any],
    ) -> InvestigationHistoryRecord:
        stored_content = (
            submitted_content if self.store_submitted_content else None
        )
        record = InvestigationHistoryRecord(
            investigation_id=investigation_id,
            timestamp=timestamp,
            investigation_type=investigation_type,
            investigation_mode=investigation_mode,
            submitted_content=stored_content,
            risk_category=risk_category,
            risk_score=risk_score,
            scam_category=scam_category,
            status="completed",
            report_data=report_data,
        )
        serialized = json.dumps(report_data, ensure_ascii=False, allow_nan=False)
        with self._connection() as connection:
            connection.execute(
                """
                INSERT OR IGNORE INTO investigations (
                    investigation_id, timestamp, investigation_type,
                    investigation_mode, submitted_content, risk_category, risk_score,
                    scam_category, status, report_data
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.investigation_id,
                    record.timestamp,
                    record.investigation_type,
                    record.investigation_mode,
                    record.submitted_content,
                    record.risk_category,
                    record.risk_score,
                    record.scam_category,
                    record.status,
                    serialized,
                ),
            )
            row = connection.execute(
                "SELECT * FROM investigations WHERE investigation_id = ?",
                (investigation_id,),
            ).fetchone()
        if row is None:
            raise RuntimeError("Completed investigation was not persisted.")
        return self._record_from_row(row)

    def record_failure(
        self,
        *,
        investigation_id: str,
        investigation_type: str,
        request_id: str,
        error_type: str,
    ) -> None:
        with self._connection() as connection:
            connection.execute(
                """
                INSERT OR IGNORE INTO investigation_failures (
                    investigation_id, timestamp, investigation_type,
                    request_id, error_type
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    investigation_id,
                    datetime.now(timezone.utc).isoformat(),
                    investigation_type,
                    request_id,
                    error_type,
                ),
            )

    def list_completed(
        self,
        limit: int = 100,
        offset: int = 0,
    ) -> list[InvestigationHistoryRecord]:
        if not 1 <= limit <= 500 or offset < 0:
            raise ValueError("History pagination is outside the allowed range.")
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT * FROM investigations
                ORDER BY timestamp DESC, investigation_id DESC
                LIMIT ? OFFSET ?
                """,
                (limit, offset),
            ).fetchall()
        return [self._record_from_row(row) for row in rows]

    def get_completed(
        self,
        investigation_id: str,
    ) -> InvestigationHistoryRecord | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM investigations WHERE investigation_id = ?",
                (investigation_id,),
            ).fetchone()
        return self._record_from_row(row) if row is not None else None

    def delete_completed(self, investigation_id: str) -> bool:
        with self._connection() as connection:
            cursor = connection.execute(
                "DELETE FROM investigations WHERE investigation_id = ?",
                (investigation_id,),
            )
        return cursor.rowcount > 0

    def delete_all_completed(self) -> int:
        with self._connection() as connection:
            cursor = connection.execute("DELETE FROM investigations")
        return cursor.rowcount

    @staticmethod
    def _record_from_row(row: sqlite3.Row) -> InvestigationHistoryRecord:
        return InvestigationHistoryRecord(
            investigation_id=row["investigation_id"],
            timestamp=row["timestamp"],
            investigation_type=row["investigation_type"],
            investigation_mode=row["investigation_mode"],
            submitted_content=row["submitted_content"],
            risk_category=row["risk_category"],
            risk_score=row["risk_score"],
            scam_category=row["scam_category"],
            status=row["status"],
            report_data=json.loads(row["report_data"]),
        )

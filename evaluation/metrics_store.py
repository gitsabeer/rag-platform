"""
Persistence backends for online RAG request telemetry and user feedback.
"""

from datetime import datetime
import json
import logging
from pathlib import Path
import sqlite3
from typing import List, Optional, Protocol

from shared.telemetry import ModelUsage, RAGLogEntry, StageLatency

logger = logging.getLogger(__name__)


class MetricsStore(Protocol):
    def log_request(self, entry: RAGLogEntry) -> None:
        """Saves telemetry payload to the data warehouse/DB."""
        ...

    def update_feedback(
        self, request_id: str, feedback: int, notes: str | None = None
    ) -> None:
        """Asynchronously updates a log entry with user feedback."""
        ...


class LoggerMetricsStore(MetricsStore):
    """Logs metrics via Python logging (useful for lightweight local runs)."""

    def log_request(self, entry: RAGLogEntry) -> None:
        logger.info(f"RAG Request Finalized: {entry.model_dump_json()}")

    def update_feedback(
        self, request_id: str, feedback: int, notes: str | None = None
    ) -> None:
        logger.info(f"Feedback Updated [{request_id}]: score={feedback}, notes={notes}")


class SQLiteMetricsStore(MetricsStore):
    """
    Durable local SQLite MetricsStore for production-ready single-node or
    pre-warehouse telemetry persistence and offline evaluation dataset exports.
    """

    def __init__(self, db_path: str | Path = "logs/metrics.db"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS rag_metrics (
                    request_id TEXT PRIMARY KEY,
                    tenant_id TEXT,
                    user_id TEXT,
                    timestamp TEXT NOT NULL,
                    query TEXT NOT NULL,
                    retrieved_chunks_json TEXT NOT NULL,
                    final_answer TEXT,
                    latencies_json TEXT NOT NULL,
                    models_used_json TEXT NOT NULL,
                    user_feedback INTEGER,
                    feedback_notes TEXT
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_rag_metrics_tenant_ts ON rag_metrics (tenant_id, timestamp)"
            )

    def log_request(self, entry: RAGLogEntry) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO rag_metrics (
                    request_id, tenant_id, user_id, timestamp, query,
                    retrieved_chunks_json, final_answer, latencies_json,
                    models_used_json, user_feedback, feedback_notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry.request_id,
                    entry.tenant_id,
                    entry.user_id,
                    entry.timestamp.isoformat(),
                    entry.query,
                    json.dumps(entry.retrieved_chunks, default=str),
                    entry.final_answer,
                    json.dumps([l.model_dump() for l in entry.latencies]),
                    json.dumps([m.model_dump() for m in entry.models_used]),
                    entry.user_feedback,
                    entry.feedback_notes,
                ),
            )

    def update_feedback(
        self, request_id: str, feedback: int, notes: str | None = None
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE rag_metrics
                SET user_feedback = ?, feedback_notes = ?
                WHERE request_id = ?
                """,
                (feedback, notes, request_id),
            )

    def list_entries(
        self,
        limit: int = 500,
        tenant_id: Optional[str] = None,
        only_with_feedback: bool = False,
    ) -> List[RAGLogEntry]:
        clauses = []
        params: list = []
        if tenant_id:
            clauses.append("tenant_id = ?")
            params.append(tenant_id)
        if only_with_feedback:
            clauses.append("user_feedback IS NOT NULL")

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM rag_metrics {where_sql} ORDER BY timestamp DESC LIMIT ?"
        params.append(limit)

        entries: List[RAGLogEntry] = []
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()

        for row in rows:
            entries.append(
                RAGLogEntry(
                    request_id=row["request_id"],
                    tenant_id=row["tenant_id"],
                    user_id=row["user_id"],
                    timestamp=datetime.fromisoformat(row["timestamp"]),
                    query=row["query"],
                    retrieved_chunks=json.loads(row["retrieved_chunks_json"] or "[]"),
                    final_answer=row["final_answer"],
                    latencies=[
                        StageLatency(**x) for x in json.loads(row["latencies_json"] or "[]")
                    ],
                    models_used=[
                        ModelUsage(**x) for x in json.loads(row["models_used_json"] or "[]")
                    ],
                    user_feedback=row["user_feedback"],
                    feedback_notes=row["feedback_notes"],
                )
            )
        return entries

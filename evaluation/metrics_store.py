"""
Persistence backends for online RAG request telemetry and user feedback.

Supports:
  - SQLiteMetricsStore (default local durable store)
  - PostgresMetricsStore (production multi-replica store with connection pooling + JSONB)
  - LoggerMetricsStore (lightweight stdout logging)
"""

from datetime import datetime
import json
import logging
from pathlib import Path
import sqlite3
from typing import Any, List, Optional, Protocol

from config.settings import global_config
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

    def health_check(self) -> bool:
        """Returns True if the metrics store backend is healthy and reachable."""
        ...


class QueryableMetricsStore(MetricsStore, Protocol):
    def list_entries(
        self,
        limit: int = 500,
        tenant_id: Optional[str] = None,
        only_with_feedback: bool = False,
    ) -> List[RAGLogEntry]:
        ...


class LoggerMetricsStore(MetricsStore):
    """Logs metrics via Python logging (useful for lightweight local runs)."""

    def log_request(self, entry: RAGLogEntry) -> None:
        logger.info(f"RAG Request Finalized: {entry.model_dump_json()}")

    def update_feedback(
        self, request_id: str, feedback: int, notes: str | None = None
    ) -> None:
        logger.info(f"Feedback Updated [{request_id}]: score={feedback}, notes={notes}")

    def health_check(self) -> bool:
        return True

    def close(self) -> None:
        return None


def _parse_json_field(value: Any) -> Any:
    if isinstance(value, (list, dict)):
        return value
    if isinstance(value, str) and value.strip():
        return json.loads(value)
    return []


def _parse_timestamp(value: Any) -> datetime:
    if isinstance(value, datetime):
        return value
    return datetime.fromisoformat(str(value))


class SQLiteMetricsStore(MetricsStore):
    """
    Durable local SQLite MetricsStore for single-node telemetry persistence
    and offline evaluation dataset exports.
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

    def health_check(self) -> bool:
        try:
            with self._connect() as conn:
                conn.execute("SELECT 1").fetchone()
            return True
        except Exception as exc:
            logger.warning(f"SQLiteMetricsStore health check failed: {exc}")
            return False

    def close(self) -> None:
        return None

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
                    timestamp=_parse_timestamp(row["timestamp"]),
                    query=row["query"],
                    retrieved_chunks=_parse_json_field(row["retrieved_chunks_json"]),
                    final_answer=row["final_answer"],
                    latencies=[
                        StageLatency(**x) for x in _parse_json_field(row["latencies_json"])
                    ],
                    models_used=[
                        ModelUsage(**x) for x in _parse_json_field(row["models_used_json"])
                    ],
                    user_feedback=row["user_feedback"],
                    feedback_notes=row["feedback_notes"],
                )
            )
        return entries


class PostgresMetricsStore(MetricsStore):
    """
    Production PostgreSQL MetricsStore using psycopg3 ConnectionPool and JSONB columns.
    Safe for multi-replica FastAPI deployments behind a load balancer.
    """

    def __init__(
        self,
        database_url: str,
        min_size: int = 1,
        max_size: int = 10,
        pool: Optional[Any] = None,
        auto_init_schema: bool = True,
    ):
        if not database_url and pool is None:
            raise ValueError(
                "DATABASE_URL must be configured when METRICS_STORE_BACKEND='postgres'."
            )

        self.database_url = database_url
        if pool is not None:
            self._pool = pool
        else:
            try:
                from psycopg.rows import dict_row
                from psycopg_pool import ConnectionPool
            except ImportError as exc:
                raise ImportError(
                    "psycopg[binary,pool] is required for PostgresMetricsStore. "
                    "Install it with: pip install 'psycopg[binary,pool]'"
                ) from exc

            self._pool = ConnectionPool(
                conninfo=database_url,
                min_size=min_size,
                max_size=max_size,
                open=True,
                kwargs={"row_factory": dict_row},
            )

        if auto_init_schema:
            self._init_schema()

    def _init_schema(self) -> None:
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS rag_metrics (
                        request_id TEXT PRIMARY KEY,
                        tenant_id TEXT,
                        user_id TEXT,
                        timestamp TIMESTAMPTZ NOT NULL,
                        query TEXT NOT NULL,
                        retrieved_chunks JSONB NOT NULL DEFAULT '[]'::jsonb,
                        final_answer TEXT,
                        latencies JSONB NOT NULL DEFAULT '[]'::jsonb,
                        models_used JSONB NOT NULL DEFAULT '[]'::jsonb,
                        user_feedback INTEGER,
                        feedback_notes TEXT
                    )
                    """
                )
                cur.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_rag_metrics_tenant_ts
                    ON rag_metrics (tenant_id, timestamp DESC)
                    """
                )
                cur.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_rag_metrics_feedback
                    ON rag_metrics (tenant_id, timestamp DESC)
                    WHERE user_feedback IS NOT NULL
                    """
                )
            conn.commit()

    def health_check(self) -> bool:
        try:
            with self._pool.connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT 1")
                    cur.fetchone()
            return True
        except Exception as exc:
            logger.warning(f"PostgresMetricsStore health check failed: {exc}")
            return False

    def close(self) -> None:
        if self._pool is not None and hasattr(self._pool, "close"):
            self._pool.close()

    def log_request(self, entry: RAGLogEntry) -> None:
        sql = """
            INSERT INTO rag_metrics (
                request_id, tenant_id, user_id, timestamp, query,
                retrieved_chunks, final_answer, latencies,
                models_used, user_feedback, feedback_notes
            ) VALUES (
                %s, %s, %s, %s, %s,
                %s::jsonb, %s, %s::jsonb,
                %s::jsonb, %s, %s
            )
            ON CONFLICT (request_id) DO UPDATE SET
                tenant_id = EXCLUDED.tenant_id,
                user_id = EXCLUDED.user_id,
                timestamp = EXCLUDED.timestamp,
                query = EXCLUDED.query,
                retrieved_chunks = EXCLUDED.retrieved_chunks,
                final_answer = EXCLUDED.final_answer,
                latencies = EXCLUDED.latencies,
                models_used = EXCLUDED.models_used,
                user_feedback = COALESCE(EXCLUDED.user_feedback, rag_metrics.user_feedback),
                feedback_notes = COALESCE(EXCLUDED.feedback_notes, rag_metrics.feedback_notes)
        """
        params = (
            entry.request_id,
            entry.tenant_id,
            entry.user_id,
            entry.timestamp,
            entry.query,
            json.dumps(entry.retrieved_chunks, default=str),
            entry.final_answer,
            json.dumps([l.model_dump() for l in entry.latencies]),
            json.dumps([m.model_dump() for m in entry.models_used]),
            entry.user_feedback,
            entry.feedback_notes,
        )
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
            conn.commit()

    def update_feedback(
        self, request_id: str, feedback: int, notes: str | None = None
    ) -> None:
        sql = """
            UPDATE rag_metrics
            SET user_feedback = %s, feedback_notes = %s
            WHERE request_id = %s
        """
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (feedback, notes, request_id))
            conn.commit()

    def list_entries(
        self,
        limit: int = 500,
        tenant_id: Optional[str] = None,
        only_with_feedback: bool = False,
    ) -> List[RAGLogEntry]:
        clauses = []
        params: list[Any] = []
        if tenant_id:
            clauses.append("tenant_id = %s")
            params.append(tenant_id)
        if only_with_feedback:
            clauses.append("user_feedback IS NOT NULL")

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT request_id, tenant_id, user_id, timestamp, query,
                   retrieved_chunks, final_answer, latencies, models_used,
                   user_feedback, feedback_notes
            FROM rag_metrics
            {where_sql}
            ORDER BY timestamp DESC
            LIMIT %s
        """
        params.append(limit)

        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, tuple(params))
                rows = cur.fetchall()

        entries: List[RAGLogEntry] = []
        for row in rows:
            entries.append(
                RAGLogEntry(
                    request_id=row["request_id"],
                    tenant_id=row["tenant_id"],
                    user_id=row["user_id"],
                    timestamp=_parse_timestamp(row["timestamp"]),
                    query=row["query"],
                    retrieved_chunks=_parse_json_field(row["retrieved_chunks"]),
                    final_answer=row["final_answer"],
                    latencies=[
                        StageLatency(**x) for x in _parse_json_field(row["latencies"])
                    ],
                    models_used=[
                        ModelUsage(**x) for x in _parse_json_field(row["models_used"])
                    ],
                    user_feedback=row["user_feedback"],
                    feedback_notes=row["feedback_notes"],
                )
            )
        return entries


def build_metrics_store(
    backend: Optional[str] = None,
    database_url: Optional[str] = None,
    db_path: Optional[str] = None,
) -> MetricsStore:
    selected = (backend or global_config.metrics_store_backend or "sqlite").lower().strip()
    if selected == "postgres":
        resolved_url = (
            database_url if database_url is not None else global_config.database_url
        )
        return PostgresMetricsStore(
            database_url=resolved_url,
            min_size=global_config.postgres_pool_min_size,
            max_size=global_config.postgres_pool_max_size,
        )
    if selected == "sqlite":
        return SQLiteMetricsStore(db_path=db_path or global_config.metrics_db_path)
    return LoggerMetricsStore()

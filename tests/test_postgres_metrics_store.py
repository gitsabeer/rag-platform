"""
Tests for Phase 4 — PostgreSQL MetricsStore:
- Schema & index initialization (JSONB + TIMESTAMPTZ)
- Idempotent ON CONFLICT upsert (log_request) and feedback updates
- Filtered list_entries() & seamless dataset_builder JSONL export
- health_check() and FastAPI GET /ready returning 503 when DB is unhealthy
- build_metrics_store() validation when DATABASE_URL is missing
"""

from datetime import datetime, timezone
import json
from pathlib import Path
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
import pytest

from app.api.routes_feedback import get_metrics_store
from app.api.routes_rag import get_rag_graph
from app.main import app
from evaluation.dataset_builder import build_eval_dataset
from evaluation.metrics_store import PostgresMetricsStore, build_metrics_store
from shared.telemetry import ModelUsage, RAGLogEntry, StageLatency


def _make_fake_pool(rows_to_return: list[dict] | None = None):
    fake_cursor = MagicMock()
    fake_cursor.fetchall.return_value = rows_to_return or []
    fake_cursor.fetchone.return_value = {"?column?": 1}

    fake_conn = MagicMock()
    fake_conn.cursor.return_value.__enter__.return_value = fake_cursor

    fake_pool = MagicMock()
    fake_pool.connection.return_value.__enter__.return_value = fake_conn
    return fake_pool, fake_conn, fake_cursor


def test_postgres_metrics_store_schema_upsert_feedback_and_list(tmp_path: Path):
    now = datetime.now(timezone.utc)
    fake_rows = [
        {
            "request_id": "req-1",
            "tenant_id": "acme",
            "user_id": "u1",
            "timestamp": now,
            "query": "What is our uptime SLA?",
            "retrieved_chunks": [{"text": "Our Enterprise SLA is 99.99% uptime."}],
            "final_answer": "Enterprise SLA guarantees 99.99% uptime.",
            "latencies": [{"stage_name": "retrieval", "duration_ms": 14.2}],
            "models_used": [{"stage": "generation", "model_name": "gemini-2.0-flash"}],
            "user_feedback": 1,
            "feedback_notes": "Accurate",
        }
    ]
    fake_pool, fake_conn, fake_cursor = _make_fake_pool(rows_to_return=fake_rows)

    store = PostgresMetricsStore(
        database_url="postgresql://rag:rag@localhost:5432/rag_metrics",
        pool=fake_pool,
    )

    # 1. Verify CREATE TABLE + indexes executed on init
    executed_sqls = [call.args[0] for call in fake_cursor.execute.call_args_list]
    assert any("CREATE TABLE IF NOT EXISTS rag_metrics" in sql and "JSONB" in sql for sql in executed_sqls)
    assert any("idx_rag_metrics_tenant_ts" in sql for sql in executed_sqls)
    assert any("idx_rag_metrics_feedback" in sql for sql in executed_sqls)

    # 2. Verify log_request uses ON CONFLICT upsert with JSONB payloads
    entry = RAGLogEntry(
        request_id="req-1",
        tenant_id="acme",
        user_id="u1",
        query="What is our uptime SLA?",
        retrieved_chunks=[{"text": "Our Enterprise SLA is 99.99% uptime."}],
        final_answer="Enterprise SLA guarantees 99.99% uptime.",
        latencies=[StageLatency(stage_name="retrieval", duration_ms=14.2)],
        models_used=[ModelUsage(stage="generation", model_name="gemini-2.0-flash")],
    )
    store.log_request(entry)
    upsert_sql, upsert_params = fake_cursor.execute.call_args.args
    assert "ON CONFLICT (request_id) DO UPDATE" in upsert_sql
    assert upsert_params[0] == "req-1"
    assert json.loads(upsert_params[5]) == [{"text": "Our Enterprise SLA is 99.99% uptime."}]

    # 3. Verify update_feedback SQL
    store.update_feedback("req-1", feedback=1, notes="Accurate")
    upd_sql, upd_params = fake_cursor.execute.call_args.args
    assert "UPDATE rag_metrics" in upd_sql
    assert upd_params == (1, "Accurate", "req-1")

    # 4. Verify list_entries & dataset_builder compatibility
    entries = store.list_entries(limit=10, tenant_id="acme", only_with_feedback=True)
    assert len(entries) == 1
    assert entries[0].request_id == "req-1"
    assert entries[0].latencies[0].stage_name == "retrieval"
    assert entries[0].models_used[0].model_name == "gemini-2.0-flash"

    out_jsonl = tmp_path / "pg_eval.jsonl"
    samples = build_eval_dataset(store, out_jsonl, tenant_id="acme", only_with_feedback=True)
    assert len(samples) == 1
    assert samples[0].question == "What is our uptime SLA?"
    assert out_jsonl.exists()

    # 5. Health check and pool close
    assert store.health_check() is True
    store.close()
    fake_pool.close.assert_called_once()


def test_postgres_metrics_store_requires_database_url():
    with pytest.raises(ValueError, match="DATABASE_URL"):
        build_metrics_store(backend="postgres", database_url="")


def test_readiness_endpoint_returns_503_when_metrics_store_unhealthy():
    fake_graph = MagicMock()
    unhealthy_store = MagicMock()
    unhealthy_store.health_check.return_value = False

    app.dependency_overrides[get_rag_graph] = lambda: fake_graph
    app.dependency_overrides[get_metrics_store] = lambda: unhealthy_store

    try:
        with TestClient(app) as client:
            resp = client.get("/ready")
            assert resp.status_code == 503
            assert resp.json()["error"] == "service_unavailable"

            unhealthy_store.health_check.return_value = True
            ok = client.get("/ready")
            assert ok.status_code == 200
            assert ok.json() == {"status": "ready"}
    finally:
        app.dependency_overrides.clear()

# `observability` — Tracing, Metrics & Dashboards

The `observability` module provides stage latency timing and optional **OpenTelemetry** span instrumentation across the API Gateway, LangGraph orchestrator, and Retrieval Service.

---

## Files

| File | Description |
| :--- | :--- |
| `tracing.py` | Implements `StageTimer`, `trace_stage(name, attributes)`, and `configure_otel(service_name, otlp_endpoint, fastapi_app)` (OTLP trace export + FastAPI auto-instrumentation when OpenTelemetry SDK packages are installed). |
| `metrics.py` | Thread-safe Prometheus exposition registry (`RAGMetricsRegistry` / `metrics_registry`) tracking `rag_requests_total`, `rag_tokens_total` (per tenant & model), `rag_request_duration_ms` (P50/P95/P99 latency histogram), `rag_retrieval_confidence`, and `rag_feedback_total`, plus `estimate_tokens` and `compute_percentile`. |
| `__init__.py` | Re-exports `StageTimer` and `trace_stage`. |

---

## Related Telemetry & Endpoints

- [`../app/api/routes_observability.py`](../app/api/routes_observability.py) — Exposes `GET /metrics` (Prometheus text), `GET /audit/logs` (PII-safe retrieval access audit trail), and `GET /audit/usage` (per-tenant token usage & P50/P95 latency summary).
- [`../shared/telemetry.py`](../shared/telemetry.py) — `RAGLogEntry`, `StageLatency`, `ModelUsage` (with `prompt_tokens`, `completion_tokens`, `total_tokens`), and `RAGTelemetryHandler`.
- [`../evaluation/metrics_store.py`](../evaluation/metrics_store.py) — `PostgresMetricsStore` & `SQLiteMetricsStore` persisting captured latencies, token accounting, and feedback.
- [`../infra/monitoring/`](../infra/monitoring/prometheus.yml) — Self-hosted Prometheus + Grafana OSS (`docker compose --profile monitoring up -d`) with auto-provisioned **RAG Platform — Observability & Token Usage** dashboard at `http://localhost:3000`.

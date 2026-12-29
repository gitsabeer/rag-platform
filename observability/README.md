# `observability` — Tracing, Metrics & Dashboards

The `observability` module provides stage latency timing and optional **OpenTelemetry** span instrumentation across the API Gateway, LangGraph orchestrator, and Retrieval Service.

---

## Files

| File | Description |
| :--- | :--- |
| `tracing.py` | Implements `StageTimer` and `trace_stage(name, attributes)` context manager. Emits OpenTelemetry spans when `opentelemetry-api` is installed and records stage durations (ms) into `RAGLogEntry` via `app/main.py` and `rag_graph` nodes. |
| `__init__.py` | Re-exports `StageTimer` and `trace_stage`. |

---

## Related Telemetry

- [`../shared/telemetry.py`](../shared/telemetry.py) — `RAGLogEntry`, `StageLatency`, `ModelUsage`, and `RAGTelemetryHandler`.
- [`../evaluation/metrics_store.py`](../evaluation/metrics_store.py) — `SQLiteMetricsStore` persisting captured latencies and model usage.

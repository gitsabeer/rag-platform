# `tests` — Automated Test Suite

Automated unit and API integration tests powered by `pytest`.

---

## Test Files

| File | Coverage |
| :--- | :--- |
| `test_p1_production.py` | Weaviate v4 upsert & recursive ACL (`$or`/`$in`) filters, OpenSearch structured object metadata mapping, Reciprocal Rank Fusion (RRF), PII redaction, input/output guardrails, API-key authentication enforcement, `/health` & `/ready` probes, and PII-safe telemetry logging. |
| `test_p2_production.py` | Clean HTML parsing, PDF per-page markers + scanned-page Vision LLM fallback + chunk page propagation, `SQLiteMetricsStore`, JSONL `dataset_builder`, offline `ragas_runner` evaluation, `watch_changes` incremental ingestion, real `summarize` graph path, and stage latency/model telemetry capture. |

---

## Running Tests

```bash
cd rag-platform
pytest -v
```

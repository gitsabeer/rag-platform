# `evaluation` — Quality Evaluation & Telemetry Persistence

The `evaluation` module implements the online/offline quality feedback loop: persisting request telemetry and user feedback from live API traffic, building curated evaluation datasets from production logs, and running automated RAG evaluation metrics (e.g., RAGAS).

---

## Directory Structure

```text
evaluation/
├── metrics_store.py    # MetricsStore protocol, SQLiteMetricsStore (durable), & LoggerMetricsStore
├── dataset_builder.py  # Exports PII-redacted JSONL evaluation datasets from SQLiteMetricsStore
└── ragas_runner.py     # Offline RAG evaluation runner (faithfulness, answer relevance, context coverage)
```

---

## Components

### `metrics_store.py` (Implemented)

Defines the persistence contract injected via `app/api/routes_feedback.py`:

- **`MetricsStore(Protocol)`** — `log_request(entry)` and `update_feedback(request_id, feedback, notes)`.
- **`SQLiteMetricsStore`** *(default)* — Persists `RAGLogEntry` records and feedback updates to `global_config.metrics_db_path` (`logs/metrics.db`) with `list_entries(limit, tenant_id, only_with_feedback)`.
- **`LoggerMetricsStore`** — Lightweight logger backend (`METRICS_STORE_BACKEND=logger`).

### `dataset_builder.py` (Implemented)

Exports persisted telemetry logs into PII-redacted JSONL evaluation sets:

```bash
python -m evaluation.dataset_builder --output logs/eval_dataset.jsonl --only_with_feedback
```

### `ragas_runner.py` (Implemented)

Scores exported JSONL datasets for `faithfulness`, `answer_relevance`, and `context_coverage` and writes an optional JSON report:

```bash
python -m evaluation.ragas_runner logs/eval_dataset.jsonl --output logs/eval_report.json
```

---

## Usage (`SQLiteMetricsStore`)

```python
from evaluation.metrics_store import SQLiteMetricsStore
from shared.telemetry import RAGLogEntry

store = SQLiteMetricsStore(db_path="logs/metrics.db")
entry = RAGLogEntry(tenant_id="default", query="How does hybrid retrieval work?", final_answer="...")
store.log_request(entry)
store.update_feedback(request_id=entry.request_id, feedback=1, notes="Accurate answer")
```

---

## Planned Next Steps

- Add distributed warehouse `MetricsStore` adapters (PostgreSQL / ClickHouse / OpenSearch) for multi-replica deployments.
- Integrate `ragas_runner.py` with full LLM-as-judge RAGAS metrics and CI/CD regression gates.

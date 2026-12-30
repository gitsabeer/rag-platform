# `evaluation` — Quality Evaluation & Telemetry Persistence

The `evaluation` module implements the online/offline quality feedback loop: persisting request telemetry and user feedback from live API traffic, building curated evaluation datasets from production logs, and running automated RAG evaluation metrics (e.g., RAGAS).

---

## Directory Structure

```text
evaluation/
├── metrics_store.py    # MetricsStore protocol, PostgresMetricsStore, SQLiteMetricsStore, & LoggerMetricsStore
├── dataset_builder.py  # Exports PII-redacted JSONL evaluation datasets from SQLite or PostgreSQL
└── ragas_runner.py     # Offline RAG evaluation runner (faithfulness, answer relevance, context coverage)
```

---

## Components

### `metrics_store.py` (Implemented)

Defines the persistence contract injected via `app/api/routes_feedback.py` (`build_metrics_store()`):

- **`MetricsStore(Protocol)`** — `log_request(entry)`, `update_feedback(request_id, feedback, notes)`, and `health_check()` (wired into `GET /ready`).
- **`PostgresMetricsStore`** *(production multi-replica)* — Uses `psycopg_pool.ConnectionPool`, `TIMESTAMPTZ`, `JSONB` columns, `(tenant_id, timestamp DESC)` indexes, idempotent `ON CONFLICT` upserts, and `list_entries(...)`. Enabled with `METRICS_STORE_BACKEND=postgres` and `DATABASE_URL`.
- **`SQLiteMetricsStore`** *(default local)* — Persists `RAGLogEntry` records and feedback updates to `global_config.metrics_db_path` (`logs/metrics.db`) with `list_entries(limit, tenant_id, only_with_feedback)`.
- **`LoggerMetricsStore`** — Lightweight logger backend (`METRICS_STORE_BACKEND=logger`).

### `dataset_builder.py` (Implemented)

Exports persisted telemetry logs (from either SQLite or PostgreSQL) into PII-redacted JSONL evaluation sets:

```bash
# From SQLite (default)
python -m evaluation.dataset_builder --output logs/eval_dataset.jsonl --only_with_feedback

# From PostgreSQL
python -m evaluation.dataset_builder --backend postgres --database_url postgresql://rag:rag@localhost:5432/rag_metrics --output logs/eval_dataset.jsonl
```

### `ragas_runner.py` (Implemented)

Scores exported JSONL datasets across three modes (`heuristic`, `llm_judge`, or optional `ragas`) measuring `faithfulness`, `answer_relevance`, `context_coverage`, `retrieval_precision`, and `hallucination_rate`, with CI/CD quality gates (exits non-zero on failure):

```bash
# Offline zero-cost heuristic mode
python -m evaluation.ragas_runner logs/eval_dataset.jsonl --output logs/eval_report.json

# LLM-as-a-judge mode with CI regression gates
python -m evaluation.ragas_runner logs/eval_dataset.jsonl \
  --mode llm_judge \
  --min_faithfulness 0.75 \
  --max_hallucination_rate 0.25 \
  --output logs/eval_report.json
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

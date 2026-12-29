# `shared` — Cross-Cutting Utilities & Telemetry

The `shared` module contains reusable infrastructure utilities shared across the API gateway, RAG orchestrator, retrieval service, ingestion pipeline, and evaluation modules.

---

## Directory Structure

```text
shared/
├── telemetry.py    # RAGLogEntry models & RAGTelemetryHandler (LangChain callback)
├── logger_util.py  # Colored console + rotating text & JSON file logging + timing decorator
├── security.py     # PII/secret redaction (redact_pii, redact_structure) & constant-time comparison
├── memory.py       # Multi-tenant Redis/Valkey + in-memory ConversationMemoryStore for session_id history
├── constants.py    # Placeholder for platform-wide constants
├── types.py        # Placeholder for shared type aliases
└── utils.py        # Placeholder for general helper functions
```

---

## Implemented Components

### 1. Request Telemetry (`telemetry.py`)

Provides automatic, non-intrusive telemetry capture for LangChain/LangGraph executions:

- **Models:**
  - `StageLatency(stage_name, duration_ms)` — Tracks per-stage execution timing.
  - `ModelUsage(stage, model_name)` — Records which LLM models were invoked per stage.
  - `RAGLogEntry` — Full request record (`request_id`, `tenant_id`, `user_id`, `timestamp`, `query`, `retrieved_chunks`, `final_answer`, `latencies`, `models_used`, `user_feedback`, `feedback_notes`).
- **`RAGTelemetryHandler(BaseCallbackHandler)`** — Passed via `config={"callbacks": [handler]}` to graph execution and explicitly populated by `app/main.py`:
  - `record_stage(stage_name, duration_ms)` / `record_model(stage, model_name)` — Records explicit stage latencies (`total_request`, `retrieval`, `llm_generation`) and models used from custom non-LangChain clients.
  - `on_chain_start` / `on_chain_end`, `on_llm_start` / `on_llm_end`, `on_retriever_start` / `on_retriever_end` — LangChain callback hooks.

### 2. Structured Logging (`logger_util.py`)

Provides `get_logger(name: str)` and `@log_timing(logger, label="operation")`:

- **Console Handler (`INFO+`):** Human-readable colored output via `ColorFormatter` (uses `colorama` when installed).
- **Rotating Plain-Text File (`DEBUG+`):** Writes to `logs/app.log` (5 MB max size, 5 backups).
- **Rotating Structured JSON File (`INFO+`):** Writes timezone-aware UTC JSON lines (`timestamp`, `level`, `logger`, `message`, `module`, `line`) via `JsonFormatter` to `logs/app.json` (5 MB max size, 5 backups).
- **`log_timing` Decorator:** Logs execution duration in seconds for wrapped synchronous functions.

### 3. Security & PII Redaction (`security.py`)

- `redact_pii(text)` — Masks emails, phone numbers, US SSNs, card numbers, Bearer tokens, and OpenAI/Google API keys.
- `redact_structure(data)` — Recursively redacts strings inside nested dicts/lists (used before persisting `RAGLogEntry` to `MetricsStore`).
- `constant_time_equals(a, b)` — Constant-time `hmac.compare_digest` secret verification used by `app/core/auth.py`.

---

## Usage Examples

```python
from shared.logger_util import get_logger, log_timing

logger = get_logger(__name__)

@log_timing(logger, label="chunk_processing")
def process():
    logger.info("Processing chunks...")
```

```python
from shared.telemetry import RAGTelemetryHandler

handler = RAGTelemetryHandler(tenant_id="acme", user_id="u_123")
final_state = await rag_graph.ainvoke({"query": "..."}, config={"callbacks": [handler]})
entry = handler.log_entry
```

---

## Planned Next Steps

- Add chunk-level access audit logging helpers to `security.py`.
- Consolidate shared enums, constants, and type aliases into `constants.py` and `types.py`.

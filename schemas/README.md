# `schemas` — Shared API & Domain Contracts

The `schemas` module holds HTTP API DTOs and authentication context schemas, cleanly separated from internal LLM Gateway and retrieval models.

---

## Files

| File | Description |
| :--- | :--- |
| `api.py` | Defines `AuthContext`, `APIChatRequest`, `APIChatResponse`, and `FeedbackRequest` used by `app/main.py`, `app/api/routes_rag.py`, and `app/core/auth.py`. |
| `__init__.py` | Re-exports all API schema classes. |

---

## Related Models

- [`../retrieval/models.py`](../retrieval/models.py) — Ingestion documents (`RawDocument`, `ParsedDocument`, `Chunk`, `RAGChunk`), retrieval/rerank models, and LLM Gateway contracts (`ChatMessage`, `ChatRequest`, `ChatResponse`, `EmbeddingRequest`, `EmbeddingResponse`, `VisionRequest`, `VisionResponse`).
- [`../shared/telemetry.py`](../shared/telemetry.py) — Request telemetry models (`RAGLogEntry`, `StageLatency`, `ModelUsage`).

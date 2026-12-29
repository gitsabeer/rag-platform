# `app` — API Gateway

The `app` module provides the public HTTP interface for the RAG platform using **FastAPI**. It wires together the LLM Gateway, Hybrid Retriever, Prompt Registry, LangGraph orchestrator, and asynchronous request telemetry/feedback logging.

---

## Directory Structure

```text
app/
├── main.py                  # FastAPI application entrypoint & dependency wiring
├── api/
│   ├── routes_rag.py        # Alternative APIRouter for /rag/query (not yet mounted)
│   └── routes_feedback.py   # Planned feedback router (placeholder)
└── core/
    ├── auth.py              # Planned authentication / tenant context middleware (placeholder)
    ├── config.py            # Planned API-specific settings (placeholder; see config/settings.py)
    ├── errors.py            # Planned custom HTTP exception handlers (placeholder)
    └── logging.py           # Planned FastAPI logging setup (placeholder; see shared/logger_util.py)
```

---

## Active Endpoints

| Method | Path | Request Model | Response Model | Description |
| :--- | :--- | :--- | :--- | :--- |
| `GET` | `/health` | — | `{"status": "ok"}` | Liveness health check (`app/main.py`). |
| `POST` | `/chat` | `APIChatRequest` | `APIChatResponse` | Invokes `rag_graph.ainvoke(...)` with tenant/user context (`X-Tenant-Id`, `X-User-Id`, `X-User-Groups` or body overrides), telemetry callback, and async `MetricsStore` logging (`app/main.py`). |
| `POST` | `/rag/query` | `APIChatRequest` | Graph state dict | Mounted via `app/api/routes_rag.py` with `AuthContext` injection from `app/core/auth.py`. |
| `POST` | `/feedback` | `FeedbackRequest` | JSON status object | Asynchronously records user feedback (`feedback` score and optional `notes`) for a prior `request_id` (`app/main.py`). |

---

## Dependency Initialization

`get_rag_graph()` in `app/api/routes_rag.py` lazily initializes and caches (via `@lru_cache`) the configured `LLMGateway`, `HybridRetriever`, `PromptRegistry`, and compiled LangGraph workflow on first request—allowing clean startup and FastAPI `dependency_overrides` in tests.

---

## Running Locally

From `rag-platform/`:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

---

## Remaining TODOs

- Replace header-based default auth in `app/core/auth.py` with JWT/OIDC token verification in production.
- Implement `app/core/errors.py`, `app/core/logging.py`, and `app/api/routes_feedback.py`.

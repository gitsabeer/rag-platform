# `app` — API Gateway

The `app` module provides the public HTTP interface for the RAG platform using **FastAPI**. It wires together authentication, input/output guardrails, structured error handling, the LangGraph orchestrator (executed off the event loop via threadpool), stage latency/model telemetry, PII-safe logging, and asynchronous feedback persistence.

---

## Directory Structure

```text
app/
├── main.py                  # FastAPI entrypoint, lifespan, /, /health, /ready, /chat, /chat/stream, router mounting
├── static/
│   └── index.html           # Built-in Web Chat UI (SSE streaming, citations, feedback, drag-and-drop upload)
├── api/
│   ├── routes_rag.py        # Mounted APIRouter for /rag/query & lazy cached get_rag_graph()
│   ├── routes_ingest.py     # Mounted APIRouter for /ingest/upload & /ingest/supported-types
│   └── routes_feedback.py   # Mounted APIRouter for /feedback & get_metrics_store()
└── core/
    ├── auth.py              # API-key / Bearer / JWT OIDC verification & AuthContext extraction
    ├── rate_limit.py        # Per-tenant Redis/Valkey rate limiter (with in-memory fallback & 429 headers)
    ├── errors.py            # Custom RAGPlatformError classes (400/401/429/503) & JSON exception handlers
    ├── config.py            # Placeholder (global settings live in config/settings.py)
    └── logging.py           # Placeholder (structured logging lives in shared/logger_util.py)
```

---

## Active Endpoints

| Method | Path | Request Model | Response Model | Description |
| :--- | :--- | :--- | :--- | :--- |
| `GET` | `/` | — | `text/html` | Built-in Web Chat UI (`app/static/index.html`) supporting live SSE streaming, multi-turn sessions, subject filtering, clickable citations, confidence badges, `/feedback` buttons, and drag-and-drop document upload. |
| `GET` | `/health` | — | `{"status": "ok"}` | Liveness health check (`app/main.py`). |
| `GET` | `/ready` | — | `{"status": "ready"}` | Readiness probe verifying `get_rag_graph()` and `MetricsStore` resolve (`503` on failure). |
| `POST` | `/chat` | `APIChatRequest` | `APIChatResponse` | Validates input via `guardrails`, loads/persists multi-turn `session_id` history, offloads `graph.invoke(...)` via `run_in_threadpool`, records latencies/models, and persists PII-redacted telemetry. |
| `POST` | `/chat/stream` | `APIChatRequest` | `text/event-stream` (SSE) | Streams `metadata` → token-by-token `token` chunks via `LLMGateway.stream_chat()` → `done` SSE events with multi-turn `session_id` memory and PII-safe telemetry. |
| `DELETE` | `/sessions/{session_id}` | — | JSON status object | Clears multi-turn conversation history for the authenticated tenant + `session_id`. |
| `GET` | `/ingest/supported-types` | — | JSON object | Returns supported file extensions and `max_upload_size_mb`. |
| `POST` | `/ingest/upload` | `multipart/form-data` (`file`, `subject`, `visibility`, `add_summary`, `async_ingest`, `tenant_id`) | `UploadResponse` | Validates extension & size, enforces tenant isolation & rate limits; indexes synchronously or stages & enqueues onto Redis Streams (`status="queued"`, `job_id`) when `async_ingest=true`. |
| `POST` | `/ingest/url` | `URLIngestRequest` (`urls`, `subject`, `max_depth`, `max_pages`) | `BatchIngestResponse` | Scrapes HTTP(S) web page(s) via `WebURLConnector`, archives raw/parsed copies, and indexes chunks into vector/BM25/metadata stores. |
| `POST` | `/ingest/api` | `APIIngestRequest` (`endpoint_url`, `items_path`, `next_page_path`, `bearer_token`) | `BatchIngestResponse` | Fetches paginated JSON records via `RestAPIConnector`, archives raw/parsed copies, and indexes chunks. |
| `GET` | `/ingest/documents` | Query: `subject`, `tenant_id`, `limit` | `DocumentListResponse` | Lists indexed documents (aggregated by `doc_id` with chunk count, subject, `doc_type`) scoped to the authenticated tenant. |
| `GET` | `/ingest/documents/{doc_id}/download` | Query: `tenant_id` | Binary attachment | Downloads the archived raw document bytes from `ObjectStore` (`LocalObjectStore` or S3/MinIO) with strict JWT tenant isolation. |
| `DELETE` | `/ingest/documents/{doc_id}` | Query: `tenant_id` | `DeleteDocumentResponse` | Deletes all chunks for `(tenant_id, doc_id)` across vector, BM25, metadata stores, and archived object storage. |
| `POST` | `/rag/query` | `APIChatRequest` | Graph state dict | Mounted via `app/api/routes_rag.py` with `AuthContext`, guardrails, and threadpool execution. |
| `POST` | `/feedback` | `FeedbackRequest` | JSON status object | Mounted via `app/api/routes_feedback.py`; PII-redacts notes, updates `MetricsStore`, and increments `rag_feedback_total`. |
| `GET` | `/metrics` | — | `text/plain` (Prometheus) | Exports Prometheus counters & histograms (`rag_requests_total`, `rag_tokens_total`, `rag_request_duration_ms`, `rag_retrieval_confidence`, `rag_feedback_total`). |
| `GET` | `/audit/logs` | Query: `tenant_id`, `user_id`, `doc_id`, `since`, `limit` | `AuditLogResponse` | PII-safe retrieval access audit trail ("who saw which chunks when") with strict JWT tenant isolation. |
| `GET` | `/audit/usage` | Query: `tenant_id`, `limit` | `TenantUsageSummary` | Aggregated per-tenant token accounting (by model), P50/P95 stage latencies, and feedback counts. |

---

## Security, Error Handling & Dependency Injection

- **Authentication (`app/core/auth.py`):** Supports three modes via `AUTH_MODE`:
  - `none` (default): extracts optional `X-Tenant-Id`, `X-User-Id`, `X-User-Groups` headers with `GlobalConfig` fallbacks.
  - `api_key`: constant-time verification of `X-API-Key` / `Authorization: Bearer <key>` + required `X-Tenant-Id`.
  - `jwt`: cryptographic **JWT / OIDC** verification via `PyJWT` (`JWTVerifier`) supporting JWKS endpoints (`JWT_JWKS_URL` with caching & key rotation), static PEM public keys (`JWT_PUBLIC_KEY`), or explicit HS256 secrets (`JWT_SECRET_KEY`). Extracts `user_id`, `tenant_id` (including namespaced/nested claims), and `groups` strictly from verified claims—untrusted headers and JSON body overrides are ignored to prevent tenant/ACL spoofing.
- **Guardrails (`guardrails/checks.py`):** Blocks blank, oversized, or prompt-injection queries (`400 guardrail_violation`) and sanitizes generated outputs.
- **Rate Limiting (`app/core/rate_limit.py`):** Per-tenant rate limiting backed by self-hosted Redis/Valkey (with fail-open + `InMemoryRateLimiter` fallback), emitting `X-RateLimit-Limit`, `X-RateLimit-Remaining`, `X-RateLimit-Reset`, and `429 rate_limit_exceeded` + `Retry-After`.
- **CORS (`app/main.py`):** Configurable `CORSMiddleware` via `CORS_ALLOWED_ORIGINS`, `CORS_ALLOW_CREDENTIALS`, `CORS_ALLOWED_METHODS`, and `CORS_ALLOWED_HEADERS`.
- **Structured Errors (`app/core/errors.py`):** Returns consistent `{"error": "...", "detail": "..."}` JSON payloads for `400`, `401`, `429`, `503`, and unhandled `500` errors without leaking tracebacks.
- **Lazy Initialization:** `get_rag_graph()` (`app/api/routes_rag.py`) and `get_metrics_store()` (`app/api/routes_feedback.py`) use `@lru_cache`, enabling fast startup and clean `app.dependency_overrides` in `pytest`.

---

## Running Locally

From `rag-platform/`:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

- Built-in Web Chat & Upload UI: `http://localhost:8000/`
- OpenAPI Swagger docs: `http://localhost:8000/docs`

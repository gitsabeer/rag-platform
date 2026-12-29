# `app` — API Gateway

The `app` module provides the public HTTP interface for the RAG platform using **FastAPI**. It wires together authentication, input/output guardrails, structured error handling, the LangGraph orchestrator (executed off the event loop via threadpool), stage latency/model telemetry, PII-safe logging, and asynchronous feedback persistence.

---

## Directory Structure

```text
app/
├── main.py                  # FastAPI entrypoint, lifespan, /health, /ready, /chat, router mounting
├── api/
│   ├── routes_rag.py        # Mounted APIRouter for /rag/query & lazy cached get_rag_graph()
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
| `GET` | `/health` | — | `{"status": "ok"}` | Liveness health check (`app/main.py`). |
| `GET` | `/ready` | — | `{"status": "ready"}` | Readiness probe verifying `get_rag_graph()` resolves (`503` on failure). |
| `POST` | `/chat` | `APIChatRequest` | `APIChatResponse` | Validates input via `guardrails`, loads/persists multi-turn `session_id` history, offloads `graph.invoke(...)` via `run_in_threadpool`, records latencies/models, and persists PII-redacted telemetry. |
| `POST` | `/chat/stream` | `APIChatRequest` | `text/event-stream` (SSE) | Streams `metadata` → token-by-token `token` chunks via `LLMGateway.stream_chat()` → `done` SSE events with multi-turn `session_id` memory and PII-safe telemetry. |
| `DELETE` | `/sessions/{session_id}` | — | JSON status object | Clears multi-turn conversation history for the authenticated tenant + `session_id`. |
| `POST` | `/rag/query` | `APIChatRequest` | Graph state dict | Mounted via `app/api/routes_rag.py` with `AuthContext`, guardrails, and threadpool execution. |
| `POST` | `/feedback` | `FeedbackRequest` | JSON status object | Mounted via `app/api/routes_feedback.py`; PII-redacts notes and updates `MetricsStore` asynchronously. |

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

---

## Remaining TODOs

- Add a web chat frontend + document upload endpoint (`POST /ingest/upload`).

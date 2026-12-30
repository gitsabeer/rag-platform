# `tests` — Automated Test Suite

Automated unit and API integration tests powered by `pytest`.

---

## Test Files

| File | Coverage |
| :--- | :--- |
| `test_p1_production.py` | Weaviate v4 upsert & recursive ACL (`$or`/`$in`) filters, OpenSearch structured object metadata mapping, Reciprocal Rank Fusion (RRF), PII redaction, input/output guardrails, API-key authentication enforcement, `/health` & `/ready` probes, and PII-safe telemetry logging. |
| `test_p2_production.py` | Clean HTML parsing, PDF per-page markers + scanned-page Vision LLM fallback + chunk page propagation, `SQLiteMetricsStore`, JSONL `dataset_builder`, offline `ragas_runner` evaluation, `watch_changes` incremental ingestion, real `summarize` graph path, and stage latency/model telemetry capture. |
| `test_connectors_tables_gemini.py` | `GeminiClient` (`google-genai` chat, batch embed, vision, rerank), `S3Connector`, `ConfluenceConnector`, `NotionConnector`, `table_handler` Markdown/HTML extraction, header-repeating large table splits, and table-preserving `semantic_chunk`. |
| `test_jwt_auth.py` | RS256/HS256 JWT & OIDC JWKS verification, expiration/issuer/audience/tamper/alg-confusion checks, nested/namespaced claim extraction, and anti-spoofing enforcement on `/chat` and `/rag/query`. |
| `test_embedding_cache.py` | Embedding cache key normalization/model scoping, `InMemoryEmbeddingCache` LRU+TTL, `RedisEmbeddingCache` roundtrip & fail-open behavior, startup fallback, and `HybridRetriever` cache hit/miss verification. |
| `test_postgres_metrics_store.py` | `PostgresMetricsStore` DDL initialization, `ON CONFLICT` JSONB upsert, feedback update, filtered `list_entries` + `dataset_builder` export, `health_check`, and FastAPI `GET /ready` `503` behavior on unhealthy DB. |
| `test_rate_limit_cors.py` | Per-tenant `InMemoryRateLimiter` & `RedisRateLimiter` (fail-open + fallback), `X-RateLimit-*` & `429 Retry-After` responses on `/chat`, and FastAPI `CORSMiddleware` preflight verification. |
| `test_streaming_memory.py` | Multi-tenant `InMemoryConversationStore` & `RedisConversationStore`, history-aware `rewrite_query` & `build_prompt`, `stream_chat` across Gemini/OpenAI/Ollama/`LLMGateway`, multi-turn `/chat`, `DELETE /sessions/{session_id}`, and `POST /chat/stream` SSE events. |
| `test_upload_and_ui.py` | Built-in Web Chat UI (`GET /`), `GET /ingest/supported-types`, `POST /ingest/upload` Markdown & Vision LLM image indexing, file extension/empty/size validation, and JWT tenant isolation on upload. |
| `test_phase_a_quality.py` | Section/title/`parent_id` propagation in `semantic_chunk`, structured `enrich_metadata` extraction, low-signal chunk filtering & near-duplicate suppression in `HybridRetriever`, and confidence gating in `rag_graph` & `POST /chat/stream`. |
| `test_phase_b_lifecycle.py` | `OpenSearchClient` & `WeaviateClient` `delete_by_doc_id`/`list_documents`, real `watch_changes` deletion across stores, `GET /ingest/documents` & `DELETE /ingest/documents/{doc_id:path}` (including JWT tenant isolation), and `batch_ingest` `--source s3\|confluence\|notion` routing. |
| `test_phase_c_observability.py` | Real token usage extraction across Gemini/OpenAI/Ollama, Prometheus `GET /metrics` registry & exposition format, `GET /audit/logs` (user/doc/since filters & JWT isolation), `GET /audit/usage` (per-tenant tokens & P50/P95 latencies), and `configure_otel` bootstrap. |
| `test_phase_d_eval_and_worker.py` | LLM-as-a-judge evaluation & CI regression gates in `ragas_runner.py`, `RedisStreamIngestionQueue` (XGROUP/XADD/XREADGROUP/XACK/DLQ), `process_stream_batch` worker processing + DLQ routing, and end-to-end `POST /ingest/upload` with `async_ingest=true`. |
| `test_connectors_and_archival.py` | `WebURLConnector` same-host crawling, read-only `SQLConnector` (SQLite + DDL/DML rejection), paginated `RestAPIConnector`, `LocalObjectStore` & `S3ObjectStore` archival, `GET /ingest/documents/{doc_id}/download` with JWT isolation, and `batch_ingest` `--source url\|sql\|api` routing. |
| `test_agentic_orchestrator.py` | Dynamic search strategy selector (`bm25`, `vector`, `hybrid`, `multi_hop`), `HybridRetriever` strategy execution, multi-step `plan → retrieve → reason → refine` loop (with weak-hop refinement & fallback decomposition), and end-to-end multi-hop LangGraph synthesis. |

---

## Running Tests

```bash
cd rag-platform
pytest -v
```

# `config` — Global Configuration

The `config` module centralizes application-wide settings using **Pydantic Settings** (`pydantic-settings`), automatically loading overrides from environment variables and `rag-platform/.env`.

---

## Files

| File | Description |
| :--- | :--- |
| `settings.py` | Defines `GlobalConfig(BaseSettings)` and exports the singleton `global_config`. |

---

## Configuration Reference (`GlobalConfig`)

All settings are case-insensitive environment variables (e.g., `vector_db_provider` can be set as `VECTOR_DB_PROVIDER`). Unknown environment variables in `.env` are ignored (`extra = "ignore"`).

### Retrieval & Multi-Tenancy

| Field | Env Variable | Default | Description |
| :--- | :--- | :--- | :--- |
| `default_top_k` | `DEFAULT_TOP_K` | `5` | Default number of reranked chunks returned per query. |
| `default_tenant_id` | `DEFAULT_TENANT_ID` | `"default"` | Fallback tenant identifier for ingestion and queries. |
| `default_user_groups` | `DEFAULT_USER_GROUPS` | `[]` | Default ACL group memberships. |
| `vector_db_provider` | `VECTOR_DB_PROVIDER` | `"opensearch"` | Vector backend provider (`"opensearch"` or `"weaviate"`). |
| `bm25_db_provider` | `BM25_DB_PROVIDER` | `"opensearch"` | Keyword/BM25 backend provider (`"opensearch"` or `"weaviate"`). |
| `index_name` | `INDEX_NAME` | `"RAGChunk"` | Default index/collection name (lowercased automatically by `OpenSearchClient`). |

### OpenSearch Connection

| Field | Env Variable | Default | Description |
| :--- | :--- | :--- | :--- |
| `opensearch_url` | `OPENSEARCH_URL` | `"http://localhost:9200"` | OpenSearch HTTP/HTTPS endpoint URL. |
| `opensearch_user` | `OPENSEARCH_USER` | `"admin"` | Basic auth username. |
| `opensearch_password` | `OPENSEARCH_PASSWORD` | `"admin"` | Basic auth password. |
| `opensearch_verify_certs` | `OPENSEARCH_VERIFY_CERTS` | `True` | Enforce TLS certificate and hostname verification when `OPENSEARCH_URL` uses `https://`. |
| `opensearch_knn_engine` | `OPENSEARCH_KNN_ENGINE` | `"lucene"` | OpenSearch KNN engine (`"lucene"`, `"faiss"`, or `"nmslib"`). |
| `opensearch_knn_space_type` | `OPENSEARCH_KNN_SPACE_TYPE` | `"cosinesimil"` | Vector distance metric (`"cosinesimil"`, `"l2"`, `"innerproduct"`). |

### Weaviate Connection

| Field | Env Variable | Default | Description |
| :--- | :--- | :--- | :--- |
| `weaviate_url` | `WEAVIATE_URL` | `"http://localhost:8080"` | Weaviate Cloud or cluster URL (used when `weaviate_api_key` is set). |
| `weaviate_api_key` | `WEAVIATE_API_KEY` | `None` | API key for Weaviate Cloud; if `None`, connects to local Weaviate. |
| `weaviate_host` | `WEAVIATE_HOST` | `"localhost"` | Local Weaviate host. |
| `weaviate_port` | `WEAVIATE_PORT` | `8080` | Local Weaviate HTTP port. |
| `weaviate_grpc_port` | `WEAVIATE_GRPC_PORT` | `50051` | Local Weaviate gRPC port. |

### Embeddings & Reranking

| Field | Env Variable | Default | Description |
| :--- | :--- | :--- | :--- |
| `embedding_mode` | `EMBEDDING_MODE` | `"local"` | Embedding execution mode (`"local"` or `"cloud"`). |
| `local_embedding_library` | `LOCAL_EMBEDDING_LIBRARY` | `"sentence-transformers"` | Local embedding backend (`"sentence-transformers"` or `"fastembed"`). |
| `local_embedding_model` | `LOCAL_EMBEDDING_MODEL` | `"BAAI/bge-small-en-v1.5"` | HuggingFace/FastEmbed model ID for local embeddings. |
| `embedding_dimension` | `EMBEDDING_DIMENSION` | `None` (auto-inferred) | Explicit vector dimension override; when `None`, `resolved_embedding_dimension` infers it from the active embedding model (e.g., `384` for `bge-small-en-v1.5`, `1536` for `text-embedding-3-small`). |
| `reranker_model` | `RERANKER_MODEL` | `"bge-reranker-base"` | Cross-encoder reranker model identifier. |
| `min_rerank_score` | `MIN_RERANK_SCORE` | `0.05` | Minimum reranked relevance probability to retain a chunk (`0.0` disables low-signal filtering). |
| `dedupe_similarity_threshold` | `DEDUPE_SIMILARITY_THRESHOLD` | `0.90` | Token Jaccard threshold for suppressing near-duplicate chunks (`1.0` exact-only). |
| `enable_confidence_gate` | `ENABLE_CONFIDENCE_GATE` | `True` | Short-circuit / abstain (or run fallback hook) when retrieval confidence is below threshold. |
| `min_retrieval_confidence` | `MIN_RETRIEVAL_CONFIDENCE` | `0.15` | Minimum retrieval confidence required before invoking LLM generation. |
| `enable_agentic_orchestrator` | `ENABLE_AGENTIC_ORCHESTRATOR` | `True` | Enable dynamic search strategy selection (`hybrid`/`vector`/`bm25`/`multi_hop`) and multi-step reasoning. |
| `agent_max_steps` | `AGENT_MAX_STEPS` | `3` | Maximum sub-query hops in the multi-step agentic retrieval loop. |
| `embedding_cache_backend` | `EMBEDDING_CACHE_BACKEND` | `"redis"` | Query embedding cache backend: `"redis"` (Valkey/Redis with automatic in-memory fallback), `"memory"`, or `"none"`. |
| `redis_url` | `REDIS_URL` | `"redis://localhost:6379/0"` | Self-hosted Redis / Valkey connection URL. |
| `embedding_cache_ttl_seconds` | `EMBEDDING_CACHE_TTL_SECONDS` | `3600` | TTL (seconds) for cached query embeddings. |
| `embedding_cache_max_entries` | `EMBEDDING_CACHE_MAX_ENTRIES` | `2048` | Max entries for `InMemoryEmbeddingCache` LRU eviction. |
| `conversation_memory_backend` | `CONVERSATION_MEMORY_BACKEND` | `"redis"` | Multi-turn session history backend: `"redis"` (Valkey/Redis with automatic in-memory fallback), `"memory"`, or `"none"`. |
| `conversation_ttl_seconds` | `CONVERSATION_TTL_SECONDS` | `3600` | Session history TTL in seconds. |
| `conversation_max_turns` | `CONVERSATION_MAX_TURNS` | `10` | Maximum user/assistant turn pairs retained per `(tenant_id, session_id)`. |

### LLM Providers & Orchestration

| Field | Env Variable | Default | Description |
| :--- | :--- | :--- | :--- |
| `default_chat_provider` | `DEFAULT_CHAT_PROVIDER` | `"gemini"` | Default chat provider (`"openai"`, `"azure"`, `"gemini"`, or `"local"`). |
| `default_embedding_provider` | `DEFAULT_EMBEDDING_PROVIDER` | `"local"` | Default embedding provider (`"openai"`, `"azure"`, `"gemini"`, or `"local"`). |
| `vision_provider` | `VISION_PROVIDER` | `None` | Vision LLM provider override for `image_parser` (falls back to `default_chat_provider`). |
| `max_retries` | `MAX_RETRIES` | `2` | Maximum fallback retrieval retries in the LangGraph workflow. |
| `openai_api_key` | `OPENAI_API_KEY` | `""` | OpenAI API key. |
| `openai_chat_model` | `OPENAI_CHAT_MODEL` | `"gpt-4o"` | Default OpenAI chat model. |
| `openai_vision_model` | `OPENAI_VISION_MODEL` | `"gpt-4o"` | Default OpenAI vision model. |
| `openai_embedding_model` | `OPENAI_EMBEDDING_MODEL` | `"text-embedding-3-small"` | Default OpenAI embedding model. |
| `gemini_api_key` | `GEMINI_API_KEY` | `""` | Google Gemini API key. |
| `gemini_chat_model` | `GEMINI_CHAT_MODEL` | `"gemini-2.0-flash"` | Default Gemini chat model. |
| `gemini_vision_model` | `GEMINI_VISION_MODEL` | `"gemini-2.0-flash"` | Default Gemini vision model. |
| `local_chat_model` | `LOCAL_CHAT_MODEL` | `"llama3.1:latest"` | Default local Ollama chat model. |
| `local_vision_model` | `LOCAL_VISION_MODEL` | `"llama3.2-vision"` | Default local Ollama vision model. |
| `max_image_size_mb` | `MAX_IMAGE_SIZE_MB` | `20` | Maximum allowed image size (MB) for `image_parser`. |
| `max_upload_size_mb` | `MAX_UPLOAD_SIZE_MB` | `25` | Maximum allowed file size (MB) for HTTP document uploads (`POST /ingest/upload`). |
| `ingestion_queue_backend` | `INGESTION_QUEUE_BACKEND` | `"redis"` | Async ingestion queue backend (`"redis"` Streams with automatic `"memory"` fallback). |
| `ingestion_stream_key` | `INGESTION_STREAM_KEY` | `"rag:ingest:events"` | Redis Stream key for queued `DocumentChangeEvent` jobs. |
| `ingestion_dlq_stream_key` | `INGESTION_DLQ_STREAM_KEY` | `"rag:ingest:dlq"` | Dead-letter Redis Stream key for failed ingestion events. |
| `ingestion_consumer_group` | `INGESTION_CONSUMER_GROUP` | `"rag-ingest-workers"` | Redis Streams consumer group name for horizontal ingestion workers. |
| `upload_staging_dir` | `UPLOAD_STAGING_DIR` | `"logs/uploads"` | Local staging directory for async-uploaded files awaiting worker indexing. |
| `object_store_backend` | `OBJECT_STORE_BACKEND` | `"local"` | Raw + parsed archival backend: `"local"`, `"s3"` (AWS S3 or MinIO), or `"none"`. |
| `object_store_local_dir` | `OBJECT_STORE_LOCAL_DIR` | `"logs/object_store"` | Root directory for `LocalObjectStore` archival. |
| `object_store_bucket` | `OBJECT_STORE_BUCKET` | `""` | S3 / MinIO bucket name when `OBJECT_STORE_BACKEND=s3`. |
| `object_store_prefix` | `OBJECT_STORE_PREFIX` | `"rag-archive"` | Key prefix inside the S3 / MinIO archival bucket. |
| `object_store_endpoint_url` | `OBJECT_STORE_ENDPOINT_URL` | `""` | Optional custom S3-compatible / MinIO endpoint URL. |
| `object_store_region` | `OBJECT_STORE_REGION` | `""` | Optional AWS region for `S3ObjectStore`. |
| `auth_mode` | `AUTH_MODE` | `"none"` | Authentication mode: `"none"`, `"api_key"`, or `"jwt"`. |
| `require_auth` | `REQUIRE_AUTH` | `False` | Legacy shorthand: when `True` and `AUTH_MODE=none`, enforces `"api_key"` mode. |
| `api_key` | `API_KEY` | `""` | Shared API key checked via constant-time comparison in `"api_key"` mode. |
| `jwt_jwks_url` | `JWT_JWKS_URL` | `""` | OIDC JWKS URL (e.g. Auth0, Cognito, Entra ID, Keycloak) for `"jwt"` mode. |
| `jwt_public_key` | `JWT_PUBLIC_KEY` | `""` | Optional static PEM public key for offline RS256/ES256 verification. |
| `jwt_secret_key` | `JWT_SECRET_KEY` | `""` | Optional HS256/HS384/HS512 shared secret (only allowed with symmetric `JWT_ALGORITHMS`). |
| `jwt_algorithms` | `JWT_ALGORITHMS` | `["RS256", "ES256"]` | Allowed JWT signing algorithms (`"none"` is always rejected). |
| `jwt_issuer` | `JWT_ISSUER` | `""` | Expected `iss` claim (enforced when non-empty). |
| `jwt_audience` | `JWT_AUDIENCE` | `""` | Expected `aud` claim (enforced when non-empty). |
| `jwt_jwks_cache_ttl_seconds` | `JWT_JWKS_CACHE_TTL_SECONDS` | `300` | JWKS cache TTL in seconds. |
| `jwt_leeway_seconds` | `JWT_LEEWAY_SECONDS` | `10` | Clock-skew leeway in seconds for `exp`. |
| `jwt_user_claim` | `JWT_USER_CLAIM` | `"sub"` | Claim name/path for `user_id`. |
| `jwt_tenant_claim` | `JWT_TENANT_CLAIM` | `"tenant_id"` | Claim name/path for `tenant_id` (supports exact namespaced keys and dot-paths). |
| `jwt_groups_claim` | `JWT_GROUPS_CLAIM` | `"groups"` | Claim name/path for ACL groups (list or comma/space-delimited string). |
| `jwt_require_tenant_claim` | `JWT_REQUIRE_TENANT_CLAIM` | `True` | Reject tokens missing the tenant claim when `True`. |
| `enable_guardrails` | `ENABLE_GUARDRAILS` | `True` | Enable input validation (prompt-injection/length) and output sanitization. |
| `enable_pii_redaction` | `ENABLE_PII_REDACTION` | `True` | Redact PII/tokens from telemetry logs and feedback notes before persistence. |
| `max_query_length` | `MAX_QUERY_LENGTH` | `4000` | Maximum permitted user query character length. |
| `rate_limit_enabled` | `RATE_LIMIT_ENABLED` | `True` | Enable per-tenant rate limiting on `/chat`, `/rag/query`, and `/feedback`. |
| `rate_limit_backend` | `RATE_LIMIT_BACKEND` | `"redis"` | Rate limiter backend: `"redis"` (Valkey/Redis with automatic in-memory fallback), `"memory"`, or `"none"`. |
| `rate_limit_requests_per_minute` | `RATE_LIMIT_REQUESTS_PER_MINUTE` | `60` | Maximum requests allowed per tenant per window. |
| `rate_limit_window_seconds` | `RATE_LIMIT_WINDOW_SECONDS` | `60` | Rate limit window size in seconds. |
| `cors_allowed_origins` | `CORS_ALLOWED_ORIGINS` | `["http://localhost:3000", "http://localhost:5173", "http://localhost:8000"]` | Allowed browser origins for FastAPI `CORSMiddleware`. |
| `cors_allow_credentials` | `CORS_ALLOW_CREDENTIALS` | `True` | Allow credentials on CORS requests (auto-disabled if `"*"` is in origins). |
| `cors_allowed_methods` | `CORS_ALLOWED_METHODS` | `["GET", "POST", "OPTIONS"]` | Allowed HTTP methods for CORS. |
| `cors_allowed_headers` | `CORS_ALLOWED_HEADERS` | `["*"]` | Allowed request headers for CORS. |

### Metrics & Observability

| Field | Env Variable | Default | Description |
| :--- | :--- | :--- | :--- |
| `metrics_store_backend` | `METRICS_STORE_BACKEND` | `"sqlite"` | Persistence backend for `MetricsStore` (`"sqlite"`, `"postgres"`, or `"logger"`). |
| `metrics_db_path` | `METRICS_DB_PATH` | `"logs/metrics.db"` | File path for the `SQLiteMetricsStore` database. |
| `database_url` | `DATABASE_URL` | `""` | PostgreSQL connection string (e.g. `postgresql://rag:rag@localhost:5432/rag_metrics`) used when `METRICS_STORE_BACKEND=postgres`. |
| `postgres_pool_min_size` | `POSTGRES_POOL_MIN_SIZE` | `1` | Minimum connections in `PostgresMetricsStore` pool. |
| `postgres_pool_max_size` | `POSTGRES_POOL_MAX_SIZE` | `10` | Maximum connections in `PostgresMetricsStore` pool. |
| `enable_prometheus_metrics` | `ENABLE_PROMETHEUS_METRICS` | `True` | Expose Prometheus text metrics at `GET /metrics`. |
| `otel_enabled` | `OTEL_ENABLED` | `False` | Bootstrap OpenTelemetry SDK + OTLP trace exporter on FastAPI startup. |
| `otel_service_name` | `OTEL_SERVICE_NAME` | `"rag-platform"` | OpenTelemetry `service.name` resource attribute. |
| `otel_exporter_otlp_endpoint` | `OTEL_EXPORTER_OTLP_ENDPOINT` | `""` | OTLP HTTP trace collector endpoint (e.g., `http://localhost:4318/v1/traces`). |

---

## Usage

```python
from config.settings import global_config

print(global_config.vector_db_provider)
print(global_config.default_chat_provider)
```

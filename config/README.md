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
| `require_auth` | `REQUIRE_AUTH` | `False` | Require `X-API-Key` / `Authorization: Bearer` and `X-Tenant-Id` headers on API routes. |
| `api_key` | `API_KEY` | `""` | Shared API key checked via constant-time comparison when `REQUIRE_AUTH=true`. |
| `enable_guardrails` | `ENABLE_GUARDRAILS` | `True` | Enable input validation (prompt-injection/length) and output sanitization. |
| `enable_pii_redaction` | `ENABLE_PII_REDACTION` | `True` | Redact PII/tokens from telemetry logs and feedback notes before persistence. |
| `max_query_length` | `MAX_QUERY_LENGTH` | `4000` | Maximum permitted user query character length. |

### Metrics & Observability

| Field | Env Variable | Default | Description |
| :--- | :--- | :--- | :--- |
| `metrics_store_backend` | `METRICS_STORE_BACKEND` | `"sqlite"` | Persistence backend for `MetricsStore` (`"sqlite"` or `"logger"`). |
| `metrics_db_path` | `METRICS_DB_PATH` | `"logs/metrics.db"` | File path for the `SQLiteMetricsStore` database. |

---

## Usage

```python
from config.settings import global_config

print(global_config.vector_db_provider)
print(global_config.default_chat_provider)
```

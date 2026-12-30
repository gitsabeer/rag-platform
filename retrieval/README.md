# `retrieval` — Hybrid Search, Reranking & Data Models

The `retrieval` module handles online context retrieval: enforcing multi-tenant ACL filters, executing concurrent vector and BM25 searches across pluggable backends (**OpenSearch** or **Weaviate v4**), combining candidates via **Reciprocal Rank Fusion (RRF)**, applying cross-encoder reranking, and estimating retrieval confidence. It also defines the core Pydantic models shared across ingestion, retrieval, and LLM gateway components.

---

## Directory Structure

```text
retrieval/
├── base.py               # Abstract BaseRetrievalClient interface
├── factory.py            # Singleton RetrievalFactory managing backend clients
├── hybrid_retriever.py   # HybridRetriever (cached query embed + concurrent vector/BM25 + RRF + rerank)
├── cache.py              # Self-hosted Redis/Valkey + in-memory LRU/TTL query embedding cache
├── vector_client.py      # VectorClient facade delegating to BaseRetrievalClient
├── bm25_client.py        # BM25Client facade delegating to BaseRetrievalClient
├── opensearch_client.py  # OpenSearchClient (HNSW KNN vector + BM25 + object metadata + ACL DSL)
├── weaviate_client.py    # WeaviateClient (v4 batch upsert + near_vector + BM25 + recursive ACLs)
├── reranker.py           # Lazy cross-encoder Reranker wrapper with safe score fallback
├── bge_reranker.py       # BGERerankerClient using sentence-transformers CrossEncoder
├── acl_filters.py        # Multi-tenant ACL filter builder and ACLFilter interface
├── models.py             # Core Pydantic models (documents, chunks, retrieval, LLM, vision, citations)
└── query_rewriter.py     # Placeholder (query rewriting is handled in rag_graph/nodes/rewrite_query.py)
```

---

## Core Components

### `HybridRetriever` (`hybrid_retriever.py`)

Executes the multi-stage online retrieval pipeline for a `RetrieveRequest`:

1. **ACL Filter Construction:** Calls `build_acl_filters(tenant_id, user_id, user_groups)` (defaulting `tenant_id` / `user_id` safely) and merges with caller filters.
2. **Query Embedding & Cache (`cache.py`):** Looks up `(model_name, normalized_query)` in `RedisEmbeddingCache` (self-hosted Valkey/Redis, failing open on outage and falling back to `InMemoryEmbeddingCache` if unavailable) before calling `LLMGateway.get_embedding_client()`. Records `debug["embedding_cache"]` hit/backend status.
3. **Concurrent Dual Search:** Executes `VectorClient.search` (`vector_k=20`) and `BM25Client.search` (`bm25_k=20`) in parallel using `ThreadPoolExecutor(max_workers=2)`.
4. **Reciprocal Rank Fusion (`_merge_and_dedupe`):** Combines and deduplicates hits by `chunk_id` using scale-invariant RRF (`weight / (rrf_k + rank)`, default `rrf_k=60`) so unbounded BM25 scores cannot dominate cosine similarity scores.
5. **Cross-Encoder Reranking (`_rerank`):** Sends candidates in a `RerankRequest` to `Reranker.rerank(...)` and selects the top `top_k` chunks.
6. **Confidence Normalization (`_estimate_confidence`):** Computes calibrated top-chunk confidence (handles both `[0, 1]` probabilities and raw logits, or normalized RRF scores when fallback ranking is used) prior to noise filtering.
7. **Low-Signal Filtering & Deduplication (`_filter_and_dedupe_chunks`):** Drops reranked noise chunks below `MIN_RERANK_SCORE` (default `0.05`) and suppresses exact/near-duplicate chunks above `DEDUPE_SIMILARITY_THRESHOLD` (default `0.90`), recording counts in `debug["filter"]`.

### Backend Clients & Factory

- **`BaseRetrievalClient` (`base.py`):** Abstract contract requiring `search`, `upsert`, `index`, and `bulk_index`, plus lifecycle hooks `delete_by_doc_id` and `list_documents`.
- **`RetrievalFactory` (`factory.py`):** Singleton factory caching one underlying client per `provider:index_name` pair. Exposes `get_vector_client()`, `get_bm25_client()`, and `get_metadata_client()`.
- **`OpenSearchClient` (`opensearch_client.py`):**
  - Auto-creates indices on initialization: KNN HNSW (dimension auto-resolved via `global_config.resolved_embedding_dimension`, `space_type="cosinesimil"`, `engine="lucene"`) with structured `{"type": "object", "enabled": True}` metadata mapping, or lightweight keyword mappings for `"metadata"` indices.
  - Enforces TLS verification on `https://` URLs via `global_config.opensearch_verify_certs` and validates embedding dimensions before `upsert`.
  - Uses `opensearchpy.helpers.bulk` for `upsert`, `bulk_index`, and `metadata_bulk_index`.
  - Implements `delete_by_doc_id(doc_id, tenant_id)` (`delete_by_query` with `refresh=True`) and `list_documents(tenant_id, subject, limit)` (fast `terms` + `top_hits` aggregation excluding vector embeddings).
  - Translates `$or`, `$and`, and `$in` ACL filter dicts into OpenSearch `bool` / `term` / `terms` DSL queries.
- **`WeaviateClient` (`weaviate_client.py`):**
  - Connects to Weaviate Cloud (`weaviate_api_key` set) or local Docker (`weaviate_host` / `weaviate_port` / `weaviate_grpc_port`), or accepts an injected client for testing.
  - Uses Weaviate v4 `batch.add_object(properties=..., uuid=..., vector=...)` with JSON-serialized extra metadata parsed back into structured dicts on search.
  - Implements `delete_by_doc_id(doc_id, tenant_id)` (`collection.data.delete_many`) and `list_documents(tenant_id, subject, limit)`.
  - Recursively translates `$or`, `$and`, and `$in` ACL filters into Weaviate `Filter.any_of` / `Filter.all_of` / `contains_any`.

### Reranking (`reranker.py`, `bge_reranker.py`)

- `BGERerankerClient` wraps `sentence_transformers.CrossEncoder` (defaults to `BAAI/bge-reranker-base`) and supports both `RetrievedChunk` and `dict` inputs.
- `Reranker` resolves model aliases (`bge-reranker-base` → `BAAI/bge-reranker-base`), initializes `BGERerankerClient` lazily on first call, and gracefully falls back to RRF score ordering if unavailable.

---

## Core Data Models (`models.py`)

| Category | Models |
| :--- | :--- |
| **Ingestion & Storage** | `RawDocument`, `ParsedDocument`, `Chunk`, `RAGChunk` |
| **Retrieval & Reranking** | `RetrieveRequest`, `RetrievedChunk`, `RetrieveResult`, `RerankRequest`, `RerankResult`, `SearchFilter` |
| **LLM & Vision Gateway** | `ChatMessage`, `ChatRequest`, `ChatResponse`, `EmbeddingRequest`, `EmbeddingResponse`, `VisionRequest`, `VisionResponse` |
| **Verification & Citations** | `SelfCheckResponse`, `Citation`, `FeedbackRequest` |

*(HTTP API DTOs live in [`../schemas/README.md`](../schemas/README.md).)*

---

## Remaining TODOs

- Add optional semantic query-result caching keyed by `(tenant_id, acl_hash, query_embedding)`.

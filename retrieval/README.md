# `retrieval` — Hybrid Search, Reranking & Data Models

The `retrieval` module handles online context retrieval: enforcing multi-tenant ACL filters, executing parallel vector and BM25 searches across pluggable backends (**OpenSearch** or **Weaviate**), merging and deduplicating candidates, applying cross-encoder reranking, and estimating retrieval confidence. It also defines the core Pydantic models shared across ingestion, retrieval, and LLM gateway components.

---

## Directory Structure

```text
retrieval/
├── base.py               # Abstract BaseRetrievalClient interface
├── factory.py            # Singleton RetrievalFactory managing backend clients
├── hybrid_retriever.py   # HybridRetriever (vector + BM25 + merge + rerank + confidence)
├── vector_client.py      # VectorClient facade delegating to BaseRetrievalClient
├── bm25_client.py        # BM25Client facade delegating to BaseRetrievalClient
├── opensearch_client.py  # OpenSearchClient (HNSW KNN vector + BM25 + metadata indexing)
├── weaviate_client.py    # WeaviateClient (near_vector + BM25 + dynamic batch upsert)
├── reranker.py           # Reranker wrapper around cross-encoder models
├── bge_reranker.py       # BGERerankerClient using sentence-transformers CrossEncoder
├── acl_filters.py        # Multi-tenant ACL filter builder and ACLFilter interface
├── models.py             # Core Pydantic models (documents, chunks, retrieval, LLM, citations)
└── query_rewriter.py     # Placeholder (query rewriting is currently handled in rag_graph/nodes/rewrite_query.py)
```

---

## Core Components

### `HybridRetriever` (`hybrid_retriever.py`)

Executes the multi-stage online retrieval pipeline for a `RetrieveRequest`:

1. **ACL Filter Construction:** Calls `build_acl_filters(tenant_id, user_id, user_groups)` and merges with request-level filters.
2. **Query Embedding:** Generates the query vector via `LLMGateway`'s embedding client.
3. **Dual Search:** Queries `VectorClient` (`vector_k`, default `20`) and `BM25Client` (`bm25_k`, default `20`).
4. **Merge & Deduplicate (`_merge_and_dedupe`):** Combines hits by `chunk_id` using weighted score fusion (`vector * 1.0 + bm25 * 0.7`).
5. **Reranking (`_rerank`):** Scores merged candidates via `Reranker` (`global_config.reranker_model`) and selects the top `top_k` chunks.
6. **Confidence Heuristic (`_estimate_confidence`):** Computes a `[0.0, 1.0]` confidence score based on the top chunk score and score margin over the second-ranked chunk.

Returns a `RetrieveResult(query_used, chunks, debug, confidence)`.

### Backend Clients & Factory

- **`BaseRetrievalClient` (`base.py`):** Abstract contract requiring `search`, `upsert`, `index`, and `bulk_index`.
- **`RetrievalFactory` (`factory.py`):** Singleton factory caching one underlying client per `provider:index_name` pair. Exposes `get_vector_client()`, `get_bm25_client()`, and `get_metadata_client()`.
- **`OpenSearchClient` (`opensearch_client.py`):**
  - Auto-creates indices on initialization: KNN HNSW (dimension auto-resolved via `global_config.resolved_embedding_dimension`, configurable `space_type` defaulting to `cosinesimil` and `engine` defaulting to `lucene`) for chunk indices, or lightweight keyword mappings when `"metadata"` is in `index_name`.
  - Enforces TLS verification on `https://` URLs via `global_config.opensearch_verify_certs` and validates embedding dimensions before `upsert`.
  - Translates `$or` and `$in` ACL filter dicts into OpenSearch `bool` / `term` / `terms` DSL queries.
  - Supports `upsert`, `index`, `bulk_index`, `metadata_index`, and `metadata_bulk_index`.
- **`WeaviateClient` (`weaviate_client.py`):**
  - Connects to Weaviate Cloud (`weaviate_api_key` set) or local Docker (`weaviate_host` / `weaviate_port` / `weaviate_grpc_port`).
  - Auto-creates collections with `Vectorizer.none()` and chunk/ACL properties.
  - Supports `near_vector`, `bm25`, and dynamic batch `upsert`.

### Multi-Tenant ACL Filtering (`acl_filters.py`)

`build_acl_filters(tenant_id, user_id, user_groups)` builds a tenant-isolated access filter:
- `tenant_id` must match, **AND**
- `visibility == "public"` **OR** `visibility == "tenant"` **OR** (`visibility == "restricted"` **AND** any principal in `[user_id, *user_groups]` is in `visible_to`).

Also defines the extensible `ACLFilter` base interface (`filter_ingest`, `to_search_filters`).

### Reranking (`reranker.py`, `bge_reranker.py`)

- `BGERerankerClient` wraps `sentence_transformers.CrossEncoder` (defaults to `BAAI/bge-reranker-large`).
- `Reranker` initializes `BGERerankerClient` when `model_name == "bge-reranker-base"` and provides a fallback sort when no model is loaded.

---

## Core Data Models (`models.py`)

| Category | Models |
| :--- | :--- |
| **Ingestion & Storage** | `RawDocument`, `ParsedDocument`, `Chunk`, `RAGChunk` |
| **Retrieval** | `RetrieveRequest`, `RetrievedChunk`, `RetrieveResult`, `SearchFilter` |
| **Reranking** | `RerankRequest`, `RerankResult` |
| **LLM Gateway** | `ChatMessage`, `ChatRequest`, `ChatResponse`, `EmbeddingRequest`, `EmbeddingResponse` |
| **Verification & Citations** | `SelfCheckResponse`, `Citation`, `FeedbackRequest` |

---

## Known Notes & TODOs

- Replace weighted linear score fusion in `_merge_and_dedupe` with Reciprocal Rank Fusion (RRF) for scale-invariant combining of vector and BM25 scores.
- Align `HybridRetriever._rerank` (which passes `(query, docs)`) with `Reranker.rerank(RerankRequest)` and `BGERerankerClient.rerank(query, docs)`.
- Add Redis caching for query embeddings and extend `WeaviateClient._convert_filters` to handle `$or` / `$in` nested ACL clauses identically to `OpenSearchClient`.
- Deduplicate the two `ChatResponse` definitions in `models.py` (move API DTOs to `schemas/`).

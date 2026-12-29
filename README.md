# RAG Platform

A modular, multi-tenant **Retrieval-Augmented Generation (RAG)** platform built with **FastAPI**, **LangGraph**, hybrid search (**OpenSearch** / **Weaviate**), cross-encoder reranking, and a multi-provider **LLM Gateway** (OpenAI, Azure OpenAI, Google Gemini, and local Ollama / SentenceTransformers / FastEmbed).

---

## Architecture Overview

```mermaid
flowchart TD
    subgraph Offline["Offline / Streaming Ingestion"]
        Sources["Document Sources<br/>(Filesystem, S3*, Notion*, Confluence*)"]
        Parsers["Parsers<br/>(PDF, DOCX, MD, HTML, TXT)"]
        Chunker["Semantic Chunker"]
        Enrich["Metadata Enrichment &amp; LLM Summarization"]
        Indexers["Indexers<br/>(Vector, BM25, Metadata)"]
        Sources --> Parsers --> Chunker --> Enrich --> Indexers
    end

    subgraph Storage["Search &amp; Storage"]
        VectorDB[("Vector + BM25 Index<br/>(OpenSearch / Weaviate)")]
        MetaDB[("Metadata Index<br/>(OpenSearch)")]
    end

    Indexers --> VectorDB
    Indexers --> MetaDB

    subgraph Online["Online Query Pipeline"]
        API["FastAPI Gateway<br/>(app/main.py)"]
        Graph["LangGraph Orchestrator<br/>(rag_graph/)"]
        Retriever["Hybrid Retriever + Reranker<br/>(retrieval/)"]
        Gateway["LLM Gateway &amp; Router<br/>(llm_gateway/)"]
        Telemetry["Telemetry &amp; Metrics Store<br/>(shared/ &amp; evaluation/)"]

        API --> Graph
        Graph --> Retriever
        Graph --> Gateway
        Retriever --> VectorDB
        Retriever --> Gateway
        API --> Telemetry
    end
```

*\*Planned connectors — see [ingestion/README.md](ingestion/README.md) for current implementation status.*

---

## Project Structure & Module Documentation

| Module | Path | Status | Description |
| :--- | :--- | :--- | :--- |
| **API Gateway** | [`app/`](app/README.md) | Active (WIP) | FastAPI entrypoint (`/chat`, `/feedback`), RAG query router, and core API stubs (`auth`, `config`, `errors`, `logging`). |
| **Configuration** | [`config/`](config/README.md) | Active | Centralized `GlobalConfig` via `pydantic-settings` and `.env` loading. |
| **Ingestion Pipeline** | [`ingestion/`](ingestion/README.md) | Active (WIP) | Document connectors, parsers, semantic chunking, metadata/summary enrichment, vector/BM25/metadata indexing, and batch CLI jobs. |
| **Retrieval Service** | [`retrieval/`](retrieval/README.md) | Active | Hybrid search (vector + BM25), OpenSearch & Weaviate clients, `RetrievalFactory`, BGE reranking, ACL filters, and Pydantic domain models. |
| **LLM Gateway** | [`llm_gateway/`](llm_gateway/README.md) | Active | Unified chat, embedding, and reranking router across OpenAI, Azure OpenAI, Gemini, Ollama, SentenceTransformers, and FastEmbed. |
| **RAG Orchestrator** | [`rag_graph/`](rag_graph/README.md) | Active | LangGraph `StateGraph` agentic workflow (intent classification, query rewrite, retrieval, prompt fusion, generation, self-check, fallback) and versioned prompt registry. |
| **Evaluation & Analytics** | [`evaluation/`](evaluation/README.md) | Partial | Online `MetricsStore` protocol & `LoggerMetricsStore`, plus stubs for RAGAS evaluation and dataset building. |
| **Shared Utilities** | [`shared/`](shared/README.md) | Partial | LangChain telemetry callback handler (`RAGTelemetryHandler`), structured/colored rotating logger, and placeholders for security/constants/types. |
| **Infrastructure** | [`infra/`](infra/README.md) | Planned | Terraform infrastructure scaffolding (`infra/terraform/`). |
| **Guardrails** | [`guardrails/`](guardrails/README.md) | Planned | Input/output safety checks, PII redaction, and prompt injection defenses. |
| **Observability** | [`observability/`](observability/README.md) | Planned | OpenTelemetry tracing, latency/token dashboards, and monitoring configs. |
| **Schemas** | [`schemas/`](schemas/README.md) | Planned | Dedicated API and domain contract schemas (models currently reside in `retrieval/models.py` and `shared/telemetry.py`). |
| **Tests** | [`tests/`](tests/README.md) | Planned | Automated `pytest` unit and integration test suites. |

### Supporting Directories
- `scratch/visualize_graph.py` — Standalone helper script that mocks heavy dependencies and prints a Mermaid diagram of the compiled LangGraph workflow.
- `prompts/` — Empty top-level placeholder directory; active prompt templates and registry live in [`rag_graph/prompts/`](rag_graph/README.md#prompt-management).
- `logs/` — Runtime log output directory (`logs/app.log` and `logs/app.json`, created automatically by `shared/logger_util.py`).

---

## Tech Stack

- **API & Validation:** FastAPI, Uvicorn, Pydantic v2, `pydantic-settings`, `python-dotenv`
- **Agentic Orchestration:** LangGraph, LangChain / `langchain-core`
- **LLM & Embedding Providers:** OpenAI, Azure OpenAI, Google Gemini (`google-generativeai`), Ollama (HTTP), SentenceTransformers, FastEmbed
- **Search & Vector Backends:** OpenSearch (`opensearch-py`), Weaviate (`weaviate-client`)
- **Resilience:** `tenacity` (exponential backoff retries)

---

## Getting Started

### 1. Install Dependencies

```bash
cd rag-platform
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

> **Optional parser dependencies:** Install `pypdf` for PDF parsing and `python-docx` for `.docx` parsing (and `fastembed` if setting `LOCAL_EMBEDDING_LIBRARY=fastembed`).

### 2. Configure Environment Variables

Create or edit `rag-platform/.env` to override defaults defined in [`config/settings.py`](config/settings.py). See [`config/README.md`](config/README.md) for the complete list of configuration keys.

```env
DEFAULT_CHAT_PROVIDER=gemini
DEFAULT_EMBEDDING_PROVIDER=local
EMBEDDING_MODE=local
LOCAL_EMBEDDING_MODEL=BAAI/bge-small-en-v1.5

VECTOR_DB_PROVIDER=opensearch
BM25_DB_PROVIDER=opensearch
OPENSEARCH_URL=http://localhost:9200
OPENSEARCH_USER=admin
OPENSEARCH_PASSWORD=admin

GEMINI_API_KEY=your-gemini-key
OPENAI_API_KEY=your-openai-key
```

### 3. Ingest Documents

Run the batch ingestion CLI against a directory of documents (`.pdf`, `.md`, `.txt`, `.html`):

```bash
python -m ingestion.jobs.batch_ingest /path/to/docs \
  --vector_provider opensearch \
  --bm25_provider opensearch \
  --tenant_id default
```

### 4. Start the API Server

```bash
uvicorn app.main:app --reload --port 8000
```

Interactive OpenAPI docs are available at `http://localhost:8000/docs`.

### 5. Visualize the RAG Graph

```bash
python scratch/visualize_graph.py
```

---

## Roadmap & Known WIP Areas

Tracked from project `todos` and current code stubs:
- **Ingestion:** S3, Notion, and Confluence connectors; table extraction (`table_handler.py`); incremental `watch_changes.py` (Kafka/Service Bus) and `reindex.py`.
- **API & Auth:** Mount `routes_rag.py` and `routes_feedback.py` routers; implement `app/core/auth.py`, centralized error handling, and align API request/response schemas with LLM gateway schemas in `retrieval/models.py`.
- **Retrieval:** Reciprocal Rank Fusion (RRF), Redis embedding cache, and standalone `query_rewriter.py`.
- **Evaluation & Observability:** RAGAS offline runner, dataset builder from telemetry logs, OpenTelemetry distributed tracing, and PII-safe audit logging.
- **Testing & Infra:** Full `pytest` suite with mocked services, Docker Compose for local OpenSearch/Weaviate, and Terraform modules in `infra/terraform/`.

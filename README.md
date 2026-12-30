# RAG Platform

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

A modular, multi-tenant **Retrieval-Augmented Generation (RAG)** platform built with **FastAPI**, **LangGraph**, concurrent hybrid search with **Reciprocal Rank Fusion (RRF)** (**OpenSearch** / **Weaviate v4**), cross-encoder reranking, Vision LLM image extraction, safety guardrails, PII-safe telemetry, and a multi-provider **LLM Gateway** (OpenAI, Azure OpenAI, Google Gemini, and local Ollama / SentenceTransformers / FastEmbed).

---

## Architecture Overview

```mermaid
flowchart TD
    subgraph Offline["Offline & Incremental Ingestion"]
        Sources["Document Sources<br/>(Filesystem, S3, Notion, Confluence)"]
        Parsers["Parsers<br/>(PDF + Vision Fallback, DOCX, MD, HTML, TXT, Images)"]
        Chunker["Semantic Chunker<br/>(Deterministic UUIDv5 + Page Metadata)"]
        Enrich["Metadata Enrichment &amp; LLM Summarization"]
        Indexers["Indexers<br/>(Vector, BM25, Metadata)"]
        Sources --> Parsers --> Chunker --> Enrich --> Indexers
    end

    subgraph Storage["Search &amp; Persistence"]
        VectorDB[("Vector + BM25 Index<br/>(OpenSearch / Weaviate)")]
        MetaDB[("Metadata Index<br/>(OpenSearch)")]
        MetricsDB[("Telemetry &amp; Feedback Store<br/>(PostgreSQL / SQLite)")]
    end

    Indexers --> VectorDB
    Indexers --> MetaDB

    subgraph Online["Online Query Pipeline"]
        API["FastAPI Gateway + Auth + Guardrails<br/>(app/, guardrails/, schemas/)"]
        Graph["LangGraph Orchestrator<br/>(rag_graph/)"]
        Retriever["Hybrid Retriever (RRF) + BGE Reranker<br/>(retrieval/)"]
        Gateway["LLM Gateway &amp; Vision Router<br/>(llm_gateway/)"]
        Eval["Observability, PII Redaction &amp; Offline Eval<br/>(observability/, shared/, evaluation/)"]

        API --> Graph
        Graph --> Retriever
        Graph --> Gateway
        Retriever --> VectorDB
        Retriever --> Gateway
        API --> Eval
        Eval --> MetricsDB
    end
```

*\*Planned cloud connectors — see [ingestion/README.md](ingestion/README.md) for current implementation status.*

---

## Project Structure & Module Documentation

| Module | Path | Status | Description |
| :--- | :--- | :--- | :--- |
| **API Gateway** | [`app/`](app/README.md) | Active | FastAPI app (built-in Web Chat UI at `/`, `/health`, `/ready`, `/chat`, `/chat/stream` SSE, `/sessions/{id}`, `/ingest/upload`, `/rag/query`, `/feedback`), `lifespan`, JWT/OIDC & API-key auth, per-tenant rate limiting, CORS, and structured error handlers. |
| **Configuration** | [`config/`](config/README.md) | Active | Centralized `GlobalConfig` (`pydantic-settings` + `.env`), auto-resolved embedding dimensions, TLS/KNN settings, auth, guardrails, and metrics config. |
| **Ingestion Pipeline** | [`ingestion/`](ingestion/README.md) | Active | Filesystem connector, PDF (with Vision fallback)/HTML/DOCX/MD/TXT/Vision LLM image parsers, idempotent UUIDv5 chunking, summarization, vector/BM25/metadata indexing, plus `batch_ingest`, `reindex`, and `watch_changes` jobs. |
| **Retrieval Service** | [`retrieval/`](retrieval/README.md) | Active | Concurrent hybrid search with Reciprocal Rank Fusion (RRF), OpenSearch & Weaviate v4 clients with recursive ACL filters, `RetrievalFactory`, lazy BGE reranking, and domain models. |
| **LLM Gateway** | [`llm_gateway/`](llm_gateway/README.md) | Active | Unified chat, embedding, reranking, and Vision LLM (`analyze_image`) router across OpenAI (`openai>=1.x`), Azure OpenAI, Gemini, Ollama, SentenceTransformers, and FastEmbed. |
| **RAG Orchestrator** | [`rag_graph/`](rag_graph/README.md) | Active | LangGraph `StateGraph` (intent classification, query rewrite, retrieval, citation prompt fusion, generation, JSON self-check, bounded fallback retries, grounded `summarize`, extensible `tool_use`) and versioned prompt registry. |
| **Guardrails** | [`guardrails/`](guardrails/README.md) | Active | Input validation (empty/max-length/prompt-injection checks) and output sanitization. |
| **Observability** | [`observability/`](observability/README.md) | Active | Stage latency timing (`StageTimer`, `trace_stage`) with optional OpenTelemetry span emission. |
| **Evaluation & Analytics** | [`evaluation/`](evaluation/README.md) | Active | Durable `SQLiteMetricsStore`, `LoggerMetricsStore`, PII-redacted JSONL `dataset_builder`, and offline `ragas_runner` evaluator. |
| **Schemas** | [`schemas/`](schemas/README.md) | Active | Dedicated HTTP API DTOs (`APIChatRequest`, `APIChatResponse`, `FeedbackRequest`, `AuthContext`). |
| **Shared Utilities** | [`shared/`](shared/README.md) | Active | Telemetry callback/recording (`RAGTelemetryHandler`), PII/secret redaction (`security.py`), and rotating colored/JSON logger (`logger_util.py`). |
| **Tests** | [`tests/`](tests/README.md) | Active | Automated `pytest` suite (`test_p1_production.py`, `test_p2_production.py`). |
| **Infrastructure** | [`infra/`](infra/README.md) | Partial | Local OpenSearch stack ([`docker-compose.yml`](docker-compose.yml)), production [`Dockerfile`](Dockerfile), and Terraform scaffolding (`infra/terraform/`). |

### Supporting Files & Directories
- [`ingestion.md`](ingestion.md) — Quick-start runbook for running batch, reindex, and incremental ingestion.
- [`docker-compose.yml`](docker-compose.yml) — Local single-node OpenSearch (`2.19.1`) and optional OpenSearch Dashboards (`--profile dashboards`).
- [`Dockerfile`](Dockerfile) — Non-root production container image with `/health` check.
- `scratch/visualize_graph.py` — Standalone script that mocks heavy dependencies and prints a Mermaid diagram of the compiled LangGraph workflow.
- `prompts/` — Empty top-level directory; active prompt templates and registry live in [`rag_graph/prompts/`](rag_graph/README.md#prompt-management).
- `logs/` — Runtime logs (`logs/app.log`, `logs/app.json`) and default SQLite metrics DB (`logs/metrics.db`), ignored by `.gitignore`.

---

## Tech Stack

- **API & Validation:** FastAPI, Uvicorn, Pydantic v2, `pydantic-settings`, `python-dotenv`
- **Agentic Orchestration:** LangGraph, LangChain / `langchain-core`
- **LLM, Vision & Embeddings:** OpenAI (`openai>=1.50`), Azure OpenAI, Google Gemini (`google-genai>=1.0`), Ollama (HTTP), SentenceTransformers, FastEmbed
- **Search & Vector Backends:** OpenSearch (`opensearch-py`), Weaviate v4 (`weaviate-client`)
- **Parsers:** `pypdf`, `python-docx`, stdlib `html.parser`, Vision LLM (`image_parser.py`)
- **Testing & Resilience:** `pytest`, `httpx`, `tenacity`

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

### 2. Start the Full Stack with Docker Compose

Run the entire stack (**FastAPI + OpenSearch + Self-Hosted Valkey/Redis + PostgreSQL**) with one command:

```bash
docker compose up -d --build
# Or start only the backing databases if running uvicorn locally:
# docker compose up -d opensearch redis postgres
# Optional OpenSearch Dashboards on http://localhost:5601:
# docker compose --profile dashboards up -d
```

### 3. Configure Environment Variables

Create or edit `rag-platform/.env` (see [`config/README.md`](config/README.md) for all options):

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

# Optional production security
REQUIRE_AUTH=false
API_KEY=change-me
ENABLE_GUARDRAILS=true
ENABLE_PII_REDACTION=true
```

### 4. Ingest Documents

Supports `.pdf` (with scanned-page Vision LLM fallback), `.docx`, `.md`/`.markdown`, `.html`/`.htm`, `.txt`, and images (`.png`, `.jpg`, `.jpeg`, `.webp`, `.gif`, `.bmp`, `.tiff`):

```bash
python -m ingestion.jobs.batch_ingest /path/to/docs --tenant_id default
# Fast ingest without LLM chunk summaries:
python -m ingestion.jobs.batch_ingest /path/to/docs --tenant_id default --skip_summary
```

### 5. Start the API Server

```bash
uvicorn app.main:app --reload --port 8000
```

- Built-in Web Chat & Document Upload UI: `http://localhost:8000/`
- OpenAPI docs: `http://localhost:8000/docs`
- Document upload endpoint: `POST /ingest/upload` (`GET /ingest/supported-types`)
- Liveness / readiness probes: `GET /health`, `GET /ready`

### 6. Run Tests & Offline Evaluation

```bash
# Run pytest suite
pytest -v

# Export telemetry logs to JSONL and evaluate
python -m evaluation.dataset_builder --output logs/eval_dataset.jsonl
python -m evaluation.ragas_runner logs/eval_dataset.jsonl --output logs/eval_report.json
```

---

## Remaining Roadmap

- **Retrieval:** Optional semantic query-result caching and Cohere Rerank provider option.
- **Orchestration:** Dynamic search strategy selector and multi-step agentic reasoning loop.
- **Cloud IaC:** Terraform / Helm / OpenShift deployment manifests in `infra/` once target cloud is chosen.

---

## License

Copyright 2026 gitsabeer

Licensed under the **Apache License, Version 2.0** — see [LICENSE](LICENSE) for full terms.

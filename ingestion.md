# Running Ingestion

Run the CLI entrypoints in [`ingestion/jobs/`](ingestion/README.md#6-jobs--execution-entrypoints) as Python modules from `rag-platform/`.

---

## 1. Prerequisites

1. **Install dependencies** (from `rag-platform/`):
   ```powershell
   pip install -r requirements.txt
   ```
2. **Start your search backend:**
   - **OpenSearch (default, local Docker):**
     ```powershell
     docker compose up -d opensearch
     ```
     Serves HTTP at `http://localhost:9200` (matching `GlobalConfig` defaults).
   - **Weaviate (alternative):** Connect to local Docker (`localhost:8080` / gRPC `50051`) or Weaviate Cloud via `WEAVIATE_URL` and `WEAVIATE_API_KEY`. Pass `--skip_metadata` if running Weaviate-only without OpenSearch.
3. **Configure `.env`** in `rag-platform/.env` (see [config/README.md](config/README.md) for all variables, including `GEMINI_API_KEY` / `OPENAI_API_KEY` for chunk summarization and Vision LLM image parsing, and `EMBEDDING_DIMENSION` if using a custom embedding model).

---

## 2. Batch Ingestion (`batch_ingest.py`)

From `c:\Users\sabdr\dev\ai\rag\v2\rag-platform`:

```powershell
python -m ingestion.jobs.batch_ingest C:\path\to\your\docs `
  --vector_provider opensearch `
  --bm25_provider opensearch `
  --tenant_id default
```

### Supported File Types
- **Documents:** `.pdf` (per-page text + automatic Vision LLM fallback for scanned/image-only pages), `.docx`, `.md`, `.markdown`, `.html`, `.htm`, `.txt`
- **Images (via Vision LLM):** `.png`, `.jpg`, `.jpeg`, `.webp`, `.gif`, `.bmp`, `.tiff`, `.tif`

### CLI Options
- `docs_root` *(required)*: root directory containing documents/images to ingest.
- `--vector_provider`: `opensearch` (default) or `weaviate`.
- `--bm25_provider`: `opensearch` (default) or `weaviate` (auto-skipped when identical to `--vector_provider`).
- `--tenant_id`: tenant identifier (default: `default`). Chunk IDs are deterministic RFC 4122 UUIDv5s per `(tenant_id, doc_id, version, order)`, so re-running ingestion upserts safely without duplicating chunks.
- `--skip_summary`: skip LLM-based chunk summarization for faster ingestion.
- `--skip_bm25`: skip dedicated BM25 indexing.
- `--skip_metadata`: skip dedicated OpenSearch `rag_metadata` indexing (avoids initializing OpenSearch when running Weaviate-only).

---

## 3. Reindexing a Tenant (`reindex.py`)

Purge existing tenant chunks in OpenSearch and rebuild cleanly:

```powershell
python -m ingestion.jobs.reindex C:\path\to\your\docs --tenant_id default --purge
```

---

## 4. Incremental Change Watching (`watch_changes.py`)

`ingestion/jobs/watch_changes.py` provides `DocumentChangeEvent`, `process_change_event(...)`, `scan_changed_files(...)`, and `watch_directory(...)` for SHA-256 diff-based incremental ingestion or event-bus integration.

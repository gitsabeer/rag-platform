To start batch ingestion, run the CLI entrypoint [batch_ingest.py](file:///c:/Users/sabdr/dev/ai/rag/v2/rag-platform/ingestion/jobs/batch_ingest.py) as a Python module from the `rag-platform` directory:

### 1. Prerequisites
1. **Install dependencies** (from `rag-platform/`):
   ```powershell
   pip install -r requirements.txt
   # Optional, depending on file types you ingest:
   pip install pypdf python-docx
   ```
2. **Start your search backend:**
   - **OpenSearch** (default) at `http://localhost:9200` (configured via `OPENSEARCH_URL`, `OPENSEARCH_USER`, `OPENSEARCH_PASSWORD` in `.env`), **or**
   - **Weaviate** at `localhost:8080` / gRPC `50051` (or Weaviate Cloud via `WEAVIATE_URL` and `WEAVIATE_API_KEY`).
3. **Configure `.env`** in `rag-platform/.env` (see [config/README.md](file:///c:/Users/sabdr/dev/ai/rag/v2/rag-platform/config/README.md) for all variables, including `GEMINI_API_KEY` / `OPENAI_API_KEY` if LLM summarization is enabled).

### 2. Run Batch Ingestion
From `c:\Users\sabdr\dev\ai\rag\v2\rag-platform`:

```powershell
python -m ingestion.jobs.batch_ingest C:\path\to\your\docs `
  --vector_provider opensearch `
  --bm25_provider opensearch `
  --tenant_id default
```

- `docs_root` *(required)*: folder containing `.pdf`, `.md`, `.txt`, or `.html` files.
- `--vector_provider`: `opensearch` (default) or `weaviate`.
- `--bm25_provider`: `opensearch` (default) or `weaviate` (when both match, redundant BM25 indexing is automatically skipped).
- `--tenant_id`: tenant identifier (default: `default`).

---

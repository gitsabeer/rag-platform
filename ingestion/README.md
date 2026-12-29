# `ingestion` — Document Ingestion & Indexing Pipeline

The `ingestion` module implements the end-to-end offline (and planned incremental/streaming) pipeline that loads raw documents from external sources, parses them into clean text, splits them into semantic chunks, enriches them with metadata and LLM-generated summaries, and indexes them into vector, BM25, and metadata stores.

---

## Pipeline Flow

```mermaid
flowchart LR
    A["Connectors<br/>(RawDocument)"] --> B["Parsers<br/>(ParsedDocument)"]
    B --> C["Chunking<br/>(Chunk[])"]
    C --> D["Enrichment<br/>(Metadata + Summary)"]
    D --> E1["Vector Indexer"]
    D --> E2["BM25 Indexer"]
    D --> E3["Metadata Indexer"]
```

---

## Submodules & Files

### 1. `connectors/` — Document Sources

| File | Status | Description |
| :--- | :--- | :--- |
| `filesystem.py` | Implemented | Provides `load_from_directory(root, source, tenant_id)` (streams `.pdf`, `.docx`, `.md`/`.markdown`, `.txt`, `.html`/`.htm`, and image files as `RawDocument`) and `FilesystemConnector` (scans all files with SHA-256 `doc_id` and MIME metadata). |
| `s3.py` | Placeholder | Planned AWS S3 / object storage connector. |
| `notion.py` | Placeholder | Planned Notion workspace connector. |
| `confluence.py` | Placeholder | Planned Atlassian Confluence connector. |

### 2. `parsers/` — Format Extraction

| File | Status | Description |
| :--- | :--- | :--- |
| `dispatcher.py` | Implemented | `parse_document(doc)` dispatches by file extension (`doc.metadata["ext"]`) to the format-specific parser, falling back to UTF-8 plain text decoding. |
| `pdf_parser.py` | Implemented | `parse_pdf(doc)` extracts per-page text via `pypdf.PdfReader` (with safe fallback if `pypdf` is unavailable). |
| `docx_parser.py` | Implemented | `parse_docx(doc)` extracts paragraph text from Word documents via `python-docx`. |
| `markdown_parser.py` | Implemented | `parse_markdown(doc)` decodes `.md` / `.markdown` content into `ParsedDocument`. |
| `html_parser.py` | Implemented | `parse_html(doc)` decodes `.html` / `.htm` content into `ParsedDocument`. |
| `text_parser.py` | Implemented | `parse_text(doc)` decodes plain `.txt` files into `ParsedDocument`. |
| `image_parser.py` | Implemented | `parse_image(doc, llm_gateway)` uses a Vision LLM via `LLMGateway.analyze_image()` and the `image_extract` prompt to transcribe text, Markdown tables, and diagram/chart descriptions from `.png`, `.jpg`, `.jpeg`, `.webp`, `.gif`, `.bmp`, and `.tiff` files. |

### 3. `chunking/` — Text Splitting

| File | Status | Description |
| :--- | :--- | :--- |
| `semantic_chunker.py` | Implemented | Provides two chunking paths: `semantic_chunk(doc, max_chars=1200, overlap_chars=200)` (paragraph-based chunking with UUIDs and order metadata) and `SemanticChunker` (sentence-based splitting up to `max_tokens=512` with `SentenceTransformer` embeddings). |
| `table_handler.py` | Placeholder | Planned structured table extraction and preservation. |

### 4. `enrichment/` — Metadata & Summarization

| File | Status | Description |
| :--- | :--- | :--- |
| `metadata_enricher.py` | Partial | `enrich_metadata(chunk, extra)` attaches extra metadata and derives `doc_type` (`"markdown"`, `"pdf"`, `"text"`). |
| `summarizer.py` | Implemented | Uses `LLMGateway` and the `summary_enrich` prompt from `rag_graph.prompts` via `add_summaries(chunks, llm_gateway)`, `summarize_chunk(chunk, llm)`, and `summarize_document(doc, llm)`. |

### 5. `indexing/` — Storage Writers

| File | Status | Description |
| :--- | :--- | :--- |
| `vector_indexer.py` | Implemented | `index_vectors(chunks, embedding_client, vector_client, batch_size=32)` embeds chunk batches and upserts vectors + ACL/tenant metadata into `VectorClient`. Also includes a threaded `VectorIndexer` class. |
| `bm25_indexer.py` | Implemented | `index_bm25(chunks, bm25_client)` indexes text and metadata via `BM25Client`. Also includes an in-memory `BM25Indexer` helper (`BM25Okapi`). |
| `metadata_indexer.py` | Implemented | `index_metadata(chunks, metadata_client, batch_size=100)` bulk-indexes chunk metadata (`id`, `doc_id`, `tenant_id`, `visible_to`, `visibility`, `order`, `version`) into a dedicated metadata index for fast document discovery. |

### 6. `jobs/` — Execution Entrypoints

| File | Status | Description |
| :--- | :--- | :--- |
| `batch_ingest.py` | Implemented | CLI entrypoint (`run_batch_ingest` + `main`) that runs the full pipeline: load → parse → chunk → enrich → summarize → vector/BM25/metadata index. Automatically skips redundant BM25 indexing when `vector_provider == bm25_provider`. |
| `reindex.py` | Stub | Planned job to rebuild indices for a specific source or tenant. |
| `watch_changes.py` | Stub | Planned message-bus consumer (Kafka / Service Bus / PubSub) for incremental `document_changed` events. |

---

## Running Batch Ingestion

From `rag-platform/`:

```bash
python -m ingestion.jobs.batch_ingest ./path/to/documents \
  --vector_provider opensearch \
  --bm25_provider opensearch \
  --tenant_id default
```

### CLI Arguments

| Argument | Default | Description |
| :--- | :--- | :--- |
| `docs_root` *(positional)* | *(required)* | Root directory containing documents to ingest. |
| `--vector_provider` | `global_config.vector_db_provider` | Vector DB backend (`opensearch` or `weaviate`). |
| `--bm25_provider` | `global_config.bm25_db_provider` | BM25 backend (`opensearch` or `weaviate`). |
| `--tenant_id` | `global_config.default_tenant_id` | Tenant identifier for multi-tenant routing/isolation. |
| `--skip_summary` | `False` | Skip LLM-based chunk summarization during enrichment. |
| `--skip_bm25` | `False` | Skip dedicated BM25 indexing (also auto-skipped when `vector_provider == bm25_provider`). |
| `--skip_metadata` | `False` | Skip dedicated metadata indexing. |

---

## Known Notes & TODOs

- Complete HTML tag stripping in `html_parser.py` and rich metadata extraction (title, author, section headers, dates) in `metadata_enricher.py`.
- Implement planned connectors (`s3.py`, `notion.py`, `confluence.py`), table extraction (`table_handler.py`), `reindex.py`, and incremental `watch_changes.py`.

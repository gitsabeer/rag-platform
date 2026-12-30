# `ingestion` — Document Ingestion & Indexing Pipeline

The `ingestion` module implements the end-to-end batch, reindex, and incremental document pipeline: loading raw documents/images, parsing them into clean text (including Vision LLM extraction), splitting into idempotent semantic chunks with page metadata, enriching with metadata and LLM summaries, and indexing into vector, BM25, and metadata stores.

---

## Pipeline Flow

```mermaid
flowchart LR
    A["Connectors<br/>(RawDocument)"] --> B["Parsers<br/>(PDF + Vision Fallback, HTML,<br/>DOCX, MD, TXT, Image)"]
    B --> C["Semantic Chunker<br/>(UUIDv5 + Page Metadata)"]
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
| `filesystem.py` | Implemented | Provides `load_from_directory(root, source, tenant_id)` (streams `.pdf`, `.docx`, `.md`/`.markdown`, `.txt`, `.html`/`.htm`, and image files with MIME metadata) and `FilesystemConnector` (SHA-256 `doc_id` scanning). |
| `s3.py` | Implemented | `S3Connector` / `load_from_s3` streams supported files from AWS S3 / S3-compatible buckets (lazy `boto3`, pagination, ETag versioning, tenant/ACL metadata). |
| `notion.py` | Implemented | `NotionConnector` queries Notion databases and pages via REST API, recursively rendering blocks (headings, lists, code, tables) into Markdown `RawDocument`s. |
| `confluence.py` | Implemented | `ConfluenceConnector` fetches pages by space key or CQL (Basic Auth or Bearer PAT) and emits wrapped HTML `RawDocument`s for `html_parser`. |
| `web_url.py` | Implemented | `WebURLConnector` fetches HTTP/HTTPS URLs (with optional same-host depth crawling & scheme validation) into HTML/Markdown/text `RawDocument`s. |
| `sql_connector.py` | Implemented | `SQLConnector` runs validated read-only `SELECT`/`WITH` queries on SQLite or PostgreSQL and converts rows into Markdown `RawDocument`s. |
| `rest_api.py` | Implemented | `RestAPIConnector` fetches paginated JSON records from any REST API (`items_path`, `next_page_path`, Bearer/API-Key auth) into Markdown `RawDocument`s. |

### 2. `parsers/` — Format Extraction

| File | Status | Description |
| :--- | :--- | :--- |
| `dispatcher.py` | Implemented | `parse_document(doc, llm_gateway=None)` dispatches by `doc.metadata["ext"]` to the format-specific parser, passing `llm_gateway` to `parse_pdf` and `parse_image`. |
| `pdf_parser.py` | Implemented | `parse_pdf(doc, llm_gateway=None)` extracts per-page text with `[Page N]` markers via `pypdf.PdfReader`, tracks `page_count`, and falls back to `parse_image()` for scanned/image-only pages when `llm_gateway` is supplied. |
| `docx_parser.py` | Implemented | `parse_docx(doc)` extracts paragraph text from `.docx` documents via `python-docx`. |
| `markdown_parser.py` | Implemented | `parse_markdown(doc)` decodes `.md` / `.markdown` content into `ParsedDocument`. |
| `html_parser.py` | Implemented | `parse_html(doc)` strips `<script>`, `<style>`, `<noscript>`, `<svg>`, and HTML tags via stdlib `HTMLParser`, unescapes entities, and extracts `<title>` into metadata. |
| `text_parser.py` | Implemented | `parse_text(doc)` decodes plain `.txt` files into `ParsedDocument`. |
| `image_parser.py` | Implemented | `parse_image(doc, llm_gateway)` uses a Vision LLM via `LLMGateway.analyze_image()` and the `image_extract` prompt to transcribe text, Markdown tables, and chart/diagram descriptions from `.png`, `.jpg`, `.jpeg`, `.webp`, `.gif`, `.bmp`, and `.tiff` files (with `max_image_size_mb` guardrails). |

### 3. `chunking/` — Text Splitting

| File | Status | Description |
| :--- | :--- | :--- |
| `semantic_chunker.py` | Implemented | `semantic_chunk(doc, max_chars=1200, overlap_chars=200)` performs section-aware paragraph chunking with deterministic RFC 4122 `uuid5` chunk & `parent_id` IDs, propagates `[Page N]` page numbers, document `title`, and active `section` headings (including onto table chunks), and delegates tables to `table_handler` (`has_table` metadata). |
| `table_handler.py` | Implemented | Extracts Markdown & HTML tables (`extract_markdown_tables`, `html_tables_to_markdown`), segments prose vs. tables (`segment_text_and_tables`), and splits oversized tables while repeating the header row (`split_large_table`). |

### 4. `enrichment/` — Metadata & Summarization

| File | Status | Description |
| :--- | :--- | :--- |
| `metadata_enricher.py` | Implemented | `enrich_metadata(chunk, extra)` extracts structured `doc_type`, `source_type`, `title`, `section`, `parent_id`, `author`, `dates`, salient acronym-preserving `keywords`, `word_count`, and `char_count`. |
| `summarizer.py` | Implemented | Uses `LLMGateway` and the `summary_enrich` prompt from `rag_graph.prompts` via `add_summaries(chunks, llm_gateway)`, `summarize_chunk(chunk, llm)`, and `summarize_document(doc, llm)`. |

### 5. `indexing/` — Storage Writers

| File | Status | Description |
| :--- | :--- | :--- |
| `vector_indexer.py` | Implemented | `index_vectors(chunks, embedding_client, vector_client, batch_size=32)` embeds chunk batches (supporting both `LLMGateway` and direct `EmbeddingClient`) and upserts vectors + ACL/tenant metadata into `VectorClient`. |
| `bm25_indexer.py` | Implemented | `index_bm25(chunks, bm25_client)` indexes text and full ACL/tenant metadata via `BM25Client`. |
| `metadata_indexer.py` | Implemented | `index_metadata(chunks, metadata_client, batch_size=100)` bulk-indexes chunk metadata (`id`, `doc_id`, `tenant_id`, `visible_to`, `visibility`, `order`, `version`) into a dedicated metadata index. |

### 6. `jobs/` — Execution Entrypoints

| File | Status | Description |
| :--- | :--- | :--- |
| `batch_ingest.py` | Implemented | Multi-source CLI (`--source filesystem\|s3\|confluence\|notion\|url\|sql\|api`) with optional raw+parsed `ObjectStore` archival (`--skip_archive` to disable). |
| `reindex.py` | Implemented | Tenant reindex CLI with optional `--purge` (OpenSearch `delete_by_query` for `tenant_id`) before re-running `run_batch_ingest`. |
| `watch_changes.py` | Implemented | Incremental ingestion via `DocumentChangeEvent`, `process_change_event(...)` (including real `delete_by_doc_id` across vector/BM25/metadata stores), SHA-256 diffing (`scan_changed_files`), and polling `watch_directory(...)`. |
| `event_worker.py` | Implemented | Async event-driven ingestion worker (`RedisStreamIngestionQueue` with consumer groups + DLQ, `InMemoryIngestionQueue` fallback, `process_stream_batch`, and CLI `python -m ingestion.jobs.event_worker --consumer worker-1`). |

### 7. `storage/` — Raw & Parsed Object Storage Archival

| File | Status | Description |
| :--- | :--- | :--- |
| `object_store.py` | Implemented | `LocalObjectStore` (default local archive under `logs/object_store/`), `S3ObjectStore` (AWS S3 & self-hosted MinIO via `OBJECT_STORE_ENDPOINT_URL`), `NullObjectStore`, and `build_object_store()`. Archives both raw originals and parsed Markdown and powers `GET /ingest/documents/{doc_id}/download`. |

---

## CLI Usage

```bash
# Batch ingest from local directory
python -m ingestion.jobs.batch_ingest ./path/to/documents \
  --vector_provider opensearch \
  --bm25_provider opensearch \
  --tenant_id default

# Batch ingest from S3, Confluence, or Notion
python -m ingestion.jobs.batch_ingest --source s3 --s3_bucket my-bucket --s3_prefix docs/ --tenant_id acme
python -m ingestion.jobs.batch_ingest --source confluence --confluence_url https://org.atlassian.net/wiki --confluence_space ENG --tenant_id acme
python -m ingestion.jobs.batch_ingest --source notion --notion_database_id <db-id> --tenant_id acme

# Purge and reindex a tenant
python -m ingestion.jobs.reindex ./path/to/documents --tenant_id default --purge
```

### `batch_ingest.py` Arguments

| Argument | Default | Description |
| :--- | :--- | :--- |
| `docs_root` *(positional)* | *(required)* | Root directory containing documents/images to ingest. |
| `--vector_provider` | `global_config.vector_db_provider` | Vector DB backend (`opensearch` or `weaviate`). |
| `--bm25_provider` | `global_config.bm25_db_provider` | BM25 backend (`opensearch` or `weaviate`). |
| `--tenant_id` | `global_config.default_tenant_id` | Tenant identifier for multi-tenant isolation. |
| `--skip_summary` | `False` | Skip LLM-based chunk summarization during enrichment. |
| `--skip_bm25` | `False` | Skip dedicated BM25 indexing (auto-skipped when `vector_provider == bm25_provider`). |
| `--skip_metadata` | `False` | Skip dedicated OpenSearch `rag_metadata` indexing. |

---

## Remaining TODOs

- Connect `watch_changes.py` `process_change_event()` to a Kafka / Service Bus consumer for distributed streaming ingestion.
- Add CLI `--source` flags in `batch_ingest.py` to invoke `S3Connector`, `ConfluenceConnector`, and `NotionConnector` directly from the CLI.

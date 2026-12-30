"""
CLI/cron job to ingest sources
"""

import argparse
import os
import sys
from typing import Any, Iterable, Optional

from config.settings import global_config
from ingestion.connectors.confluence import ConfluenceConnector
from ingestion.connectors.filesystem import load_from_directory
from ingestion.connectors.notion import NotionConnector
from ingestion.connectors.s3 import S3Connector
from ingestion.parsers.dispatcher import parse_document
from ingestion.chunking.semantic_chunker import semantic_chunk
from ingestion.enrichment.metadata_enricher import enrich_metadata
from ingestion.enrichment.summarizer import add_summaries
from ingestion.indexing.vector_indexer import index_vectors
from ingestion.indexing.bm25_indexer import index_bm25
from ingestion.indexing.metadata_indexer import index_metadata
from llm_gateway.gemini_client import GeminiClient
from llm_gateway.local_client import LocalClient
from llm_gateway.openai_client import OpenAIClient
from llm_gateway.router import LLMGateway
from retrieval.base import BaseRetrievalClient
from retrieval.bm25_client import BM25Client
from retrieval.factory import RetrievalFactory
from retrieval.models import RawDocument
from retrieval.vector_client import VectorClient
from shared.logger_util import get_logger

logger = get_logger(__name__)

# Default chunker settings you can tune
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200


def build_llm_gateway() -> LLMGateway:
    openai_client = (
        OpenAIClient(
            api_key=global_config.openai_api_key,
            chat_model_default=global_config.openai_chat_model,
            embedding_model_default=global_config.openai_embedding_model,
            vision_model_default=global_config.openai_vision_model,
        )
        if global_config.openai_api_key
        else None
    )
    gemini_client = (
        GeminiClient(
            api_key=global_config.gemini_api_key,
            chat_model_default=global_config.gemini_chat_model,
            vision_model_default=global_config.gemini_vision_model,
        )
        if global_config.gemini_api_key
        else None
    )
    local_client = LocalClient(
        chat_model_default=global_config.local_chat_model,
        embedding_model_default=global_config.local_embedding_model,
        vision_model_default=global_config.local_vision_model,
    )
    return LLMGateway(
        openai_client=openai_client,
        gemini_client=gemini_client,
        local_client=local_client,
    )


def load_documents_for_source(
    source: str,
    tenant_id: str = global_config.default_tenant_id,
    docs_root: Optional[str] = None,
    s3_bucket: Optional[str] = None,
    s3_prefix: str = "",
    s3_region: Optional[str] = None,
    s3_endpoint_url: Optional[str] = None,
    confluence_url: Optional[str] = None,
    confluence_space: Optional[str] = None,
    confluence_cql: Optional[str] = None,
    confluence_email: Optional[str] = None,
    confluence_token: Optional[str] = None,
    confluence_bearer: Optional[str] = None,
    notion_token: Optional[str] = None,
    notion_database_id: Optional[str] = None,
    notion_query: str = "",
) -> Iterable[RawDocument]:
    """Loads RawDocuments from the requested connector source (filesystem, s3, confluence, notion)."""
    src = (source or "filesystem").strip().lower()

    if src == "filesystem":
        if not docs_root or not os.path.exists(docs_root):
            raise ValueError(f"Filesystem source requires an existing docs_root path (got: {docs_root!r}).")
        return load_from_directory(docs_root, tenant_id=tenant_id)

    if src == "s3":
        if not s3_bucket:
            raise ValueError("S3 source requires --s3_bucket.")
        connector = S3Connector(
            bucket=s3_bucket,
            prefix=s3_prefix or "",
            region_name=s3_region,
            endpoint_url=s3_endpoint_url,
            tenant_id=tenant_id,
        )
        return connector.load_documents()

    if src == "confluence":
        base_url = confluence_url or os.getenv("CONFLUENCE_URL", "")
        if not base_url:
            raise ValueError("Confluence source requires --confluence_url or CONFLUENCE_URL.")
        connector = ConfluenceConnector(
            base_url=base_url,
            email=confluence_email or os.getenv("CONFLUENCE_EMAIL"),
            api_token=confluence_token or os.getenv("CONFLUENCE_API_TOKEN"),
            bearer_token=confluence_bearer or os.getenv("CONFLUENCE_BEARER_TOKEN"),
            tenant_id=tenant_id,
        )
        if confluence_cql:
            return connector.fetch_by_cql(confluence_cql)
        if confluence_space:
            return connector.fetch_space_pages(confluence_space)
        raise ValueError("Confluence source requires --confluence_space or --confluence_cql.")

    if src == "notion":
        token = notion_token or os.getenv("NOTION_API_TOKEN", "")
        if not token:
            raise ValueError("Notion source requires --notion_token or NOTION_API_TOKEN.")
        connector = NotionConnector(api_token=token, tenant_id=tenant_id)
        if notion_database_id:
            return connector.fetch_database(notion_database_id)
        return connector.search_pages(query=notion_query or "")

    raise ValueError(f"Unsupported ingestion source '{source}'. Expected: filesystem, s3, confluence, notion.")


def run_batch_ingest(
    root_dir: Optional[str],
    llm_gateway: LLMGateway,
    embedding_client: Any,
    vector_client: VectorClient,
    bm25_client: BM25Client | None = None,
    metadata_client: BaseRetrievalClient | None = None,
    tenant_id: str = global_config.default_tenant_id,
    add_summary: bool = True,
    skip_bm25: bool = False,
    skip_metadata: bool = False,
    raw_docs: Optional[Iterable[RawDocument]] = None,
):
    """
    Parsing: Files/Connectors -> RawDocument -> ParsedDocument
    Chunking: ParsedDocument -> List of Chunk objects
    Enrichment: Add summaries/metadata to Chunk objects
    Storage (The "Write" phase):
    vector_indexer.py -> VectorClient.upsert() -> DATABASE WRITE
    metadata_indexer.py -> OpenSearchClient.metadata_bulk_index() -> DATABASE WRITE
    """
    source_label = root_dir or "connector"
    logger.info(f"Starting batch ingestion from '{source_label}' (tenant_id={tenant_id})")

    loaded_docs = (
        list(raw_docs)
        if raw_docs is not None
        else list(load_from_directory(root_dir or ".", tenant_id=tenant_id))
    )
    parsed_docs = [
        d for d in (parse_document(r, llm_gateway=llm_gateway) for r in loaded_docs)
        if d is not None
    ]

    all_chunks = []
    for pd in parsed_docs:
        for ch in semantic_chunk(pd, max_chars=CHUNK_SIZE, overlap_chars=CHUNK_OVERLAP):
            ch = enrich_metadata(ch)
            all_chunks.append(ch)

    if not all_chunks:
        logger.warning(f"No supported documents/chunks found in '{source_label}'. Nothing to index.")
        return 0

    logger.info(f"Prepared {len(all_chunks)} chunks from {len(parsed_docs)} documents.")

    if add_summary:
        all_chunks = list(add_summaries(all_chunks, llm_gateway))

    # Index into vector DB
    index_vectors(all_chunks, embedding_client, vector_client)

    # In modern databases like OpenSearch and Weaviate, this is usually redundant if using the same index for both.
    if not skip_bm25 and bm25_client is not None:
        index_bm25(all_chunks, bm25_client)

    # Metadata-only index for fast document discovery and tenant lookups
    if not skip_metadata and metadata_client is not None:
        index_metadata(all_chunks, metadata_client)

    logger.info(f"Batch ingestion completed successfully ({len(all_chunks)} chunks indexed).")
    return len(all_chunks)


def main():
    parser = argparse.ArgumentParser(description="Batch ingest documents from filesystem, S3, Confluence, or Notion.")
    parser.add_argument(
        "docs_root",
        nargs="?",
        default=None,
        type=str,
        help="Root directory containing documents to ingest (required when --source filesystem).",
    )
    parser.add_argument(
        "--source",
        default="filesystem",
        type=str,
        choices=["filesystem", "s3", "confluence", "notion"],
        help="Document connector source (default: filesystem).",
    )
    # S3 connector options
    parser.add_argument("--s3_bucket", default=None, type=str, help="S3 bucket name (for --source s3).")
    parser.add_argument("--s3_prefix", default="", type=str, help="S3 key prefix (for --source s3).")
    parser.add_argument("--s3_region", default=None, type=str, help="AWS region (for --source s3).")
    parser.add_argument("--s3_endpoint_url", default=None, type=str, help="Custom S3/MinIO endpoint URL.")
    # Confluence connector options
    parser.add_argument("--confluence_url", default=None, type=str, help="Confluence base URL.")
    parser.add_argument("--confluence_space", default=None, type=str, help="Confluence space key.")
    parser.add_argument("--confluence_cql", default=None, type=str, help="Confluence CQL query.")
    parser.add_argument("--confluence_email", default=None, type=str, help="Confluence email (or CONFLUENCE_EMAIL).")
    parser.add_argument("--confluence_token", default=None, type=str, help="Confluence API token (or CONFLUENCE_API_TOKEN).")
    parser.add_argument("--confluence_bearer", default=None, type=str, help="Confluence Bearer PAT (or CONFLUENCE_BEARER_TOKEN).")
    # Notion connector options
    parser.add_argument("--notion_token", default=None, type=str, help="Notion integration token (or NOTION_API_TOKEN).")
    parser.add_argument("--notion_database_id", default=None, type=str, help="Notion database ID to ingest.")
    parser.add_argument("--notion_query", default="", type=str, help="Optional Notion search query when not using --notion_database_id.")

    parser.add_argument(
        "--vector_provider",
        default=global_config.vector_db_provider,
        type=str,
        choices=["opensearch", "weaviate"],
        help="Vector DB client to use.",
    )
    parser.add_argument(
        "--bm25_provider",
        default=global_config.bm25_db_provider,
        type=str,
        choices=["opensearch", "weaviate"],
        help="BM25 client to use.",
    )
    parser.add_argument(
        "--tenant_id",
        default=global_config.default_tenant_id,
        type=str,
        help="Tenant ID for routing.",
    )
    parser.add_argument(
        "--skip_summary",
        action="store_true",
        help="Skip LLM-based chunk summarization during enrichment.",
    )
    parser.add_argument(
        "--skip_bm25",
        action="store_true",
        help="Skip dedicated BM25 indexing.",
    )
    parser.add_argument(
        "--skip_metadata",
        action="store_true",
        help="Skip dedicated metadata indexing.",
    )
    args = parser.parse_args()

    try:
        raw_docs = list(
            load_documents_for_source(
                source=args.source,
                tenant_id=args.tenant_id,
                docs_root=args.docs_root,
                s3_bucket=args.s3_bucket,
                s3_prefix=args.s3_prefix,
                s3_region=args.s3_region,
                s3_endpoint_url=args.s3_endpoint_url,
                confluence_url=args.confluence_url,
                confluence_space=args.confluence_space,
                confluence_cql=args.confluence_cql,
                confluence_email=args.confluence_email,
                confluence_token=args.confluence_token,
                confluence_bearer=args.confluence_bearer,
                notion_token=args.notion_token,
                notion_database_id=args.notion_database_id,
                notion_query=args.notion_query,
            )
        )
    except ValueError as exc:
        print(f"\n[ERROR] {exc}")
        parser.print_help()
        sys.exit(1)

    llm_gateway = build_llm_gateway()
    factory = RetrievalFactory()

    skip_bm25 = args.skip_bm25 or (args.vector_provider == args.bm25_provider)

    embedding_client = llm_gateway.get_embedding_client()
    vector_client = factory.get_vector_client(provider=args.vector_provider)
    bm25_client = (
        None if skip_bm25 else factory.get_bm25_client(provider=args.bm25_provider)
    )
    metadata_client = (
        None
        if args.skip_metadata
        else factory.get_metadata_client(provider="opensearch", index_name="rag_metadata")
    )

    run_batch_ingest(
        root_dir=args.docs_root or f"{args.source}",
        llm_gateway=llm_gateway,
        embedding_client=embedding_client,
        vector_client=vector_client,
        bm25_client=bm25_client,
        metadata_client=metadata_client,
        tenant_id=args.tenant_id,
        add_summary=not args.skip_summary,
        skip_bm25=skip_bm25,
        skip_metadata=args.skip_metadata,
        raw_docs=raw_docs,
    )


if __name__ == "__main__":
    main()
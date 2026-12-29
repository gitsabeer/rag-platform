"""
CLI/cron job to ingest sources
"""

import argparse
import os
import sys
from typing import Any

from config.settings import global_config
from ingestion.connectors.filesystem import load_from_directory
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


def run_batch_ingest(
    root_dir: str,
    llm_gateway: LLMGateway,
    embedding_client: Any,
    vector_client: VectorClient,
    bm25_client: BM25Client | None = None,
    metadata_client: BaseRetrievalClient | None = None,
    tenant_id: str = global_config.default_tenant_id,
    add_summary: bool = True,
    skip_bm25: bool = False,
    skip_metadata: bool = False,
):
    """
    Parsing: Files -> RawDocument -> ParsedDocument
    Chunking: ParsedDocument -> List of Chunk objects
    Enrichment: Add summaries/metadata to Chunk objects
    Storage (The "Write" phase):
    vector_indexer.py -> VectorClient.upsert() -> DATABASE WRITE
    metadata_indexer.py -> OpenSearchClient.metadata_bulk_index() -> DATABASE WRITE
    """
    logger.info(f"Starting batch ingestion from '{root_dir}' (tenant_id={tenant_id})")

    raw_docs = list(load_from_directory(root_dir, tenant_id=tenant_id))
    parsed_docs = [
        d for d in (parse_document(r, llm_gateway=llm_gateway) for r in raw_docs)
        if d is not None
    ]

    all_chunks = []
    for pd in parsed_docs:
        for ch in semantic_chunk(pd, max_chars=CHUNK_SIZE, overlap_chars=CHUNK_OVERLAP):
            ch = enrich_metadata(ch)
            all_chunks.append(ch)

    if not all_chunks:
        logger.warning(f"No supported documents/chunks found in '{root_dir}'. Nothing to index.")
        return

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


def main():
    parser = argparse.ArgumentParser(description="Batch ingest documents.")
    parser.add_argument("docs_root", type=str, help="Root directory containing documents to ingest.")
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

    if not args.docs_root or not os.path.exists(args.docs_root):
        print("\n[ERROR] Please provide a valid folder name for 'docs_root'.")
        print(f"Path not found: {args.docs_root}")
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
        root_dir=args.docs_root,
        llm_gateway=llm_gateway,
        embedding_client=embedding_client,
        vector_client=vector_client,
        bm25_client=bm25_client,
        metadata_client=metadata_client,
        tenant_id=args.tenant_id,
        add_summary=not args.skip_summary,
        skip_bm25=skip_bm25,
        skip_metadata=args.skip_metadata,
    )


if __name__ == "__main__":
    main()
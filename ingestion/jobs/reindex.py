"""
Rebuild index for a source/tenant (optionally purging existing tenant chunks first).
"""

import argparse
import os
import sys
from typing import Any

from config.settings import global_config
from ingestion.jobs.batch_ingest import build_llm_gateway, run_batch_ingest
from retrieval.factory import RetrievalFactory
from shared.logger_util import get_logger

logger = get_logger(__name__)


def purge_tenant_opensearch(client: Any, index_name: str, tenant_id: str) -> int:
    """Deletes all documents belonging to tenant_id in an OpenSearch index."""
    if not hasattr(client, "client") or not hasattr(client.client, "delete_by_query"):
        logger.warning("Underlying client does not support delete_by_query; skipping purge.")
        return 0
    resp = client.client.delete_by_query(
        index=index_name.lower(),
        body={"query": {"term": {"tenant_id": tenant_id}}},
        refresh=True,
    )
    deleted = int(resp.get("deleted", 0))
    logger.info(f"Purged {deleted} documents for tenant '{tenant_id}' from '{index_name}'.")
    return deleted


def main() -> None:
    parser = argparse.ArgumentParser(description="Reindex documents for a tenant.")
    parser.add_argument("docs_root", type=str, help="Root directory containing documents.")
    parser.add_argument("--tenant_id", default=global_config.default_tenant_id, type=str)
    parser.add_argument(
        "--vector_provider",
        default=global_config.vector_db_provider,
        choices=["opensearch", "weaviate"],
    )
    parser.add_argument(
        "--bm25_provider",
        default=global_config.bm25_db_provider,
        choices=["opensearch", "weaviate"],
    )
    parser.add_argument("--purge", action="store_true", help="Delete existing tenant docs before reindexing.")
    parser.add_argument("--skip_summary", action="store_true")
    parser.add_argument("--skip_metadata", action="store_true")
    args = parser.parse_args()

    if not os.path.exists(args.docs_root):
        print(f"[ERROR] Path not found: {args.docs_root}")
        sys.exit(1)

    llm_gateway = build_llm_gateway()
    factory = RetrievalFactory()
    skip_bm25 = args.vector_provider == args.bm25_provider

    vector_client = factory.get_vector_client(provider=args.vector_provider)
    bm25_client = None if skip_bm25 else factory.get_bm25_client(provider=args.bm25_provider)
    metadata_client = (
        None
        if args.skip_metadata
        else factory.get_metadata_client(provider="opensearch", index_name="rag_metadata")
    )

    if args.purge and args.vector_provider == "opensearch":
        purge_tenant_opensearch(vector_client._client, global_config.index_name, args.tenant_id)
        if metadata_client is not None:
            purge_tenant_opensearch(metadata_client, "rag_metadata", args.tenant_id)

    run_batch_ingest(
        root_dir=args.docs_root,
        llm_gateway=llm_gateway,
        embedding_client=llm_gateway.get_embedding_client(),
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

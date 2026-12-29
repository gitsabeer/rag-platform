"""
Store chunk metadata in DB/search
"""
from typing import Iterable, Any
from retrieval.base import BaseRetrievalClient

def index_metadata(
    chunks: Iterable[Any],
    metadata_client: BaseRetrievalClient,
    batch_size: int = 100,
):
    """
    Indexes metadata for each chunk into a metadata search backend.
    """
    batch = []

    for chunk in chunks:
        record = {
            "id": chunk.chunk_id,
            "doc_id": chunk.doc_id,
            "tenant_id": chunk.tenant_id,
            "visible_to": chunk.visible_to,
            "visibility": chunk.visibility,
            "metadata": chunk.metadata,
            "order": chunk.order,
            "version": chunk.version,
        }

        batch.append(record)

        if len(batch) >= batch_size:
            if hasattr(metadata_client, "metadata_bulk_index"):
                metadata_client.metadata_bulk_index(batch)
            else:
                metadata_client.bulk_index(batch)
            batch = []

    if batch:
        if hasattr(metadata_client, "metadata_bulk_index"):
            metadata_client.metadata_bulk_index(batch)
        else:
            metadata_client.bulk_index(batch)

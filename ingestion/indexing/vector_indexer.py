"""
Call LLM Gateway embeddings

Upsert into vector DB
"""

import concurrent.futures
from typing import Iterable, List, Any

from llm_gateway.router import LLMGateway
from retrieval.models import Chunk, EmbeddingRequest
from retrieval.vector_client import VectorClient

# This is where the actual vectors and text are sent to OpenSearch/Weaviate.
# takes the chunks, uses the embedding_client to generate embeddings
# and finally upserts the vector + metadata into the vector DB.
def index_vectors(
    chunks: Iterable[Chunk],
    embedding_client: Any,
    vector_client: VectorClient,
    batch_size: int = 32,
):
    batch: List[Chunk] = []
    for chunk in chunks:
        batch.append(chunk)
        if len(batch) >= batch_size:
            _index_batch(batch, embedding_client, vector_client)
            batch = []
    if batch:
        _index_batch(batch, embedding_client, vector_client)

# Calls the embed endpoint (handles LLMGateway routing or direct EmbeddingClient).
# Then it takes the embeddings + metadata and upserts them.
def _index_batch(
    batch: list[Chunk],
    embedding_client: Any,
    vector_client: VectorClient,
):
    texts = [c.text for c in batch]
    req = EmbeddingRequest(texts=texts)
    if isinstance(embedding_client, LLMGateway):
        emb_resp = embedding_client.embed(req, use_case="indexing")
    else:
        emb_resp = embedding_client.embed(req)
    embeddings = emb_resp.embeddings

    records = []
    for chunk, emb in zip(batch, embeddings):
        records.append(
            {
                "id": chunk.chunk_id,
                "embedding": emb,
                "metadata": {
                    **chunk.metadata,
                    "tenant_id": chunk.tenant_id,
                    "visible_to": chunk.visible_to,
                    "visibility": chunk.visibility,
                },
                "doc_id": chunk.doc_id,
                "text": chunk.text,
            }
        )

    vector_client.upsert(records)


class VectorIndexer:
    def __init__(
        self,
        embedding_gateway: LLMGateway,
        vector_store: Any,
        batch_size: int = 32,
        max_workers: int = 8,
    ):
        self.embedding_gateway = embedding_gateway
        self.vector_store = vector_store
        self.batch_size = batch_size
        self.max_workers = max_workers

    def index_chunks(
        self, chunks: Iterable[Chunk], namespace: str | None = None
    ) -> dict:
        chunk_list = list(chunks)
        count = len(chunk_list)

        if count == 0:
            return {"success": True, "count": 0, "indexed": 0}

        # Build embedding batches
        batches = [
            chunk_list[i : i + self.batch_size]
            for i in range(0, len(chunk_list), self.batch_size)
        ]

        total_indexed = 0

        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = []

            for batch in batches:
                futures.append(
                    executor.submit(
                        self._index_single_batch,
                        batch,
                        namespace,
                    )
                )

            for future in concurrent.futures.as_completed(futures):
                result = future.result()
                total_indexed += result.get("indexed", 0)

        return {
            "success": True,
            "count": count,
            "indexed": total_indexed,
            "namespace": namespace,
        }

    def _index_single_batch(self, batch: List[Chunk], namespace: str | None) -> dict:
        """Embed a single batch and upsert into vector DB."""
        ids = [c.chunk_id for c in batch]
        texts = [c.text for c in batch]

        # Get embeddings from LLM Gateway
        embeddings_response = self.embedding_gateway.embed(
            model="all-MiniLM-L6-v2", texts=texts
        )

        if embeddings_response.status != "success":
            return {"success": False, "error": embeddings_response.error}

        embeddings = embeddings_response.embeddings
        if len(embeddings) != len(batch):
            return {"success": False, "error": "Embeddings count mismatch"}

        # Prepare metadata for vector DB
        metadata_list = []
        for chunk in batch:
            meta = dict(chunk.metadata)
            meta["chunk_id"] = chunk.chunk_id
            meta["doc_id"] = chunk.doc_id
            meta["text"] = chunk.text
            # Add summary if present
            if chunk.summary:
                meta["summary"] = chunk.summary
            metadata_list.append(meta)

        # Upsert into vector store
        try:
            self.vector_store.upsert(
                namespace=namespace,
                ids=ids,
                embeddings=embeddings,
                metadata=metadata_list,
            )
            return {"success": True, "indexed": len(batch)}
        except Exception as e:
            return {"success": False, "error": str(e)}

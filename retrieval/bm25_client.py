from typing import Any, Dict, List
from retrieval.base import BaseRetrievalClient

class BM25Client:
    """
    Factory/Facade for BM25 search clients.
    """
    def __init__(
        self, 
        underlying_client: BaseRetrievalClient 
    ):
        if underlying_client:
            self._client = underlying_client
        else:
            raise ValueError("BM25 client not implemented yet")

    def index(self, doc_id: str, text: str, metadata: Dict[str, Any]):
        """
        Index a single document into BM25.
        """
        return self._client.index(doc_id, text, metadata)

    def search(
        self, 
        query: str, 
        k: int = 5, 
        filters: Dict[str, Any] | None = None
    ) -> List[Dict[str, Any]]:
        """
        Performs BM25 search.
        Returns:
        [
          {"chunk_id": "...", "doc_id": "...", "text": "...", "metadata": {...}, "score": float},
          ...
        ]
        """
        return self._client.search(query, k, filters)

    def bulk_index(self, items: List[Dict[str, Any]]):
        """
        Bulk index multiple documents.
        items = [{"id": "...", "text": "...", "metadata": {...}}]
        """
        if hasattr(self._client, "bulk_index"):
            return self._client.bulk_index(items)
        else:
            for item in items:
                self.index(item["id"], item["text"], item["metadata"])

    def delete_by_doc_id(self, doc_id: str, tenant_id: str) -> int:
        return self._client.delete_by_doc_id(doc_id=doc_id, tenant_id=tenant_id)

    def list_documents(
        self,
        tenant_id: str,
        subject: str | None = None,
        limit: int = 200,
    ) -> List[Dict[str, Any]]:
        return self._client.list_documents(tenant_id=tenant_id, subject=subject, limit=limit)
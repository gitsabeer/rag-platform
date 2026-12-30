from typing import Any, Dict, List
from config.settings import global_config
from retrieval.base import BaseRetrievalClient

class VectorClient:
    """
    Factory/Facade for Vector search clients.
    """
    def __init__(
        self, 
        index_name: str | None = None,
        underlying_client: BaseRetrievalClient = None
    ):
        self.index_name = index_name or global_config.index_name

        if underlying_client:
            self._client = underlying_client
        else:
           raise ValueError("Vector client provider must be passed via underlying_client")

    def upsert(self, records: List[Dict[str, Any]]):
        return self._client.upsert(records)

    def search(self, embedding: List[float], k: int, filters: Dict[str, Any] | None = None):
        return self._client.search(embedding, k, filters)

    def delete_by_doc_id(self, doc_id: str, tenant_id: str) -> int:
        return self._client.delete_by_doc_id(doc_id=doc_id, tenant_id=tenant_id)

    def list_documents(
        self,
        tenant_id: str,
        subject: str | None = None,
        limit: int = 200,
    ) -> List[Dict[str, Any]]:
        return self._client.list_documents(tenant_id=tenant_id, subject=subject, limit=limit)

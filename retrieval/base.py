from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

class BaseRetrievalClient(ABC):
    """
    Interface for retrieval clients (OpenSearch, Weaviate, etc.)
    Ensures consistency across different backend providers.
    """

    @abstractmethod
    def search(
        self, 
        query_or_embedding: str | List[float], 
        k: int, 
        filters: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Perform either Vector or BM25 search.
        """

    @abstractmethod
    def upsert(self, records: List[Dict[str, Any]]):
        """
        Insert or update records with embeddings and metadata.
        """

    @abstractmethod
    def index(self, doc_id: str, text: str, metadata: Dict[str, Any]):
        """
        Index a single document for keyword search.
        """

    @abstractmethod
    def bulk_index(self, items: List[Dict[str, Any]]):
        """
        Bulk index multiple documents for keyword search.
        """

    def delete_by_doc_id(self, doc_id: str, tenant_id: str) -> int:
        """
        Delete all indexed chunks belonging to (tenant_id, doc_id).
        Returns the number of deleted chunk records.
        """
        raise NotImplementedError("delete_by_doc_id is not implemented for this client.")

    def list_documents(
        self,
        tenant_id: str,
        subject: Optional[str] = None,
        limit: int = 200,
    ) -> List[Dict[str, Any]]:
        """
        List indexed documents (aggregated by doc_id) for a tenant.
        """
        raise NotImplementedError("list_documents is not implemented for this client.")

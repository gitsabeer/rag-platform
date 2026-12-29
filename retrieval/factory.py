from typing import Dict, Any, Optional
from config.settings import global_config
from retrieval.vector_client import VectorClient
from retrieval.bm25_client import BM25Client
from retrieval.base import BaseRetrievalClient

class RetrievalFactory:
    """
    Singleton Factory for managing retrieval clients and their underlying connections.
    """
    _instance = None
    _provider_clients: Dict[str, BaseRetrievalClient] = {}

    def __new__(cls):
        if not cls._instance:
            cls._instance = super(RetrievalFactory, cls).__new__(cls)
        return cls._instance

    def _get_underlying_client(self, provider: str, index_name: str) -> BaseRetrievalClient:
        """
        Ensures a single instance of the underlying provider client per provider/index.
        """
        key = f"{provider.lower()}:{index_name.lower()}"
        if key not in self._provider_clients:
            if provider.lower() == "opensearch":
                from retrieval.opensearch_client import OpenSearchClient
                self._provider_clients[key] = OpenSearchClient(index_name=index_name)
            elif provider.lower() == "weaviate":
                from retrieval.weaviate_client import WeaviateClient
                self._provider_clients[key] = WeaviateClient(index_name=index_name)
            else:
                raise ValueError(f"Unsupported retrieval provider: {provider}")
        
        return self._provider_clients[key]

    def get_vector_client(
        self, 
        provider: Optional[str] = None, 
        index_name: Optional[str] = None
    ) -> VectorClient:
        provider = provider or global_config.vector_db_provider
        index_name = index_name or global_config.index_name
        
        underlying = self._get_underlying_client(provider, index_name)
        return VectorClient(index_name=index_name, underlying_client=underlying)

    def get_bm25_client(
        self, 
        provider: Optional[str] = None, 
        index_name: Optional[str] = None
    ) -> BM25Client:
        provider = provider or global_config.bm25_db_provider
        index_name = index_name or global_config.index_name
        
        underlying = self._get_underlying_client(provider, index_name)
        return BM25Client(underlying_client=underlying)

    def get_metadata_client(self, provider: Optional[str] = None, index_name: str = "rag_metadata") -> Any:
        provider = provider or "opensearch" 
        return self._get_underlying_client(provider, index_name)

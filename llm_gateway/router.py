"""
Decide which model to use based on:
- Use case (RAG answer vs. rewrite vs. self-check)
- Tenant config
- Cost/latency constraints
"""
from llm_gateway.local_embedding_client import LocalEmbeddingClient
from llm_gateway.base import RerankClient
from llm_gateway.base import EmbeddingClient
from llm_gateway.base import ChatClient
from typing import Iterator, Literal, Optional
from retrieval.models import RerankResult
from retrieval.models import RerankRequest
from config.settings import global_config
from typing import Literal

from llm_gateway.azure_client import AzureOpenAIClient
from llm_gateway.openai_client import OpenAIClient
from llm_gateway.gemini_client import GeminiClient
from llm_gateway.local_client import LocalClient
from retrieval.models import (
    ChatRequest,
    ChatResponse,
    EmbeddingRequest,
    EmbeddingResponse,
    VisionRequest,
    VisionResponse,
)

ProviderName = Literal["openai", "azure", "gemini", "local"]


class LLMGateway:
    def __init__(
        self,
        openai_client: OpenAIClient | None = None,
        gemini_client: GeminiClient | None = None,
        local_client: LocalClient | None = None,
        azure_client: AzureOpenAIClient | None = None,
    ):
        self.openai_client = openai_client
        self.gemini_client = gemini_client
        self.local_client = local_client
        self.azure_client = azure_client
        
        self.default_chat_provider = global_config.default_chat_provider
        self.default_embedding_provider = global_config.default_embedding_provider
        self._local_embedding_client: LocalEmbeddingClient | None = None

    # -------- routing helpers --------

    def _get_chat_client(self, provider: ProviderName):
        if provider == "openai" and self.openai_client:
            return self.openai_client
        if provider == "azure" and self.azure_client:
            return self.azure_client
        if provider == "gemini" and self.gemini_client:
            return self.gemini_client
        if provider == "local" and self.local_client:
            return self.local_client
        raise ValueError(f"Chat provider not configured: {provider}")

    def _get_embedding_client(self, provider: ProviderName | None = None):
        provider = provider or self.default_embedding_provider
        if global_config.embedding_mode == "local":
            if global_config.local_embedding_library in {"sentence-transformers", "fastembed"}:
                if self._local_embedding_client is None:
                    self._local_embedding_client = LocalEmbeddingClient(
                        library=global_config.local_embedding_library,
                        model_name=global_config.local_embedding_model,
                    )
                return self._local_embedding_client
            if self.local_client:
                return self.local_client
        elif global_config.embedding_mode == "cloud":
            if provider == "openai" and self.openai_client:
                return self.openai_client
            if provider == "azure" and self.azure_client:
                return self.azure_client
            if provider == "gemini" and self.gemini_client:
                return self.gemini_client
        raise ValueError(
            f"Embedding provider not configured: mode={global_config.embedding_mode}, provider={provider}"
        )

    def get_embedding_client(self, provider: ProviderName | None = None) -> EmbeddingClient:
        return self._get_embedding_client(provider)
    # -------- public API --------

    def chat(
        self,
        req: ChatRequest,
        provider: ProviderName | None = None,
        use_case: str | None = None,
    ) -> ChatResponse:
        """
        use_case can be used for routing decisions later:
        - "rag_answer", "rewrite", "self_check", etc.
        """
        provider = provider or self._route_chat_provider(use_case, req)
        client = self._get_chat_client(provider)
        return client.chat(req)

    def stream_chat(
        self,
        req: ChatRequest,
        provider: ProviderName | None = None,
        use_case: str | None = None,
    ) -> Iterator[str]:
        """
        Streams chat completion tokens from the routed provider.
        Falls back cleanly to yielding the full response if the client doesn't stream.
        """
        provider = provider or self._route_chat_provider(use_case, req)
        client = self._get_chat_client(provider)
        if hasattr(client, "stream_chat"):
            yield from client.stream_chat(req)
        else:
            resp = client.chat(req)
            if resp.content:
                yield resp.content

    def embed(
        self,
        req: EmbeddingRequest,
        provider: ProviderName | None = None,
        use_case: str | None = None,
    ) -> EmbeddingResponse:
        provider = provider or self._route_embedding_provider(use_case, req)
        client = self._get_embedding_client(provider)
        return client.embed(req)

    def rerank(self, req: RerankRequest) -> RerankResult:
        """
        Rerank using the best available provider.
        """
        if self.openai_client:
            return self.openai_client.rerank(req)
        if self.local_client:
            return self.local_client.rerank(req)
        if self.gemini_client:
            return self.gemini_client.rerank(req)
        raise RuntimeError("No reranking client configured")

    def analyze_image(
        self,
        req: VisionRequest,
        provider: ProviderName | None = None,
    ) -> VisionResponse:
        """
        Analyze an image using a Vision-capable LLM provider.
        """
        selected = provider or global_config.vision_provider or self.default_chat_provider
        client = self._get_chat_client(selected)
        if not hasattr(client, "analyze_image"):
            raise ValueError(f"Vision provider does not support image analysis: {selected}")
        return client.analyze_image(req)

    # -------- routing policies --------

    def _route_chat_provider(self, use_case: str | None, req: ChatRequest) -> ProviderName:
        # Simple policy; you can make this tenant/use-case aware
        if use_case == "cheap":
            return "local"
        if use_case == "high_quality":
            return "gemini"
        return self.default_chat_provider

    def _route_embedding_provider(self, use_case: str | None, req: EmbeddingRequest) -> ProviderName:
        # Example: use local embeddings for cost, OpenAI for critical
        if use_case == "cheap":
            return "local"
        if use_case == "high_quality":
            return "gemini"
        return self.default_embedding_provider

    def route_chat(self, use_case: str, tenant_id: Optional[str] = None) -> ChatClient:
        """
        Selects and returns the appropriate chat client based on the use case and tenant configuration.
        """
        model_name = LLMConfig.get_model_for_use_case(use_case, tenant_id)
        return LLMProviderFactory.get_chat_client(model_name)

    def route_embed(self, use_case: str, tenant_id: Optional[str] = None) -> EmbeddingClient:
        """
        Selects and returns the appropriate embedding client based on the use case and tenant configuration.
        """
        model_name = LLMConfig.get_model_for_use_case(use_case, tenant_id)
        return LLMProviderFactory.get_embedding_client(model_name)

    def route_rerank(self, use_case: str, tenant_id: Optional[str] = None) -> RerankClient:
        """
        Selects and returns the appropriate reranker client based on the use case and tenant configuration.
        """
        model_name = LLMConfig.get_reranker_for_use_case(use_case, tenant_id)
        return LLMProviderFactory.get_rerank_client(model_name)

class LLMConfig:
    @staticmethod
    def get_model_for_use_case(use_case: str, tenant_id: str = None) -> str:
        if tenant_id == "enterprise":
            return "openai" # Enterprise users get GPT-4
        if use_case == "drafting":
            return "gemini" # Gemini for drafting
        return "local" # Default to free local models

    @staticmethod
    def get_reranker_for_use_case(use_case: str, tenant_id: str = None) -> str:
        if tenant_id == "enterprise":
            return "openai"
        return "local"

class LLMProviderFactory:
    """
    A factory class that lazily initializes and caches clients 
    based on the provider name (openai, gemini, local).
    """
    _clients = {}

    @classmethod
    def _get_or_create_client(cls, provider_name: str):
        if provider_name in cls._clients:
            return cls._clients[provider_name]
            
        import os
        
        if provider_name == "openai":
            cls._clients["openai"] = OpenAIClient(
                api_key=global_config.openai_api_key or os.environ.get("OPENAI_API_KEY", "dummy_key"),
            )
            
        elif provider_name == "gemini":
            cls._clients["gemini"] = GeminiClient(
                api_key=global_config.gemini_api_key or os.environ.get("GEMINI_API_KEY", "dummy_key"),
            )
            
        elif provider_name == "local":
            cls._clients["local"] = LocalClient()
            
        else:
            raise ValueError(f"Unknown provider: {provider_name}")
            
        return cls._clients[provider_name]

    @classmethod
    def get_chat_client(cls, provider_name: str) -> ChatClient:
        return cls._get_or_create_client(provider_name)

    @classmethod
    def get_embedding_client(cls, provider_name: str) -> EmbeddingClient:
        return cls._get_or_create_client(provider_name)

    @classmethod
    def get_rerank_client(cls, provider_name: str) -> RerankClient:
        return cls._get_or_create_client(provider_name)
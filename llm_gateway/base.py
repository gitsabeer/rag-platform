from retrieval.models import (
    ChatRequest,
    ChatResponse,
    EmbeddingRequest,
    EmbeddingResponse,
    RerankRequest,
    RerankResult,
    VisionRequest,
    VisionResponse,
)
from typing import Iterator, Protocol

class LLMClient(Protocol):
    class LLMResponse:
        pass
    def chat(self, messages: list[dict], **kwargs) -> LLMResponse: ...


class ChatClient(Protocol):
    def chat(self, req: ChatRequest) -> ChatResponse: ...


class StreamingChatClient(Protocol):
    def stream_chat(self, req: ChatRequest) -> Iterator[str]: ...


class EmbeddingClient(Protocol):
    def embed(self, req: EmbeddingRequest) -> EmbeddingResponse: ...

class RerankClient(Protocol):
    def rerank(self, req: RerankRequest) -> RerankResult: ...

class VisionClient(Protocol):
    def analyze_image(self, req: VisionRequest) -> VisionResponse: ...

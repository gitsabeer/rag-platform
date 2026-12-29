# `llm_gateway` — Multi-Provider LLM, Embedding, Rerank & Vision Gateway

The `llm_gateway` module provides a unified abstraction and routing layer over cloud and local AI providers for **chat completions**, **text embeddings**, **LLM-based reranking**, and **Vision LLM image analysis**. It decouples the RAG graph, retrieval service, and ingestion pipeline from vendor-specific SDKs.

---

## Directory Structure

```text
llm_gateway/
├── base.py                    # Protocols (ChatClient, EmbeddingClient, RerankClient, VisionClient, LLMClient)
├── router.py                  # LLMGateway router, LLMConfig policies, and LLMProviderFactory cache
├── openai_client.py           # OpenAIClient via openai>=1.x SDK (chat, embed, vision, JSON rerank)
├── azure_client.py            # AzureOpenAIClient (ChatRequest/EmbeddingRequest + legacy support, tenacity retries)
├── gemini_client.py           # GeminiClient via google-genai SDK (chat, batch embed, vision, LLM rerank)
├── local_client.py            # LocalOllamaClient / LocalClient (Ollama HTTP API via requests: chat, embed, vision, rerank)
└── local_embedding_client.py  # LocalEmbeddingClient (sentence-transformers or fastembed)
```

---

## Protocols (`base.py`)

| Protocol | Method Signature | Description |
| :--- | :--- | :--- |
| `ChatClient` | `chat(req: ChatRequest) -> ChatResponse` | Standard chat completion interface. |
| `StreamingChatClient` | `stream_chat(req: ChatRequest) -> Iterator[str]` | Live token-by-token streaming interface (Gemini, OpenAI, Ollama, `LLMGateway`). |
| `EmbeddingClient` | `embed(req: EmbeddingRequest) -> EmbeddingResponse` | Batch text embedding interface. |
| `RerankClient` | `rerank(req: RerankRequest) -> RerankResult` | Relevance scoring / reranking interface. |
| `VisionClient` | `analyze_image(req: VisionRequest) -> VisionResponse` | Multimodal Vision LLM image extraction interface. |
| `LLMClient` | `chat(messages: list[dict], **kwargs) -> LLMResponse` | Legacy dict-message chat protocol also supported by `AzureOpenAIClient`. |

---

## Provider Clients

| Client | File | Capabilities | Default Models | Resilience |
| :--- | :--- | :--- | :--- | :--- |
| `OpenAIClient` | `openai_client.py` | Chat, Embed, Vision, LLM Rerank | `gpt-4o`, `text-embedding-3-small` | Exponential backoff (`max_retries=3`, `timeout=30s`) |
| `AzureOpenAIClient` | `azure_client.py` | Chat, Embed | Deployment names passed at init | `tenacity` random exponential retry (up to 3 attempts) |
| `GeminiClient` | `gemini_client.py` | Chat, Batch Embed, Vision, LLM Rerank | `gemini-2.5-flash`, `text-embedding-004` | Exponential backoff (`max_retries=3`, `timeout=30s`) |
| `LocalOllamaClient` (`LocalClient`) | `local_client.py` | Chat, Embed, Vision, Rerank | `llama3.1:latest`, `nomic-embed-text`, `llama3.2-vision` (`http://localhost:11434`) | Configurable HTTP timeout (`30s`) |
| `LocalEmbeddingClient` | `local_embedding_client.py` | Embed | `BAAI/bge-small-en-v1.5` (`sentence-transformers` or `fastembed`) | In-process local execution |

---

## Routing & Factory (`router.py`)

### `LLMGateway`

Central entry point supporting `"openai"`, `"azure"`, `"gemini"`, and `"local"`:

- **`chat(req, provider=None, use_case=None)`** — Routes by explicit `provider`, `use_case` policy (`"cheap"` → `"local"`, `"high_quality"` → `"gemini"`), or `global_config.default_chat_provider`.
- **`embed(req, provider=None, use_case=None)`** / **`get_embedding_client(provider=None)`** — Uses a lazily cached `LocalEmbeddingClient` when `EMBEDDING_MODE=local` (`sentence-transformers` / `fastembed`), or routes to configured cloud providers (`openai`, `azure`, `gemini`) when `EMBEDDING_MODE=cloud`.
- **`analyze_image(req, provider=None)`** — Routes multimodal `VisionRequest` calls via `provider` → `global_config.vision_provider` → `default_chat_provider`.
- **`rerank(req)`** — Selects the first configured client in priority order (`openai` → `local` → `gemini`).
- **`route_chat` / `route_embed` / `route_rerank`** — Tenant- and use-case-aware lookup via `LLMConfig` and `LLMProviderFactory`.

---

## Usage Example

```python
from llm_gateway.router import LLMGateway
from llm_gateway.openai_client import OpenAIClient
from retrieval.models import ChatRequest, ChatMessage

gateway = LLMGateway(
    openai_client=OpenAIClient(
        api_key="...",
        chat_model_default="gpt-4o",
        embedding_model_default="text-embedding-3-small",
    )
)

response = gateway.chat(
    ChatRequest(messages=[ChatMessage(role="user", content="Summarize hybrid search.")]),
    provider="openai",
)
print(response.content)
```

---

## Remaining TODOs

- Add token-usage & cost accounting metadata on `ChatResponse` / `VisionResponse`.

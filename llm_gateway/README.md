# `llm_gateway` — Multi-Provider LLM, Embedding & Rerank Gateway

The `llm_gateway` module provides a unified abstraction and routing layer over cloud and local AI providers for **chat completions**, **text embeddings**, and **LLM-based reranking**. It decouples the RAG graph, retrieval service, and ingestion pipeline from vendor-specific SDKs.

---

## Directory Structure

```text
llm_gateway/
├── base.py                    # Protocol interfaces (LLMClient, ChatClient, EmbeddingClient, RerankClient)
├── router.py                  # LLMGateway router, LLMConfig policies, and LLMProviderFactory cache
├── openai_client.py           # OpenAIClient (chat, embed, JSON LLM rerank)
├── azure_client.py            # AzureOpenAIClient (chat & embed with tenacity retries)
├── gemini_client.py           # GeminiClient via google-generativeai (chat, embed, LLM rerank)
├── local_client.py            # LocalOllamaClient / LocalClient (Ollama HTTP API)
└── local_embedding_client.py  # LocalEmbeddingClient (sentence-transformers or fastembed)
```

---

## Protocols (`base.py`)

| Protocol | Method Signature | Description |
| :--- | :--- | :--- |
| `ChatClient` | `chat(req: ChatRequest) -> ChatResponse` | Standard chat completion interface. |
| `EmbeddingClient` | `embed(req: EmbeddingRequest) -> EmbeddingResponse` | Batch text embedding interface. |
| `RerankClient` | `rerank(req: RerankRequest) -> RerankResult` | Relevance scoring / reranking interface. |
| `VisionClient` | `analyze_image(req: VisionRequest) -> VisionResponse` | Multimodal Vision LLM image extraction interface. |
| `LLMClient` | `chat(messages: list[dict], **kwargs) -> LLMResponse` | Legacy dict-message chat protocol used by `AzureOpenAIClient`. |

---

## Provider Clients

| Client | File | Capabilities | Default Models | Resilience |
| :--- | :--- | :--- | :--- | :--- |
| `OpenAIClient` | `openai_client.py` | Chat, Embed, LLM Rerank | Configured via `GlobalConfig` (`gpt-4o`, `text-embedding-3-small`) | Exponential backoff (`max_retries=3`, `timeout=30s`) |
| `AzureOpenAIClient` | `azure_client.py` | Chat, Embed | Deployment names passed at init | `tenacity` random exponential retry (up to 3 attempts) |
| `GeminiClient` | `gemini_client.py` | Chat, Embed, LLM Rerank | `gemini-1.5-pro`, `text-embedding-004` | Exponential backoff (`max_retries=3`, `timeout=30s`) |
| `LocalOllamaClient` (`LocalClient`) | `local_client.py` | Chat, Embed, Rerank | `llama3.1:latest`, `nomic-embed-text` (`http://localhost:11434`) | Configurable HTTP timeout (`30s`) |
| `LocalEmbeddingClient` | `local_embedding_client.py` | Embed | `BAAI/bge-small-en-v1.5` (`sentence-transformers` or `fastembed`) | In-process local execution |

---

## Routing & Factory (`router.py`)

### `LLMGateway`

Central entry point used by `app/main.py`, `rag_graph/`, `retrieval/`, and `ingestion/`:

- **`chat(req, provider=None, use_case=None)`** — Routes to `"openai"`, `"gemini"`, or `"local"` based on explicit `provider`, `use_case` policy (`"cheap"` → `"local"`, `"high_quality"` → `"gemini"`), or `global_config.default_chat_provider`.
- **`embed(req, provider=None, use_case=None)`** — Routes embeddings according to `global_config.embedding_mode` (`"local"` uses `LocalClient` or `LocalEmbeddingClient`; `"cloud"` uses OpenAI/Gemini).
- **`rerank(req)`** — Selects the first configured client in priority order (`openai` → `local` → `gemini`).
- **`route_chat` / `route_embed` / `route_rerank`** — Tenant- and use-case-aware client lookup delegating to `LLMConfig` and `LLMProviderFactory`.

### `LLMConfig` & `LLMProviderFactory`

- **`LLMConfig`:** Maps `(use_case, tenant_id)` to provider names (e.g., `tenant_id == "enterprise"` → `"openai"`, `use_case == "drafting"` → `"gemini"`, default → `"local"`).
- **`LLMProviderFactory`:** Lazily instantiates and caches provider clients keyed by provider name using environment variables (`OPENAI_API_KEY`, `GEMINI_API_KEY`).

---

## Usage Example

```python
from llm_gateway.router import LLMGateway
from llm_gateway.gemini_client import GeminiClient
from retrieval.models import ChatRequest, ChatMessage

gateway = LLMGateway(gemini_client=GeminiClient(api_key="..."))

response = gateway.chat(
    ChatRequest(messages=[ChatMessage(role="user", content="Summarize hybrid search.")]),
    use_case="high_quality",
)
print(response.content)
```

---

## Known Notes & TODOs

- Migrate `gemini_client.py` from deprecated `google.generativeai` to the newer `google-genai` SDK.

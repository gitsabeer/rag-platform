import base64
import json
import requests
from typing import Iterator, List, Optional

from config.settings import global_config

from retrieval.models import (
    RetrievedChunk,
    RerankResult,
    RerankRequest,
    ChatRequest,
    ChatResponse,
    EmbeddingRequest,
    EmbeddingResponse,
    TokenUsage,
    VisionRequest,
    VisionResponse,
)


class LocalOllamaClient:
    """
    LLM + embedding + vision client using Ollama over HTTP.

    Works with Ollama running locally (ollama run ...).
    """

    def __init__(
        self,
        model: Optional[str] = None,
        ollama_host: str = "http://localhost:11434",
        chat_model_default: Optional[str] = None,
        embedding_model_default: Optional[str] = None,
        vision_model_default: Optional[str] = None,
        timeout: float = 30.0,
    ):
        self.ollama_host = ollama_host
        self.chat_model_default = chat_model_default or global_config.local_chat_model
        self.model = model or self.chat_model_default
        self.embedding_model_default = embedding_model_default or global_config.local_embedding_model
        self.vision_model_default = vision_model_default or global_config.local_vision_model
        self.timeout = timeout

    def chat(self, req: ChatRequest) -> ChatResponse:
        model_name = req.model or self.chat_model_default or self.model
        url = f"{self.ollama_host}/api/chat"

        messages = [
            {"role": str(msg.role).lower(), "content": msg.content}
            for msg in req.messages
        ]

        options: dict = {"temperature": req.temperature}
        if req.max_tokens is not None:
            options["num_predict"] = req.max_tokens

        payload = {
            "model": model_name,
            "stream": False,
            "messages": messages,
            "options": options,
        }

        res = requests.post(
            url,
            json=payload,
            timeout=self.timeout,
        )
        res.raise_for_status()

        data = res.json()
        content = data.get("message", {}).get("content", "")
        used_model = data.get("model", model_name)

        p_tok = int(data.get("prompt_eval_count") or 0)
        c_tok = int(data.get("eval_count") or 0)
        usage = (
            TokenUsage(
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                total_tokens=p_tok + c_tok,
            )
            if (p_tok or c_tok)
            else None
        )

        return ChatResponse(
            content=content,
            raw=data,
            model=used_model,
            usage=usage,
        )

    def stream_chat(self, req: ChatRequest) -> Iterator[str]:
        model_name = req.model or self.chat_model_default or self.model
        url = f"{self.ollama_host}/api/chat"

        messages = [
            {"role": str(msg.role).lower(), "content": msg.content}
            for msg in req.messages
        ]
        options: dict = {"temperature": req.temperature}
        if req.max_tokens is not None:
            options["num_predict"] = req.max_tokens

        payload = {
            "model": model_name,
            "stream": True,
            "messages": messages,
            "options": options,
        }

        with requests.post(url, json=payload, timeout=self.timeout, stream=True) as res:
            res.raise_for_status()
            for line in res.iter_lines(decode_unicode=True):
                if not line:
                    continue
                data = json.loads(line)
                token = data.get("message", {}).get("content", "")
                if token:
                    yield token

    def embed(self, req: EmbeddingRequest) -> EmbeddingResponse:
        model_name = req.model or self.embedding_model_default or self.model
        url = f"{self.ollama_host}/api/embeddings"

        results: List[List[float]] = []
        for text in req.texts:
            payload = {
                "model": model_name,
                "prompt": text,
            }
            res = requests.post(url, json=payload, timeout=self.timeout)
            res.raise_for_status()
            data = res.json()
            embeddings = data.get("embedding")
            if embeddings is None:
                raise ValueError(f"Ollama embedding response missing 'embedding' field for input: {text[:80]}")
            results.append(embeddings)

        return EmbeddingResponse(
            embeddings=results,
            model=model_name,
        )

    def rerank(self, req: RerankRequest) -> RerankResult:
        if not req.chunks:
            return RerankResult(query_used=req.query, chunks=[], top_k_selected=0, debug={"status": "no_chunks"})

        model_name = self.chat_model_default or self.model
        url = f"{self.ollama_host}/api/rerank"

        payload = {
            "model": model_name,
            "query": req.query,
            "chunks": [chunk.text for chunk in req.chunks],
        }

        res = requests.post(url, json=payload, timeout=self.timeout)
        res.raise_for_status()
        data = res.json()

        scores = data.get("scores", [])
        reranked = [
            chunk.model_copy(update={"score": float(score), "source": "ollama"})
            for chunk, score in zip(req.chunks, scores)
        ]
        reranked = sorted(reranked, key=lambda c: c.score, reverse=True)[: req.top_k]

        return RerankResult(
            query_used=data.get("query_used", req.query),
            chunks=reranked,
            top_k_selected=len(reranked),
            debug={"model": data.get("model", model_name), "reranker": True},
        )

    def analyze_image(self, req: VisionRequest) -> VisionResponse:
        model_name = req.model or self.vision_model_default
        url = f"{self.ollama_host}/api/chat"
        b64_data = base64.b64encode(req.image_bytes).decode("ascii")

        options: dict = {"temperature": req.temperature}
        if req.max_tokens is not None:
            options["num_predict"] = req.max_tokens

        payload = {
            "model": model_name,
            "stream": False,
            "messages": [
                {
                    "role": "user",
                    "content": req.prompt,
                    "images": [b64_data],
                }
            ],
            "options": options,
        }

        res = requests.post(url, json=payload, timeout=self.timeout)
        res.raise_for_status()
        data = res.json()
        content = data.get("message", {}).get("content", "")
        used_model = data.get("model", model_name)
        return VisionResponse(content=content, raw=data, model=used_model)

LocalClient = LocalOllamaClient
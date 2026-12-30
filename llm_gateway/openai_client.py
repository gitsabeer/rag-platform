from retrieval.models import (
    ChatRequest, ChatResponse, 
    EmbeddingRequest, EmbeddingResponse, 
    RerankRequest, RerankResult, ChatMessage,
    TokenUsage,
    VisionRequest, VisionResponse,
)

import base64
import time
import json
import re
from typing import Any, Iterator, Optional
import openai

from config.settings import global_config


class OpenAIClient:
    def __init__(
        self,
        api_key: Optional[str] = None,
        chat_model_default: Optional[str] = None,
        embedding_model_default: Optional[str] = None,
        vision_model_default: Optional[str] = None,
        max_retries: int = 3,
        timeout: float = 30.0,
    ):
        resolved_key = api_key if api_key is not None else global_config.openai_api_key
        openai.api_key = resolved_key
        self._client = openai.OpenAI(api_key=resolved_key, timeout=timeout)
        self.chat_model_default = chat_model_default or global_config.openai_chat_model
        self.embedding_model_default = embedding_model_default or global_config.openai_embedding_model
        self.vision_model_default = vision_model_default or global_config.openai_vision_model
        self.max_retries = max_retries
        self.timeout = timeout

    def chat(self, req: ChatRequest) -> ChatResponse:
        model = req.model or self.chat_model_default
        last_err: Any = None

        kwargs: dict[str, Any] = {
            "model": model,
            "messages": [m.model_dump() for m in req.messages],
            "temperature": req.temperature,
        }
        if req.max_tokens is not None:
            kwargs["max_tokens"] = req.max_tokens

        for attempt in range(self.max_retries):
            try:
                resp = self._client.chat.completions.create(**kwargs)
                content = resp.choices[0].message.content or ""
                usage = None
                raw_usage = getattr(resp, "usage", None)
                if raw_usage is not None:
                    p_tok = int(getattr(raw_usage, "prompt_tokens", 0) or 0)
                    c_tok = int(getattr(raw_usage, "completion_tokens", 0) or 0)
                    t_tok = int(getattr(raw_usage, "total_tokens", 0) or (p_tok + c_tok))
                    if p_tok or c_tok or t_tok:
                        usage = TokenUsage(
                            prompt_tokens=p_tok,
                            completion_tokens=c_tok,
                            total_tokens=t_tok,
                        )
                return ChatResponse(content=content, raw=resp, model=model, usage=usage)
            except Exception as e:
                last_err = e
                time.sleep(2 ** attempt)

        raise RuntimeError(f"OpenAI chat failed after retries: {last_err}")

    def stream_chat(self, req: ChatRequest) -> Iterator[str]:
        model = req.model or self.chat_model_default
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": [m.model_dump() for m in req.messages],
            "temperature": req.temperature,
            "stream": True,
        }
        if req.max_tokens is not None:
            kwargs["max_tokens"] = req.max_tokens

        stream = self._client.chat.completions.create(**kwargs)
        for chunk in stream:
            if not getattr(chunk, "choices", None):
                continue
            delta = chunk.choices[0].delta
            content = getattr(delta, "content", None)
            if content:
                yield content

    def embed(self, req: EmbeddingRequest) -> EmbeddingResponse:
        model = req.model or self.embedding_model_default
        last_err: Any = None

        for attempt in range(self.max_retries):
            try:
                resp = self._client.embeddings.create(
                    model=model,
                    input=req.texts,
                )
                sorted_data = sorted(resp.data, key=lambda d: d.index)
                embeddings = [d.embedding for d in sorted_data]
                return EmbeddingResponse(embeddings=embeddings, model=model)
            except Exception as e:
                last_err = e
                time.sleep(2 ** attempt)

        raise RuntimeError(f"OpenAI embed failed after retries: {last_err}")

    def analyze_image(self, req: VisionRequest) -> VisionResponse:
        model = req.model or self.vision_model_default
        b64_data = base64.b64encode(req.image_bytes).decode("ascii")
        data_uri = f"data:{req.mime_type};base64,{b64_data}"
        last_err: Any = None

        kwargs: dict[str, Any] = {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": req.prompt},
                        {"type": "image_url", "image_url": {"url": data_uri}},
                    ],
                }
            ],
            "temperature": req.temperature,
        }
        if req.max_tokens is not None:
            kwargs["max_tokens"] = req.max_tokens

        for attempt in range(self.max_retries):
            try:
                resp = self._client.chat.completions.create(**kwargs)
                content = resp.choices[0].message.content or ""
                return VisionResponse(content=content, raw=resp, model=model)
            except Exception as e:
                last_err = e
                time.sleep(2 ** attempt)

        raise RuntimeError(f"OpenAI vision failed after retries: {last_err}")

    def rerank(self, req: RerankRequest) -> RerankResult:
        if not req.chunks:
            return RerankResult(query_used=req.query, chunks=[], top_k_selected=0, debug={"status": "no_chunks"})
            
        system_prompt = (
            "You are a relevance ranking assistant. Given a query and a list of document chunks, "
            "score each chunk's relevance to the query from 0.0 to 10.0. "
            "Return ONLY a JSON array of objects with 'chunk_id' and 'score'."
        )
        
        user_prompt = f"Query: {req.query}\n\nChunks:\n"
        for chunk in req.chunks:
            user_prompt += f"--- Chunk ID: {chunk.chunk_id} ---\n{chunk.text}\n\n"
            
        chat_req = ChatRequest(
            messages=[
                ChatMessage(role="system", content=system_prompt),
                ChatMessage(role="user", content=user_prompt)
            ],
            model=self.chat_model_default,
            temperature=0.0
        )
        
        try:
            resp = self.chat(chat_req)
            content = resp.content
            
            # Simple JSON extraction
            json_str = re.search(r'\[.*\]', content, re.DOTALL)
            if json_str:
                scores_data = json.loads(json_str.group())
            else:
                scores_data = json.loads(content)
                
            score_map = {item["chunk_id"]: float(item["score"]) for item in scores_data if "chunk_id" in item and "score" in item}
            
            for chunk in req.chunks:
                chunk.score = score_map.get(chunk.chunk_id, 0.0)
                
            sorted_chunks = sorted(req.chunks, key=lambda x: x.score, reverse=True)[:req.top_k]
            
            return RerankResult(
                query_used=req.query,
                chunks=sorted_chunks,
                top_k_selected=len(sorted_chunks),
                debug={"reranker_model": resp.model, "llm_rerank": True}
            )
            
        except Exception as e:
            # Fallback to original score/order if parsing fails
            fallback_chunks = sorted(req.chunks, key=lambda x: x.score, reverse=True)[:req.top_k]
            return RerankResult(
                query_used=req.query,
                chunks=fallback_chunks,
                top_k_selected=len(fallback_chunks),
                debug={"error": str(e), "llm_rerank": False}
            )
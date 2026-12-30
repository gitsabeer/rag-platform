"""
Google Gemini client built on the official `google-genai` SDK.
Supports chat completions, batch embeddings, multimodal vision analysis, and LLM reranking.
"""

import time
from typing import Any, Iterator, List, Optional

from google import genai
from google.genai import types

from config.settings import global_config
from retrieval.models import (
    ChatMessage,
    ChatRequest,
    ChatResponse,
    EmbeddingRequest,
    EmbeddingResponse,
    RerankRequest,
    RerankResult,
    TokenUsage,
    VisionRequest,
    VisionResponse,
)


class GeminiClient:
    def __init__(
        self,
        api_key: Optional[str] = None,
        chat_model_default: Optional[str] = None,
        embedding_model_default: Optional[str] = None,
        vision_model_default: Optional[str] = None,
        max_retries: int = 3,
        timeout: float = 30.0,
        client: Optional[Any] = None,
    ):
        self.api_key = api_key if api_key is not None else global_config.gemini_api_key
        self.chat_model_default = chat_model_default or global_config.gemini_chat_model
        self.embedding_model_default = embedding_model_default or global_config.gemini_embedding_model
        self.vision_model_default = vision_model_default or global_config.gemini_vision_model
        self.max_retries = max_retries
        self.timeout = timeout
        self._client = client if client is not None else genai.Client(api_key=self.api_key)

    def chat(self, req: ChatRequest) -> ChatResponse:
        model_name = req.model or self.chat_model_default
        last_err: Any = None

        system_parts = [m.content for m in req.messages if m.role.lower() == "system"]
        convo_parts = [
            f"{m.role.upper()}: {m.content}"
            for m in req.messages
            if m.role.lower() != "system"
        ]
        contents = "\n".join(convo_parts) if convo_parts else ""

        cfg_kwargs: dict[str, Any] = {"temperature": req.temperature}
        if req.max_tokens is not None:
            cfg_kwargs["max_output_tokens"] = req.max_tokens
        if system_parts:
            cfg_kwargs["system_instruction"] = "\n".join(system_parts)

        config = types.GenerateContentConfig(**cfg_kwargs)

        for attempt in range(self.max_retries):
            try:
                resp = self._client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=config,
                )
                usage = None
                um = getattr(resp, "usage_metadata", None)
                if um is not None:
                    p_tok = int(getattr(um, "prompt_token_count", 0) or 0)
                    c_tok = int(getattr(um, "candidates_token_count", 0) or 0)
                    t_tok = int(getattr(um, "total_token_count", 0) or (p_tok + c_tok))
                    if p_tok or c_tok or t_tok:
                        usage = TokenUsage(
                            prompt_tokens=p_tok,
                            completion_tokens=c_tok,
                            total_tokens=t_tok,
                        )
                return ChatResponse(content=resp.text or "", raw=resp, model=model_name, usage=usage)
            except Exception as e:
                last_err = e
                time.sleep(2 ** attempt)

        raise RuntimeError(f"Gemini chat failed after retries: {last_err}")

    def stream_chat(self, req: ChatRequest) -> Iterator[str]:
        model_name = req.model or self.chat_model_default

        system_parts = [m.content for m in req.messages if m.role.lower() == "system"]
        convo_parts = [
            f"{m.role.upper()}: {m.content}"
            for m in req.messages
            if m.role.lower() != "system"
        ]
        contents = "\n".join(convo_parts) if convo_parts else ""

        cfg_kwargs: dict[str, Any] = {"temperature": req.temperature}
        if req.max_tokens is not None:
            cfg_kwargs["max_output_tokens"] = req.max_tokens
        if system_parts:
            cfg_kwargs["system_instruction"] = "\n".join(system_parts)

        config = types.GenerateContentConfig(**cfg_kwargs)
        stream = self._client.models.generate_content_stream(
            model=model_name,
            contents=contents,
            config=config,
        )
        for chunk in stream:
            text = getattr(chunk, "text", None)
            if text:
                yield text

    def embed(self, req: EmbeddingRequest) -> EmbeddingResponse:
        model_name = req.model or self.embedding_model_default
        last_err: Any = None

        for attempt in range(self.max_retries):
            try:
                resp = self._client.models.embed_content(
                    model=model_name,
                    contents=req.texts,
                )
                embeddings = [list(emb.values) for emb in resp.embeddings]
                return EmbeddingResponse(embeddings=embeddings, model=model_name)
            except Exception as e:
                last_err = e
                time.sleep(2 ** attempt)

        raise RuntimeError(f"Gemini embed failed after retries: {last_err}")

    def analyze_image(self, req: VisionRequest) -> VisionResponse:
        model_name = req.model or self.vision_model_default
        last_err: Any = None

        cfg_kwargs: dict[str, Any] = {"temperature": req.temperature}
        if req.max_tokens is not None:
            cfg_kwargs["max_output_tokens"] = req.max_tokens
        config = types.GenerateContentConfig(**cfg_kwargs)

        image_part = types.Part.from_bytes(
            data=req.image_bytes,
            mime_type=req.mime_type,
        )

        for attempt in range(self.max_retries):
            try:
                resp = self._client.models.generate_content(
                    model=model_name,
                    contents=[req.prompt, image_part],
                    config=config,
                )
                return VisionResponse(content=resp.text or "", raw=resp, model=model_name)
            except Exception as e:
                last_err = e
                time.sleep(2 ** attempt)

        raise RuntimeError(f"Gemini vision failed after retries: {last_err}")

    def rerank(self, req: RerankRequest) -> RerankResult:
        if not req.chunks:
            return RerankResult(
                query_used=req.query,
                chunks=[],
                top_k_selected=0,
                debug={"status": "no_chunks"},
            )

        prompt = (
            "Score each chunk's relevance to the query on a scale from 0.0 to 10.0. "
            "Return one float per line in the exact same order.\n\n"
        )
        for idx, chunk in enumerate(req.chunks, start=1):
            prompt += f"[{idx}] Query: {req.query}\nContext: {chunk.text}\n\n"

        chat_req = ChatRequest(
            messages=[ChatMessage(role="user", content=prompt)],
            model=self.chat_model_default,
            temperature=0.0,
        )

        try:
            resp = self.chat(chat_req)
            scores: List[float] = []
            for line in resp.content.strip().splitlines():
                try:
                    scores.append(float(line.strip()))
                except ValueError:
                    continue

            if not scores:
                raise ValueError("No scores parsed from Gemini response")

            chunk_scores = sorted(
                zip(req.chunks, scores),
                key=lambda x: x[1],
                reverse=True,
            )
            sorted_chunks = [
                chunk.model_copy(update={"score": score})
                for chunk, score in chunk_scores[: req.top_k]
            ]

            return RerankResult(
                query_used=req.query,
                chunks=sorted_chunks,
                top_k_selected=len(sorted_chunks),
                debug={"reranker_model": resp.model, "llm_rerank": True},
            )
        except Exception as e:
            fallback_chunks = sorted(req.chunks, key=lambda x: x.score, reverse=True)[: req.top_k]
            return RerankResult(
                query_used=req.query,
                chunks=fallback_chunks,
                top_k_selected=len(fallback_chunks),
                debug={"error": str(e), "llm_rerank": False},
            )

import google.generativeai as genai
import time
from typing import Any, List

from retrieval.models import (
    ChatMessage,
    RerankRequest,
    RerankResult,
    ChatRequest,
    ChatResponse,
    EmbeddingRequest,
    EmbeddingResponse,
    VisionRequest,
    VisionResponse,
)


class GeminiClient:
    def __init__(
        self,
        api_key: str,
        chat_model_default: str = "gemini-1.5-pro",
        embedding_model_default: str = "text-embedding-004",
        vision_model_default: str = "gemini-1.5-pro",
        max_retries: int = 3,
        timeout: float = 30.0,
    ):
        genai.configure(api_key=api_key)
        self.chat_model_default = chat_model_default
        self.embedding_model_default = embedding_model_default
        self.vision_model_default = vision_model_default
        self.max_retries = max_retries
        self.timeout = timeout

    def chat(self, req: ChatRequest) -> ChatResponse:
        model_name = req.model or self.chat_model_default
        model = genai.GenerativeModel(model_name)
        last_err: Any = None

        # Gemini expects a single prompt; we’ll just concatenate messages
        prompt = "\n".join(f"{m.role.upper()}: {m.content}" for m in req.messages)

        for attempt in range(self.max_retries):
            try:
                resp = model.generate_content(
                    prompt,
                    generation_config={
                        "temperature": req.temperature,
                        "max_output_tokens": req.max_tokens,
                    },
                    request_options={"timeout": self.timeout},
                )
                content = resp.text
                return ChatResponse(content=content, raw=resp, model=model_name)
            except Exception as e:
                last_err = e
                time.sleep(2 ** attempt)

        raise RuntimeError(f"Gemini chat failed after retries: {last_err}")

    def embed(self, req: EmbeddingRequest) -> EmbeddingResponse:
        model_name = req.model or self.embedding_model_default
        last_err: Any = None

        for attempt in range(self.max_retries):
            try:
                # Gemini embedding API: one text at a time
                embeddings: List[List[float]] = []
                for text in req.texts:
                    resp = genai.embed_content(
                        model=model_name,
                        content=text,
                    )
                    embeddings.append(resp["embedding"])
                return EmbeddingResponse(embeddings=embeddings, raw=None, model=model_name)
            except Exception as e:
                last_err = e
                time.sleep(2 ** attempt)

        raise RuntimeError(f"Gemini embed failed after retries: {last_err}")

    def analyze_image(self, req: VisionRequest) -> VisionResponse:
        model_name = req.model or self.vision_model_default
        model = genai.GenerativeModel(model_name)
        last_err: Any = None

        gen_config: dict[str, Any] = {"temperature": req.temperature}
        if req.max_tokens is not None:
            gen_config["max_output_tokens"] = req.max_tokens

        image_part = {"mime_type": req.mime_type, "data": req.image_bytes}

        for attempt in range(self.max_retries):
            try:
                resp = model.generate_content(
                    [req.prompt, image_part],
                    generation_config=gen_config,
                    request_options={"timeout": self.timeout},
                )
                return VisionResponse(content=resp.text or "", raw=resp, model=model_name)
            except Exception as e:
                last_err = e
                time.sleep(2 ** attempt)

        raise RuntimeError(f"Gemini vision failed after retries: {last_err}")


    def rerank(self, req: RerankRequest) -> RerankResult:
        if not req.chunks:
            return RerankResult(query_used=req.query, chunks=[], top_k_selected=0, debug={"status": "no_chunks"})
            
        # Build the prompt in the format Gemini expects for ranking
        # "Query: ... Context: ..."
        prompt = ""
        for chunk in req.chunks:
            prompt += f"Query: {req.query}\nContext: {chunk.text}\nScore: "
            
        chat_req = ChatRequest(
            messages=[
                ChatMessage(role="user", content=prompt)
            ],
            model=self.chat_model_default,
            temperature=0.0  # Deterministic scoring
        )
        
        try:
            resp = self.chat(chat_req)
            content = resp.content
            
            # Expect Gemini to return a list of floats
            # e.g., "9.2\n8.5\n7.1"
            scores: List[float] = []
            for line in content.strip().split('\n'):
                try:
                    scores.append(float(line.strip()))
                except ValueError:
                    continue
                
            if not scores:
                raise ValueError("No scores parsed from Gemini response")
                
            # Pair scores with chunks
            chunk_scores = sorted(zip(req.chunks, scores), key=lambda x: x[1], reverse=True)
            
            # Assign scores back to chunks
            for chunk, score in chunk_scores:
                chunk.score = score
                
            sorted_chunks = [chunk for chunk, score in chunk_scores][:req.top_k]
            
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

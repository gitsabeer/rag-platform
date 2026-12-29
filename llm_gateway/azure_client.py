from __future__ import annotations

import time
import logging
from typing import Any

from openai import AzureOpenAI
from tenacity import retry, wait_random_exponential, stop_after_attempt

from .base import ChatClient, EmbeddingClient, LLMClient
from retrieval.models import (
    ChatRequest,
    ChatResponse,
    EmbeddingRequest,
    EmbeddingResponse,
)

logger = logging.getLogger(__name__)


class AzureOpenAIClient(ChatClient, LLMClient, EmbeddingClient):
    """
    Azure OpenAI Client implementing LLM and Embedding interfaces.
    Handles retries, timeouts, and logging.
    """
    
    class LLMResponse:
        def __init__(self, content: str, raw_response: Any):
            self.content = content
            self.raw_response = raw_response

    def __init__(
        self,
        api_key: str,
        api_version: str,
        azure_endpoint: str,
        chat_deployment_name: str | None = None,
        embedding_deployment_name: str | None = None,
        max_retries: int = 3,
        timeout: float = 30.0,
    ):
        self.chat_deployment_name = chat_deployment_name
        self.embedding_deployment_name = embedding_deployment_name
        
        # Configure standard client
        self.client = AzureOpenAI(
            api_key=api_key,
            api_version=api_version,
            azure_endpoint=azure_endpoint,
            timeout=timeout,
            max_retries=max_retries,
        )

    @retry(wait=wait_random_exponential(min=1, max=60), stop=stop_after_attempt(3), reraise=True)
    def _chat_with_retry(self, messages: list[dict], **kwargs) -> Any:
        deployment = kwargs.pop("deployment_name", self.chat_deployment_name)
        if not deployment:
            raise ValueError("chat_deployment_name is not configured.")
        
        logger.info(f"Sending chat request to Azure OpenAI (deployment: {deployment})")
        start_time = time.time()
        
        response = self.client.chat.completions.create(
            model=deployment,
            messages=messages,
            **kwargs
        )
        
        logger.info(f"Chat request completed in {time.time() - start_time:.2f}s")
        return response

    def chat(self, req_or_messages: ChatRequest | list[dict], **kwargs) -> ChatResponse | "AzureOpenAIClient.LLMResponse":
        try:
            if isinstance(req_or_messages, ChatRequest):
                req = req_or_messages
                deployment = req.model or self.chat_deployment_name
                call_kwargs: dict[str, Any] = {
                    "deployment_name": deployment,
                    "temperature": req.temperature,
                    **kwargs,
                }
                if req.max_tokens is not None:
                    call_kwargs["max_tokens"] = req.max_tokens
                messages = [m.model_dump() for m in req.messages]
                response = self._chat_with_retry(messages, **call_kwargs)
                content = response.choices[0].message.content or ""
                return ChatResponse(content=content, raw=response, model=deployment or "")

            response = self._chat_with_retry(req_or_messages, **kwargs)
            content = response.choices[0].message.content or ""
            return self.LLMResponse(content=content, raw_response=response)
        except Exception as e:
            logger.error(f"Azure OpenAI chat failed: {e}", exc_info=True)
            raise

    @retry(wait=wait_random_exponential(min=1, max=60), stop=stop_after_attempt(3), reraise=True)
    def _embed_with_retry(self, texts: list[str], **kwargs) -> Any:
        deployment = kwargs.pop("deployment_name", self.embedding_deployment_name)
        if not deployment:
            raise ValueError("embedding_deployment_name is not configured.")
            
        logger.info(f"Sending embed request to Azure OpenAI (deployment: {deployment}, items: {len(texts)})")
        start_time = time.time()
        
        response = self.client.embeddings.create(
            input=texts,
            model=deployment,
            **kwargs
        )
        
        logger.info(f"Embed request completed in {time.time() - start_time:.2f}s")
        return response

    def embed(self, req_or_texts: EmbeddingRequest | list[str], **kwargs) -> EmbeddingResponse | list[list[float]]:
        try:
            if isinstance(req_or_texts, EmbeddingRequest):
                deployment = req_or_texts.model or self.embedding_deployment_name
                response = self._embed_with_retry(
                    req_or_texts.texts,
                    deployment_name=deployment,
                    **kwargs,
                )
                sorted_data = sorted(response.data, key=lambda x: x.index)
                return EmbeddingResponse(
                    embeddings=[data.embedding for data in sorted_data],
                    model=deployment or "",
                )

            response = self._embed_with_retry(req_or_texts, **kwargs)
            sorted_data = sorted(response.data, key=lambda x: x.index)
            return [data.embedding for data in sorted_data]
        except Exception as e:
            logger.error(f"Azure OpenAI embed failed: {e}", exc_info=True)
            raise

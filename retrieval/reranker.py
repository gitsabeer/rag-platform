"""
Cross-encoder reranker wrapper (e.g., BGE reranker via sentence-transformers).
"""

from typing import Optional

from retrieval.bge_reranker import BGERerankerClient
from retrieval.models import RerankRequest, RerankResult
from shared.logger_util import get_logger

logger = get_logger(__name__)

MODEL_ALIASES = {
    "bge-reranker-base": "BAAI/bge-reranker-base",
    "bge-reranker-large": "BAAI/bge-reranker-large",
}


class Reranker:
    def __init__(self, model_name: str, model: Optional[BGERerankerClient] = None):
        self.model_name = model_name
        self._model: Optional[BGERerankerClient] = model
        self._load_attempted = model is not None

    def _get_model(self) -> Optional[BGERerankerClient]:
        if self._load_attempted:
            return self._model
        self._load_attempted = True

        resolved = MODEL_ALIASES.get(self.model_name, self.model_name)
        if resolved and "bge-reranker" in resolved.lower():
            try:
                self._model = BGERerankerClient(model_name=resolved)
            except Exception as e:
                logger.warning(
                    f"Failed to initialize reranker '{resolved}': {e}. Falling back to base scores."
                )
                self._model = None
        return self._model

    def rerank(self, request: RerankRequest) -> RerankResult:
        """
        Reranks the retrieved chunks based on relevance to the query.
        """
        if not request.chunks:
            return RerankResult(
                query_used=request.query,
                chunks=[],
                top_k_selected=0,
                debug={"reranker_model": self.model_name, "used": False},
            )

        logger.info(f"Reranking {len(request.chunks)} chunks for query: {request.query}")
        model = self._get_model()

        if model is not None:
            reranked_chunks = model.rerank(request.query, list(request.chunks))[: request.top_k]
            used_model = True
        else:
            logger.info("Reranker model not initialized. Falling back to base retrieval scores.")
            reranked_chunks = sorted(
                request.chunks,
                key=lambda x: x.score,
                reverse=True,
            )[: request.top_k]
            used_model = False

        return RerankResult(
            query_used=request.query,
            chunks=reranked_chunks,
            top_k_selected=len(reranked_chunks),
            debug={"reranker_model": self.model_name, "used": used_model},
        )

"""
Hybrid retriever combining concurrent vector similarity + BM25 keyword search,
multi-tenant ACL filtering, Reciprocal Rank Fusion (RRF), and cross-encoder reranking.
"""

from concurrent.futures import ThreadPoolExecutor
import math
import re
from typing import Any, Dict, List, Optional, Tuple

from config.settings import global_config
from llm_gateway.router import LLMGateway
from retrieval.acl_filters import build_acl_filters
from retrieval.cache import EmbeddingCache, build_embedding_cache, make_embedding_cache_key
from retrieval.factory import RetrievalFactory
from retrieval.models import (
    EmbeddingRequest,
    RerankRequest,
    RetrieveRequest,
    RetrieveResult,
    RetrievedChunk,
)
from retrieval.reranker import Reranker
from shared.logger_util import get_logger

logger = get_logger(__name__)


class HybridRetriever:
    def __init__(
        self,
        llm_gateway: LLMGateway,
        vector_client: Optional[Any] = None,
        bm25_client: Optional[Any] = None,
        rerank_client: Optional[Reranker] = None,
        embedding_cache: Optional[EmbeddingCache] = None,
        rrf_k: int = 60,
        vector_weight: float = 1.0,
        bm25_weight: float = 1.0,
        min_rerank_score: Optional[float] = None,
        dedupe_similarity_threshold: Optional[float] = None,
    ):
        self.embedding_client = llm_gateway.get_embedding_client()
        if self.embedding_client is None:
            logger.error("Embedding client is None. Cannot perform hybrid retrieval.")
            raise ValueError("Embedding client is None. Cannot perform hybrid retrieval.")

        factory = RetrievalFactory() if (vector_client is None or bm25_client is None) else None
        self.vector_client = vector_client or factory.get_vector_client()
        self.bm25_client = bm25_client or factory.get_bm25_client()
        self.rerank_client = rerank_client or Reranker(global_config.reranker_model)
        self.embedding_cache = (
            embedding_cache if embedding_cache is not None else build_embedding_cache()
        )
        self.rrf_k = rrf_k
        self.vector_weight = vector_weight
        self.bm25_weight = bm25_weight
        self.min_rerank_score = min_rerank_score
        self.dedupe_similarity_threshold = dedupe_similarity_threshold

    def _embedding_model_id(self) -> str:
        return str(
            getattr(self.embedding_client, "model_name", None)
            or getattr(self.embedding_client, "embedding_model_default", None)
            or global_config.local_embedding_model
        )

    def _get_query_embedding(self, query: str) -> Tuple[List[float], bool]:
        cache_key = make_embedding_cache_key(self._embedding_model_id(), query)
        cached = self.embedding_cache.get(cache_key)
        if cached is not None:
            return cached, True

        emb_resp = self.embedding_client.embed(EmbeddingRequest(texts=[query]))
        embedding = emb_resp.embeddings[0]
        self.embedding_cache.set(cache_key, embedding)
        return embedding, False

    def retrieve(self, req: RetrieveRequest) -> RetrieveResult:
        """
        Performs hybrid retrieval using concurrent vector search + BM25,
        Reciprocal Rank Fusion (RRF), and cross-encoder reranking.
        """
        logger.info(f"Hybrid retriever processing query: {req.query}")
        base_filters = req.filters or {}
        tenant_id = req.tenant_id or global_config.default_tenant_id
        user_id = req.user_id or "anonymous"
        acl_filter = build_acl_filters(tenant_id, user_id, req.user_groups)

        filters = {**base_filters, **acl_filter}

        strategy = getattr(req, "strategy", "hybrid") or "hybrid"
        cache_hit = False
        vector_hits: List[Dict[str, Any]] = []
        bm25_hits: List[Dict[str, Any]] = []

        if strategy == "bm25":
            # Exact keyword / identifier lookup: skip query embedding + KNN roundtrip
            bm25_hits = self.bm25_client.search(
                req.query,
                req.bm25_k,
                filters=filters,
            )
        elif strategy == "vector":
            # Semantic-only search: skip BM25 roundtrip
            embedding, cache_hit = self._get_query_embedding(req.query)
            vector_hits = self.vector_client.search(
                embedding,
                req.vector_k,
                filters=filters,
            )
        else:
            # 1. Embed query (with Redis/Valkey or in-memory cache)
            embedding, cache_hit = self._get_query_embedding(req.query)

            # 2. Concurrent Vector + BM25 search
            with ThreadPoolExecutor(max_workers=2) as executor:
                vec_future = executor.submit(
                    self.vector_client.search,
                    embedding,
                    req.vector_k,
                    filters=filters,
                )
                bm25_future = executor.submit(
                    self.bm25_client.search,
                    req.query,
                    req.bm25_k,
                    filters=filters,
                )
                vector_hits = vec_future.result()
                bm25_hits = bm25_future.result()

        # 3. Merge + dedupe via Reciprocal Rank Fusion (scale-invariant)
        merged, debug_merge = self._merge_and_dedupe(vector_hits, bm25_hits)

        # 4. Rerank
        reranked_chunks, debug_rerank = self._rerank(req.query, merged, top_k=req.top_k)
        was_reranked = bool(debug_rerank.get("used"))

        # 5. Confidence heuristic (evaluated on pre-filter top candidate so out-of-domain
        # queries preserve their true low confidence score even if all noise chunks are dropped)
        confidence = self._estimate_confidence(reranked_chunks, reranked=was_reranked)

        # 6. Deduplicate near-identical chunks & filter out low-signal noise chunks
        chunks, debug_filter = self._filter_and_dedupe_chunks(
            reranked_chunks,
            reranked=was_reranked,
        )

        debug = {
            "strategy": strategy,
            "embedding_cache": {
                "backend": getattr(self.embedding_cache, "backend_name", "custom"),
                "hit": cache_hit,
            },
            "merge": debug_merge,
            "rerank": debug_rerank,
            "filter": debug_filter,
        }

        return RetrieveResult(
            query_used=req.query,
            chunks=chunks,
            debug=debug,
            confidence=confidence,
        )

    # ---------- internals ----------

    def _merge_and_dedupe(
        self,
        vector_hits: List[Dict[str, Any]],
        bm25_hits: List[Dict[str, Any]],
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """
        Reciprocal Rank Fusion (RRF):
            score(d) = sum_i weight_i / (rrf_k + rank_i(d))
        Avoids unbounded BM25 scores dominating bounded vector cosine scores.
        """
        by_id: Dict[str, Dict[str, Any]] = {}

        def add_hits(hits: List[Dict[str, Any]], source: str, weight: float):
            for rank, h in enumerate(hits, start=1):
                cid = h["chunk_id"]
                raw_score = float(h.get("score", 0.0))
                rrf_contrib = weight / (self.rrf_k + rank)

                if cid not in by_id:
                    by_id[cid] = {
                        "chunk_id": cid,
                        "doc_id": h.get("doc_id", ""),
                        "text": h.get("text", ""),
                        "metadata": h.get("metadata", {}) if isinstance(h.get("metadata"), dict) else {},
                        "score": 0.0,
                        "source": source,
                        "scores": {},
                        "ranks": {},
                    }
                else:
                    by_id[cid]["source"] = "hybrid"

                by_id[cid]["scores"][source] = raw_score
                by_id[cid]["ranks"][source] = rank
                by_id[cid]["score"] += rrf_contrib

        add_hits(vector_hits, source="vector", weight=self.vector_weight)
        add_hits(bm25_hits, source="bm25", weight=self.bm25_weight)

        merged_sorted = sorted(by_id.values(), key=lambda x: x["score"], reverse=True)

        debug = {
            "fusion": "rrf",
            "rrf_k": self.rrf_k,
            "vector_count": len(vector_hits),
            "bm25_count": len(bm25_hits),
            "merged_count": len(merged_sorted),
        }
        return merged_sorted, debug

    def _rerank(
        self,
        query: str,
        merged_hits: List[Dict[str, Any]],
        top_k: int,
    ) -> Tuple[List[RetrievedChunk], Dict[str, Any]]:
        if not merged_hits:
            return [], {"used": False, "input_count": 0, "output_count": 0}

        candidates = [
            RetrievedChunk(
                chunk_id=h["chunk_id"],
                doc_id=h["doc_id"],
                text=h["text"],
                metadata=h.get("metadata", {}),
                score=float(h.get("score", 0.0)),
                source=h.get("source", "hybrid"),
            )
            for h in merged_hits
        ]

        rerank_res = self.rerank_client.rerank(
            RerankRequest(query=query, chunks=candidates, top_k=top_k)
        )

        debug = {
            "used": rerank_res.debug.get("used", True),
            "reranker_model": rerank_res.debug.get("reranker_model"),
            "input_count": len(candidates),
            "output_count": len(rerank_res.chunks),
        }
        return rerank_res.chunks, debug

    @staticmethod
    def _score_to_probability(score: float, already_probabilities: bool) -> float:
        if already_probabilities:
            prob = score
        else:
            prob = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, score))))
        return float(max(0.0, min(1.0, prob)))

    def _filter_and_dedupe_chunks(
        self,
        chunks: List[RetrievedChunk],
        reranked: bool = False,
    ) -> Tuple[List[RetrievedChunk], Dict[str, Any]]:
        """
        Suppresses exact/near-duplicate chunks (keeping the highest-scoring occurrence)
        and filters out low-signal reranked chunks below `min_rerank_score`.
        """
        min_score = (
            self.min_rerank_score
            if self.min_rerank_score is not None
            else global_config.min_rerank_score
        )
        dedupe_thresh = (
            self.dedupe_similarity_threshold
            if self.dedupe_similarity_threshold is not None
            else global_config.dedupe_similarity_threshold
        )

        if not chunks:
            return [], {
                "min_rerank_score": min_score,
                "dedupe_similarity_threshold": dedupe_thresh,
                "input_count": 0,
                "output_count": 0,
                "dropped_duplicates": 0,
                "dropped_low_signal": 0,
            }

        already_probabilities = all(0.0 <= float(c.score) <= 1.0 for c in chunks)
        kept: List[RetrievedChunk] = []
        seen_exact: set[str] = set()
        seen_token_sets: List[set[str]] = []
        dropped_duplicates = 0
        dropped_low_signal = 0

        for chunk in chunks:
            # 1. Drop low-signal chunks when reranked and below probability threshold
            if reranked and min_score > 0.0:
                prob = self._score_to_probability(float(chunk.score), already_probabilities)
                if prob < min_score:
                    dropped_low_signal += 1
                    continue

            # 2. Suppress exact and near-duplicate chunk text
            normalized = re.sub(r"\s+", " ", (chunk.text or "").strip().lower())
            if normalized in seen_exact:
                dropped_duplicates += 1
                continue

            tokens = set(re.findall(r"[a-z0-9]+", normalized))
            is_near_dup = False
            if tokens and dedupe_thresh < 1.0:
                for prev_tokens in seen_token_sets:
                    union_len = len(tokens | prev_tokens)
                    if union_len > 0 and (len(tokens & prev_tokens) / union_len) >= dedupe_thresh:
                        is_near_dup = True
                        break
            if is_near_dup:
                dropped_duplicates += 1
                continue

            seen_exact.add(normalized)
            if tokens:
                seen_token_sets.append(tokens)
            kept.append(chunk)

        return kept, {
            "min_rerank_score": min_score,
            "dedupe_similarity_threshold": dedupe_thresh,
            "input_count": len(chunks),
            "output_count": len(kept),
            "dropped_duplicates": dropped_duplicates,
            "dropped_low_signal": dropped_low_signal,
        }

    def _estimate_confidence(
        self,
        chunks: List[RetrievedChunk],
        reranked: bool = False,
    ) -> float:
        if not chunks:
            return 0.0

        top = float(chunks[0].score)
        if reranked:
            # Modern sentence-transformers CrossEncoder (e.g. BAAI/bge-reranker-base)
            # already applies Sigmoid() returning calibrated probabilities in [0, 1].
            # Only apply sigmoid when scores fall outside [0, 1] (raw logits).
            already_probabilities = all(0.0 <= float(c.score) <= 1.0 for c in chunks)
            prob = self._score_to_probability(top, already_probabilities)
            return round(prob, 4)

        # RRF max theoretical score when rank=1 in both lists
        max_rrf = (self.vector_weight + self.bm25_weight) / (self.rrf_k + 1)
        norm_top = min(1.0, max(0.0, top / max_rrf)) if max_rrf > 0 else 0.0
        return round(float(norm_top), 4)

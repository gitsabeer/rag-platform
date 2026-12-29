"""
Tests for self-hosted Redis / Valkey + in-memory query embedding cache:
- Deterministic model-scoped & query-normalized keys
- InMemoryEmbeddingCache LRU eviction and TTL expiration
- RedisEmbeddingCache GET/SETEx roundtrip and fail-open behavior on outages
- build_embedding_cache graceful fallback when Redis is unavailable
- HybridRetriever cache hit/miss avoiding redundant embedding calls
"""

import json
import time
from unittest.mock import MagicMock

from retrieval.cache import (
    InMemoryEmbeddingCache,
    NoOpEmbeddingCache,
    RedisEmbeddingCache,
    build_embedding_cache,
    make_embedding_cache_key,
)
from retrieval.hybrid_retriever import HybridRetriever
from retrieval.models import EmbeddingResponse, RetrieveRequest
from retrieval.reranker import Reranker


def test_embedding_cache_key_normalization_and_model_scoping():
    k1 = make_embedding_cache_key("BAAI/bge-small-en-v1.5", "  What is   Hybrid Search? ")
    k2 = make_embedding_cache_key("BAAI/bge-small-en-v1.5", "what is hybrid search?")
    k3 = make_embedding_cache_key("text-embedding-3-small", "what is hybrid search?")

    assert k1 == k2
    assert k1 != k3


def test_in_memory_cache_lru_eviction_and_ttl():
    cache = InMemoryEmbeddingCache(max_entries=2, ttl_seconds=60)
    cache.set("k1", [0.1, 0.2])
    cache.set("k2", [0.3, 0.4])
    # Touch k1 so k2 becomes least-recently-used
    assert cache.get("k1") == [0.1, 0.2]
    cache.set("k3", [0.5, 0.6])

    assert cache.get("k2") is None
    assert cache.get("k1") == [0.1, 0.2]
    assert cache.get("k3") == [0.5, 0.6]

    # TTL expiration
    short_cache = InMemoryEmbeddingCache(max_entries=10, ttl_seconds=1)
    short_cache.set("exp", [1.0], ttl_seconds=1)
    # Manually backdate expiration for instant deterministic test
    short_cache._store["exp"] = (time.monotonic() - 1.0, [1.0])
    assert short_cache.get("exp") is None


def test_redis_embedding_cache_roundtrip_and_fail_open():
    backing: dict[str, str] = {}
    fake_redis = MagicMock()
    fake_redis.ping.return_value = True
    fake_redis.get.side_effect = lambda k: backing.get(k)
    fake_redis.setex.side_effect = lambda k, ttl, val: backing.__setitem__(k, val)

    cache = RedisEmbeddingCache(ttl_seconds=120, client=fake_redis)
    assert cache.ping() is True
    assert cache.get("missing") is None

    cache.set("abc", [0.25, 0.75])
    assert fake_redis.setex.call_args[0][0] == "rag:emb:abc"
    assert fake_redis.setex.call_args[0][1] == 120
    assert json.loads(fake_redis.setex.call_args[0][2]) == [0.25, 0.75]
    assert cache.get("abc") == [0.25, 0.75]

    # Fail-open when Redis raises connection error
    broken_redis = MagicMock()
    broken_redis.get.side_effect = ConnectionError("redis down")
    broken_redis.setex.side_effect = ConnectionError("redis down")
    broken_cache = RedisEmbeddingCache(client=broken_redis)
    assert broken_cache.get("abc") is None
    broken_cache.set("abc", [0.1])  # Must not raise


def test_build_embedding_cache_backends_and_fallback():
    assert isinstance(build_embedding_cache(backend="none"), NoOpEmbeddingCache)
    assert isinstance(build_embedding_cache(backend="memory"), InMemoryEmbeddingCache)
    # Unreachable/uninstalled Redis falls back cleanly to InMemoryEmbeddingCache
    fb = build_embedding_cache(
        backend="redis",
        redis_url="redis://127.0.0.1:1/0",
        fallback_to_memory=True,
    )
    assert isinstance(fb, InMemoryEmbeddingCache)


def test_hybrid_retriever_uses_redis_embedding_cache_on_repeat_queries():
    backing: dict[str, str] = {}
    fake_redis = MagicMock()
    fake_redis.get.side_effect = lambda k: backing.get(k)
    fake_redis.setex.side_effect = lambda k, ttl, val: backing.__setitem__(k, val)
    redis_cache = RedisEmbeddingCache(client=fake_redis)

    fake_gw = MagicMock()
    fake_emb = MagicMock()
    fake_emb.model_name = "BAAI/bge-small-en-v1.5"
    fake_emb.embed.return_value = EmbeddingResponse(embeddings=[[0.1, 0.2, 0.3, 0.4]], model="BAAI/bge-small-en-v1.5")
    fake_gw.get_embedding_client.return_value = fake_emb

    fake_vec = MagicMock()
    fake_vec.search.return_value = [
        {"chunk_id": "c1", "doc_id": "d1", "text": "cached result", "metadata": {}, "score": 0.9}
    ]
    fake_bm25 = MagicMock()
    fake_bm25.search.return_value = []

    retriever = HybridRetriever(
        fake_gw,
        vector_client=fake_vec,
        bm25_client=fake_bm25,
        rerank_client=Reranker("none"),
        embedding_cache=redis_cache,
    )

    # First query: cache miss -> calls embedding_client once
    r1 = retriever.retrieve(RetrieveRequest(query="What is RAG?", tenant_id="acme"))
    assert r1.debug["embedding_cache"] == {"backend": "redis", "hit": False}
    assert fake_emb.embed.call_count == 1

    # Second query (different case/spacing): cache hit -> embedding_client NOT called again
    r2 = retriever.retrieve(RetrieveRequest(query="  what   is rag? ", tenant_id="acme"))
    assert r2.debug["embedding_cache"] == {"backend": "redis", "hit": True}
    assert fake_emb.embed.call_count == 1

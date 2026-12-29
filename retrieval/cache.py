"""
Pluggable query embedding cache supporting self-hosted Redis / Valkey and
in-memory thread-safe LRU+TTL fallback.

Cache keys are scoped by `(model_name, normalized_query)` so changing embedding
models never returns vectors of the wrong dimensionality.
All Redis operations fail open so cache outages never break live RAG queries.
"""

from collections import OrderedDict
import hashlib
import json
import threading
import time
from typing import Any, List, Optional, Protocol

from config.settings import global_config
from shared.logger_util import get_logger

logger = get_logger(__name__)


def make_embedding_cache_key(model_name: str, query: str) -> str:
    """Deterministic key scoped by embedding model and normalized query text."""
    normalized = " ".join((query or "").strip().lower().split())
    digest = hashlib.sha256(f"{model_name}:{normalized}".encode("utf-8")).hexdigest()
    return digest


class EmbeddingCache(Protocol):
    backend_name: str

    def get(self, key: str) -> Optional[List[float]]:
        ...

    def set(
        self,
        key: str,
        embedding: List[float],
        ttl_seconds: Optional[int] = None,
    ) -> None:
        ...


class NoOpEmbeddingCache:
    backend_name = "none"

    def get(self, key: str) -> Optional[List[float]]:
        return None

    def set(
        self,
        key: str,
        embedding: List[float],
        ttl_seconds: Optional[int] = None,
    ) -> None:
        return None


class InMemoryEmbeddingCache:
    """Thread-safe LRU + TTL in-process embedding cache (zero external dependencies)."""

    backend_name = "memory"

    def __init__(self, max_entries: int = 2048, ttl_seconds: int = 3600):
        self.max_entries = max(1, max_entries)
        self.ttl_seconds = max(1, ttl_seconds)
        self._lock = threading.Lock()
        self._store: OrderedDict[str, tuple[float, List[float]]] = OrderedDict()

    def get(self, key: str) -> Optional[List[float]]:
        now = time.monotonic()
        with self._lock:
            item = self._store.get(key)
            if item is None:
                return None
            expires_at, vector = item
            if now >= expires_at:
                self._store.pop(key, None)
                return None
            self._store.move_to_end(key)
            return list(vector)

    def set(
        self,
        key: str,
        embedding: List[float],
        ttl_seconds: Optional[int] = None,
    ) -> None:
        ttl = ttl_seconds if ttl_seconds is not None else self.ttl_seconds
        expires_at = time.monotonic() + max(1, ttl)
        with self._lock:
            self._store[key] = (expires_at, list(embedding))
            self._store.move_to_end(key)
            while len(self._store) > self.max_entries:
                self._store.popitem(last=False)


class RedisEmbeddingCache:
    """
    Self-hosted Redis / Valkey embedding cache.
    Fails open on network/connection errors so retrieval continues uninterrupted.
    """

    backend_name = "redis"

    def __init__(
        self,
        redis_url: str = "redis://localhost:6379/0",
        ttl_seconds: int = 3600,
        key_prefix: str = "rag:emb:",
        connect_timeout: float = 1.0,
        client: Optional[Any] = None,
    ):
        self.redis_url = redis_url
        self.ttl_seconds = max(1, ttl_seconds)
        self.key_prefix = key_prefix

        if client is not None:
            self._client = client
        else:
            import redis

            self._client = redis.Redis.from_url(
                redis_url,
                socket_connect_timeout=connect_timeout,
                socket_timeout=connect_timeout,
                decode_responses=True,
            )

    def _full_key(self, key: str) -> str:
        return f"{self.key_prefix}{key}"

    def ping(self) -> bool:
        try:
            return bool(self._client.ping())
        except Exception:
            return False

    def get(self, key: str) -> Optional[List[float]]:
        try:
            raw = self._client.get(self._full_key(key))
            if not raw:
                return None
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8")
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                return [float(x) for x in parsed]
            return None
        except Exception as exc:
            logger.warning(f"Redis embedding cache GET failed (failing open): {exc}")
            return None

    def set(
        self,
        key: str,
        embedding: List[float],
        ttl_seconds: Optional[int] = None,
    ) -> None:
        ttl = ttl_seconds if ttl_seconds is not None else self.ttl_seconds
        try:
            payload = json.dumps(embedding)
            self._client.setex(self._full_key(key), max(1, ttl), payload)
        except Exception as exc:
            logger.warning(f"Redis embedding cache SET failed (failing open): {exc}")


def build_embedding_cache(
    backend: Optional[str] = None,
    redis_url: Optional[str] = None,
    ttl_seconds: Optional[int] = None,
    max_entries: Optional[int] = None,
    fallback_to_memory: bool = True,
) -> EmbeddingCache:
    """
    Creates the configured EmbeddingCache. When backend=='redis' and either
    `redis` is not installed or the server is unreachable at startup, gracefully
    falls back to InMemoryEmbeddingCache if fallback_to_memory=True.
    """
    selected = (backend or global_config.embedding_cache_backend or "memory").lower().strip()
    ttl = ttl_seconds if ttl_seconds is not None else global_config.embedding_cache_ttl_seconds
    max_items = max_entries if max_entries is not None else global_config.embedding_cache_max_entries

    if selected == "none":
        return NoOpEmbeddingCache()

    if selected == "redis":
        url = redis_url or global_config.redis_url
        try:
            cache = RedisEmbeddingCache(redis_url=url, ttl_seconds=ttl)
            if cache.ping():
                logger.info(f"Connected to Redis/Valkey embedding cache at {url}")
                return cache
            raise ConnectionError(f"Ping failed for {url}")
        except Exception as exc:
            if not fallback_to_memory:
                raise
            logger.warning(
                f"Redis embedding cache unavailable ({exc}); falling back to InMemoryEmbeddingCache."
            )
            return InMemoryEmbeddingCache(max_entries=max_items, ttl_seconds=ttl)

    return InMemoryEmbeddingCache(max_entries=max_items, ttl_seconds=ttl)

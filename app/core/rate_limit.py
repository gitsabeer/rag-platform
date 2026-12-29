"""
Per-tenant rate limiting reusing self-hosted Redis / Valkey, with automatic
thread-safe in-memory sliding-window fallback and fail-open resilience.
"""

from collections import deque
from functools import lru_cache
import threading
import time
from typing import Any, Deque, Dict, Optional, Protocol

from fastapi import Depends, Response
from pydantic import BaseModel

from app.core.auth import get_auth_context
from app.core.errors import RateLimitExceededError
from config.settings import global_config
from schemas.api import AuthContext
from shared.logger_util import get_logger

logger = get_logger(__name__)


class RateLimitResult(BaseModel):
    allowed: bool
    limit: int
    remaining: int
    reset_seconds: int


class RateLimiter(Protocol):
    backend_name: str

    def check(self, tenant_id: str) -> RateLimitResult:
        ...


class NoOpRateLimiter:
    backend_name = "none"

    def __init__(self, limit: int = 60, window_seconds: int = 60):
        self.limit = limit
        self.window_seconds = window_seconds

    def check(self, tenant_id: str) -> RateLimitResult:
        return RateLimitResult(
            allowed=True,
            limit=self.limit,
            remaining=self.limit,
            reset_seconds=self.window_seconds,
        )


class InMemoryRateLimiter:
    """Thread-safe per-tenant sliding-window rate limiter."""

    backend_name = "memory"

    def __init__(self, limit: int = 60, window_seconds: int = 60):
        self.limit = max(1, limit)
        self.window_seconds = max(1, window_seconds)
        self._lock = threading.Lock()
        self._buckets: Dict[str, Deque[float]] = {}

    def check(self, tenant_id: str) -> RateLimitResult:
        now = time.monotonic()
        cutoff = now - self.window_seconds

        with self._lock:
            dq = self._buckets.setdefault(tenant_id, deque())
            while dq and dq[0] <= cutoff:
                dq.popleft()

            if len(dq) >= self.limit:
                retry = max(1, int(self.window_seconds - (now - dq[0])) + 1)
                return RateLimitResult(
                    allowed=False,
                    limit=self.limit,
                    remaining=0,
                    reset_seconds=retry,
                )

            dq.append(now)
            remaining = max(0, self.limit - len(dq))
            reset = max(1, int(self.window_seconds - (now - dq[0])) + 1)
            return RateLimitResult(
                allowed=True,
                limit=self.limit,
                remaining=remaining,
                reset_seconds=reset,
            )


class RedisRateLimiter:
    """
    Distributed per-tenant fixed-window rate limiter backed by self-hosted Redis / Valkey.
    Fails open on Redis errors so cache/broker outages never block legitimate API traffic.
    """

    backend_name = "redis"

    def __init__(
        self,
        redis_url: str = "redis://localhost:6379/0",
        limit: int = 60,
        window_seconds: int = 60,
        key_prefix: str = "rag:rl:",
        connect_timeout: float = 1.0,
        client: Optional[Any] = None,
    ):
        self.limit = max(1, limit)
        self.window_seconds = max(1, window_seconds)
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

    def ping(self) -> bool:
        try:
            return bool(self._client.ping())
        except Exception:
            return False

    def check(self, tenant_id: str) -> RateLimitResult:
        now = int(time.time())
        bucket = now // self.window_seconds
        reset_seconds = max(1, self.window_seconds - (now % self.window_seconds))
        key = f"{self.key_prefix}{tenant_id}:{bucket}"

        try:
            count = int(self._client.incr(key))
            if count == 1:
                self._client.expire(key, self.window_seconds + 1)

            allowed = count <= self.limit
            remaining = max(0, self.limit - count)
            return RateLimitResult(
                allowed=allowed,
                limit=self.limit,
                remaining=remaining,
                reset_seconds=reset_seconds,
            )
        except Exception as exc:
            logger.warning(f"Redis rate limiter failed (failing open): {exc}")
            return RateLimitResult(
                allowed=True,
                limit=self.limit,
                remaining=self.limit,
                reset_seconds=reset_seconds,
            )


def build_rate_limiter(
    backend: Optional[str] = None,
    redis_url: Optional[str] = None,
    limit: Optional[int] = None,
    window_seconds: Optional[int] = None,
    fallback_to_memory: bool = True,
) -> RateLimiter:
    rpm = limit if limit is not None else global_config.rate_limit_requests_per_minute
    win = window_seconds if window_seconds is not None else global_config.rate_limit_window_seconds
    selected = (backend or global_config.rate_limit_backend or "memory").lower().strip()

    if not global_config.rate_limit_enabled or selected == "none":
        return NoOpRateLimiter(limit=rpm, window_seconds=win)

    if selected == "redis":
        url = redis_url or global_config.redis_url
        try:
            limiter = RedisRateLimiter(redis_url=url, limit=rpm, window_seconds=win)
            if limiter.ping():
                logger.info(f"Connected to Redis/Valkey rate limiter at {url} ({rpm} req/{win}s)")
                return limiter
            raise ConnectionError(f"Ping failed for {url}")
        except Exception as exc:
            if not fallback_to_memory:
                raise
            logger.warning(
                f"Redis rate limiter unavailable ({exc}); falling back to InMemoryRateLimiter."
            )
            return InMemoryRateLimiter(limit=rpm, window_seconds=win)

    return InMemoryRateLimiter(limit=rpm, window_seconds=win)


@lru_cache(maxsize=1)
def get_rate_limiter() -> RateLimiter:
    return build_rate_limiter()


def enforce_rate_limit(
    response: Response,
    auth: AuthContext = Depends(get_auth_context),
    limiter: RateLimiter = Depends(get_rate_limiter),
) -> RateLimitResult:
    """
    FastAPI dependency enforcing per-tenant rate limits and emitting standard
    X-RateLimit-* response headers.
    """
    if not global_config.rate_limit_enabled:
        return RateLimitResult(
            allowed=True,
            limit=global_config.rate_limit_requests_per_minute,
            remaining=global_config.rate_limit_requests_per_minute,
            reset_seconds=global_config.rate_limit_window_seconds,
        )

    result = limiter.check(auth.tenant_id)
    response.headers["X-RateLimit-Limit"] = str(result.limit)
    response.headers["X-RateLimit-Remaining"] = str(result.remaining)
    response.headers["X-RateLimit-Reset"] = str(result.reset_seconds)

    if not result.allowed:
        raise RateLimitExceededError(
            f"Rate limit exceeded for tenant '{auth.tenant_id}' ({result.limit} requests per window).",
            retry_after=result.reset_seconds,
        )
    return result

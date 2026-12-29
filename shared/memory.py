"""
Multi-tenant conversation memory store for multi-turn RAG chat sessions.

Supports:
  - RedisConversationStore (reuses self-hosted Valkey/Redis, fails open on outages)
  - InMemoryConversationStore (thread-safe LRU + TTL fallback)
  - NoOpConversationStore

Keys are strictly scoped by `(tenant_id, session_id)` so one tenant can never
read or overwrite another tenant's conversation history.
"""

from collections import OrderedDict
from datetime import datetime, timezone
import json
import threading
import time
from typing import Any, Dict, List, Literal, Optional, Protocol

from pydantic import BaseModel

from config.settings import global_config
from shared.logger_util import get_logger

logger = get_logger(__name__)


class TurnMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str
    timestamp: str


class ConversationMemoryStore(Protocol):
    backend_name: str

    def get_history(
        self,
        tenant_id: str,
        session_id: str,
        max_turns: Optional[int] = None,
    ) -> List[TurnMessage]:
        ...

    def append_turn(
        self,
        tenant_id: str,
        session_id: str,
        user_message: str,
        assistant_message: str,
    ) -> None:
        ...

    def clear(self, tenant_id: str, session_id: str) -> None:
        ...


def format_history(history: List[Dict[str, Any]] | List[TurnMessage]) -> str:
    """Formats conversation turns into a concise transcript block for prompts."""
    lines: List[str] = []
    for item in history or []:
        if isinstance(item, TurnMessage):
            role, content = item.role, item.content
        elif isinstance(item, dict):
            role, content = item.get("role", "user"), item.get("content", "")
        else:
            continue
        label = "User" if str(role).lower() == "user" else "Assistant"
        if content:
            lines.append(f"{label}: {content}")
    return "\n".join(lines)


class NoOpConversationStore:
    backend_name = "none"

    def get_history(
        self, tenant_id: str, session_id: str, max_turns: Optional[int] = None
    ) -> List[TurnMessage]:
        return []

    def append_turn(
        self, tenant_id: str, session_id: str, user_message: str, assistant_message: str
    ) -> None:
        return None

    def clear(self, tenant_id: str, session_id: str) -> None:
        return None


class InMemoryConversationStore:
    """Thread-safe LRU + TTL in-process conversation history store."""

    backend_name = "memory"

    def __init__(
        self,
        max_sessions: int = 1000,
        max_turns: int = 10,
        ttl_seconds: int = 3600,
    ):
        self.max_sessions = max(1, max_sessions)
        self.max_turns = max(1, max_turns)
        self.ttl_seconds = max(1, ttl_seconds)
        self._lock = threading.Lock()
        self._store: OrderedDict[str, tuple[float, List[TurnMessage]]] = OrderedDict()

    @staticmethod
    def _key(tenant_id: str, session_id: str) -> str:
        return f"{tenant_id}:{session_id}"

    def get_history(
        self,
        tenant_id: str,
        session_id: str,
        max_turns: Optional[int] = None,
    ) -> List[TurnMessage]:
        if not session_id:
            return []
        key = self._key(tenant_id, session_id)
        now = time.monotonic()
        limit = (max_turns if max_turns is not None else self.max_turns) * 2

        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return []
            expires_at, messages = entry
            if now >= expires_at:
                self._store.pop(key, None)
                return []
            self._store.move_to_end(key)
            return list(messages[-limit:])

    def append_turn(
        self,
        tenant_id: str,
        session_id: str,
        user_message: str,
        assistant_message: str,
    ) -> None:
        if not session_id:
            return
        key = self._key(tenant_id, session_id)
        ts = datetime.now(timezone.utc).isoformat()
        now = time.monotonic()
        max_messages = self.max_turns * 2

        with self._lock:
            entry = self._store.get(key)
            messages: List[TurnMessage] = []
            if entry is not None and now < entry[0]:
                messages = list(entry[1])

            messages.append(TurnMessage(role="user", content=user_message, timestamp=ts))
            messages.append(TurnMessage(role="assistant", content=assistant_message, timestamp=ts))
            messages = messages[-max_messages:]

            self._store[key] = (now + self.ttl_seconds, messages)
            self._store.move_to_end(key)
            while len(self._store) > self.max_sessions:
                self._store.popitem(last=False)

    def clear(self, tenant_id: str, session_id: str) -> None:
        if not session_id:
            return
        with self._lock:
            self._store.pop(self._key(tenant_id, session_id), None)


class RedisConversationStore:
    """
    Self-hosted Redis / Valkey multi-turn conversation store.
    Uses per-(tenant, session) lists with LTRIM + EXPIRE and fails open on errors.
    """

    backend_name = "redis"

    def __init__(
        self,
        redis_url: str = "redis://localhost:6379/0",
        max_turns: int = 10,
        ttl_seconds: int = 3600,
        key_prefix: str = "rag:sess:",
        connect_timeout: float = 1.0,
        client: Optional[Any] = None,
    ):
        self.redis_url = redis_url
        self.max_turns = max(1, max_turns)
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

    def _full_key(self, tenant_id: str, session_id: str) -> str:
        return f"{self.key_prefix}{tenant_id}:{session_id}"

    def ping(self) -> bool:
        try:
            return bool(self._client.ping())
        except Exception:
            return False

    def get_history(
        self,
        tenant_id: str,
        session_id: str,
        max_turns: Optional[int] = None,
    ) -> List[TurnMessage]:
        if not session_id:
            return []
        limit = (max_turns if max_turns is not None else self.max_turns) * 2
        key = self._full_key(tenant_id, session_id)
        try:
            raw_items = self._client.lrange(key, -limit, -1)
            messages: List[TurnMessage] = []
            for raw in raw_items or []:
                if isinstance(raw, bytes):
                    raw = raw.decode("utf-8")
                messages.append(TurnMessage(**json.loads(raw)))
            return messages
        except Exception as exc:
            logger.warning(f"Redis conversation GET failed (failing open): {exc}")
            return []

    def append_turn(
        self,
        tenant_id: str,
        session_id: str,
        user_message: str,
        assistant_message: str,
    ) -> None:
        if not session_id:
            return
        key = self._full_key(tenant_id, session_id)
        ts = datetime.now(timezone.utc).isoformat()
        max_messages = self.max_turns * 2
        user_json = TurnMessage(role="user", content=user_message, timestamp=ts).model_dump_json()
        asst_json = TurnMessage(role="assistant", content=assistant_message, timestamp=ts).model_dump_json()
        try:
            self._client.rpush(key, user_json, asst_json)
            self._client.ltrim(key, -max_messages, -1)
            self._client.expire(key, self.ttl_seconds)
        except Exception as exc:
            logger.warning(f"Redis conversation APPEND failed (failing open): {exc}")

    def clear(self, tenant_id: str, session_id: str) -> None:
        if not session_id:
            return
        try:
            self._client.delete(self._full_key(tenant_id, session_id))
        except Exception as exc:
            logger.warning(f"Redis conversation CLEAR failed (failing open): {exc}")


def build_conversation_store(
    backend: Optional[str] = None,
    redis_url: Optional[str] = None,
    max_turns: Optional[int] = None,
    ttl_seconds: Optional[int] = None,
    fallback_to_memory: bool = True,
) -> ConversationMemoryStore:
    selected = (backend or global_config.conversation_memory_backend or "memory").lower().strip()
    turns = max_turns if max_turns is not None else global_config.conversation_max_turns
    ttl = ttl_seconds if ttl_seconds is not None else global_config.conversation_ttl_seconds

    if selected == "none":
        return NoOpConversationStore()

    if selected == "redis":
        url = redis_url or global_config.redis_url
        try:
            store = RedisConversationStore(redis_url=url, max_turns=turns, ttl_seconds=ttl)
            if store.ping():
                logger.info(f"Connected to Redis/Valkey conversation store at {url}")
                return store
            raise ConnectionError(f"Ping failed for {url}")
        except Exception as exc:
            if not fallback_to_memory:
                raise
            logger.warning(
                f"Redis conversation store unavailable ({exc}); falling back to InMemoryConversationStore."
            )
            return InMemoryConversationStore(max_turns=turns, ttl_seconds=ttl)

    return InMemoryConversationStore(max_turns=turns, ttl_seconds=ttl)

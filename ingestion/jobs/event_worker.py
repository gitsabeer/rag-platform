"""
Async event-driven ingestion queue and worker backed by Redis/Valkey Streams
(with an in-memory fallback queue for local development and unit tests).

Provides consumer-group delivery (`XADD`, `XGROUP CREATE`, `XREADGROUP`, `XACK`)
and a Dead Letter Queue (DLQ) stream so failed/poison-pill documents never block
other ingestion jobs.

Run a worker process:
    python -m ingestion.jobs.event_worker --consumer worker-1
"""

import argparse
from collections import deque
import json
import socket
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Protocol, Tuple
import uuid

from config.settings import global_config
from ingestion.jobs.batch_ingest import build_llm_gateway
from ingestion.jobs.watch_changes import DocumentChangeEvent, process_change_event
from llm_gateway.router import LLMGateway
from retrieval.base import BaseRetrievalClient
from retrieval.bm25_client import BM25Client
from retrieval.factory import RetrievalFactory
from retrieval.vector_client import VectorClient
from shared.logger_util import get_logger

logger = get_logger(__name__)


class IngestionEventQueue(Protocol):
    backend_name: str

    def enqueue(self, event: DocumentChangeEvent) -> str:
        """Publishes a DocumentChangeEvent and returns its message/job ID."""
        ...

    def consume_batch(
        self,
        consumer_name: str,
        count: int = 10,
        block_ms: int = 2000,
    ) -> List[Tuple[str, DocumentChangeEvent]]:
        """Reads up to `count` pending events for this consumer."""
        ...

    def ack(self, message_id: str) -> None:
        """Acknowledges successful processing of `message_id`."""
        ...

    def send_to_dlq(self, message_id: str, event: DocumentChangeEvent, error: str) -> str:
        """Routes a failed event to the Dead Letter Queue stream."""
        ...


class InMemoryIngestionQueue:
    """Thread-safe in-memory ingestion queue for tests and single-process local runs."""

    backend_name = "memory"

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pending: Deque[Tuple[str, DocumentChangeEvent]] = deque()
        self._in_flight: Dict[str, DocumentChangeEvent] = {}
        self.acked_ids: List[str] = []
        self.dlq_entries: List[Dict[str, Any]] = []

    def enqueue(self, event: DocumentChangeEvent) -> str:
        msg_id = f"mem-{uuid.uuid4().hex[:12]}"
        with self._lock:
            self._pending.append((msg_id, event))
        return msg_id

    def consume_batch(
        self,
        consumer_name: str,
        count: int = 10,
        block_ms: int = 0,
    ) -> List[Tuple[str, DocumentChangeEvent]]:
        batch: List[Tuple[str, DocumentChangeEvent]] = []
        with self._lock:
            while self._pending and len(batch) < count:
                msg_id, evt = self._pending.popleft()
                self._in_flight[msg_id] = evt
                batch.append((msg_id, evt))
        return batch

    def ack(self, message_id: str) -> None:
        with self._lock:
            self._in_flight.pop(message_id, None)
            self.acked_ids.append(message_id)

    def send_to_dlq(self, message_id: str, event: DocumentChangeEvent, error: str) -> str:
        dlq_id = f"dlq-{uuid.uuid4().hex[:12]}"
        with self._lock:
            self.dlq_entries.append(
                {
                    "dlq_id": dlq_id,
                    "original_message_id": message_id,
                    "error": error,
                    "event": event.model_dump(),
                }
            )
        return dlq_id


class RedisStreamIngestionQueue:
    """
    Production Redis / Valkey Streams ingestion queue with consumer groups & DLQ.
    """

    backend_name = "redis_streams"

    def __init__(
        self,
        redis_url: str = "redis://localhost:6379/0",
        stream_key: str = "rag:ingest:events",
        dlq_stream_key: str = "rag:ingest:dlq",
        consumer_group: str = "rag-ingest-workers",
        client: Optional[Any] = None,
        auto_create_group: bool = True,
    ):
        self.redis_url = redis_url
        self.stream_key = stream_key
        self.dlq_stream_key = dlq_stream_key
        self.consumer_group = consumer_group

        if client is not None:
            self.client = client
        else:
            import redis

            self.client = redis.Redis.from_url(
                redis_url,
                decode_responses=True,
                socket_connect_timeout=2.0,
                socket_timeout=5.0,
            )

        if auto_create_group:
            self.ensure_group()

    def ensure_group(self) -> None:
        try:
            self.client.xgroup_create(
                name=self.stream_key,
                groupname=self.consumer_group,
                id="0",
                mkstream=True,
            )
        except Exception as exc:
            # BUSYGROUP means the consumer group already exists — safe to ignore
            if "BUSYGROUP" not in str(exc):
                logger.warning(f"Could not ensure Redis Stream group '{self.consumer_group}': {exc}")

    def enqueue(self, event: DocumentChangeEvent) -> str:
        payload = {"payload": event.model_dump_json()}
        msg_id = self.client.xadd(self.stream_key, payload)
        return msg_id.decode("utf-8") if isinstance(msg_id, bytes) else str(msg_id)

    def consume_batch(
        self,
        consumer_name: str,
        count: int = 10,
        block_ms: int = 2000,
    ) -> List[Tuple[str, DocumentChangeEvent]]:
        raw = self.client.xreadgroup(
            groupname=self.consumer_group,
            consumername=consumer_name,
            streams={self.stream_key: ">"},
            count=count,
            block=block_ms,
        )
        results: List[Tuple[str, DocumentChangeEvent]] = []
        if not raw:
            return results

        for _stream_name, messages in raw:
            for msg_id, fields in messages:
                decoded_id = msg_id.decode("utf-8") if isinstance(msg_id, bytes) else str(msg_id)
                raw_payload = fields.get("payload") or fields.get(b"payload")
                if isinstance(raw_payload, bytes):
                    raw_payload = raw_payload.decode("utf-8")
                if not raw_payload:
                    continue
                event = DocumentChangeEvent(**json.loads(raw_payload))
                results.append((decoded_id, event))
        return results

    def ack(self, message_id: str) -> None:
        self.client.xack(self.stream_key, self.consumer_group, message_id)

    def send_to_dlq(self, message_id: str, event: DocumentChangeEvent, error: str) -> str:
        dlq_id = self.client.xadd(
            self.dlq_stream_key,
            {
                "original_message_id": message_id,
                "error": str(error)[:1000],
                "payload": event.model_dump_json(),
            },
        )
        return dlq_id.decode("utf-8") if isinstance(dlq_id, bytes) else str(dlq_id)


def build_ingestion_queue(
    backend: Optional[str] = None,
    redis_url: Optional[str] = None,
    stream_key: Optional[str] = None,
    dlq_stream_key: Optional[str] = None,
    consumer_group: Optional[str] = None,
) -> IngestionEventQueue:
    selected = (backend or global_config.ingestion_queue_backend or "redis").lower().strip()
    if selected == "memory":
        return InMemoryIngestionQueue()

    resolved_url = redis_url or global_config.redis_url
    try:
        queue = RedisStreamIngestionQueue(
            redis_url=resolved_url,
            stream_key=stream_key or global_config.ingestion_stream_key,
            dlq_stream_key=dlq_stream_key or global_config.ingestion_dlq_stream_key,
            consumer_group=consumer_group or global_config.ingestion_consumer_group,
        )
        queue.client.ping()
        logger.info(
            f"Connected to Redis/Valkey Streams ingestion queue '{queue.stream_key}' at {resolved_url}"
        )
        return queue
    except Exception as exc:
        logger.warning(
            f"Redis Streams ingestion queue unavailable ({exc}); falling back to InMemoryIngestionQueue."
        )
        return InMemoryIngestionQueue()


def process_stream_batch(
    queue: IngestionEventQueue,
    llm_gateway: LLMGateway,
    embedding_client: Any,
    vector_client: VectorClient,
    bm25_client: Optional[BM25Client] = None,
    metadata_client: Optional[BaseRetrievalClient] = None,
    consumer_name: str = "worker-1",
    count: int = 10,
    block_ms: int = 2000,
    add_summary: bool = False,
) -> Dict[str, int]:
    """
    Consumes and processes one batch of ingestion events.
    Successful events are ACKed; failing events are sent to DLQ and ACKed so they
    do not block the consumer group.
    """
    batch = queue.consume_batch(consumer_name=consumer_name, count=count, block_ms=block_ms)
    processed = 0
    failed = 0
    chunks_total = 0

    for msg_id, event in batch:
        try:
            chunks = process_change_event(
                event=event,
                llm_gateway=llm_gateway,
                embedding_client=embedding_client,
                vector_client=vector_client,
                bm25_client=bm25_client,
                metadata_client=metadata_client,
                add_summary=add_summary,
            )
            queue.ack(msg_id)
            processed += 1
            chunks_total += int(chunks or 0)
        except Exception as exc:
            failed += 1
            logger.error(
                f"Failed to process ingestion event msg_id='{msg_id}' doc_id='{event.doc_id}': {exc}",
                exc_info=True,
            )
            try:
                queue.send_to_dlq(msg_id, event, str(exc))
            finally:
                queue.ack(msg_id)

    return {
        "received": len(batch),
        "processed": processed,
        "failed": failed,
        "chunks_affected": chunks_total,
    }


def run_worker(
    consumer_name: str,
    batch_size: int = 10,
    block_ms: int = 2000,
    add_summary: bool = False,
    max_iterations: Optional[int] = None,
) -> None:
    """Runs the continuous async ingestion worker loop."""
    queue = build_ingestion_queue()
    llm_gateway = build_llm_gateway()
    factory = RetrievalFactory()

    embedding_client = llm_gateway.get_embedding_client()
    vector_client = factory.get_vector_client()
    skip_bm25 = global_config.vector_db_provider == global_config.bm25_db_provider
    bm25_client = None if skip_bm25 else factory.get_bm25_client()
    metadata_client = (
        factory.get_metadata_client(provider="opensearch", index_name="rag_metadata")
        if global_config.vector_db_provider == "opensearch"
        else None
    )

    logger.info(
        f"Starting ingestion event worker '{consumer_name}' on backend='{queue.backend_name}'..."
    )
    iterations = 0
    while max_iterations is None or iterations < max_iterations:
        stats = process_stream_batch(
            queue=queue,
            llm_gateway=llm_gateway,
            embedding_client=embedding_client,
            vector_client=vector_client,
            bm25_client=bm25_client,
            metadata_client=metadata_client,
            consumer_name=consumer_name,
            count=batch_size,
            block_ms=block_ms,
            add_summary=add_summary,
        )
        if stats["received"] > 0:
            logger.info(f"Worker '{consumer_name}' batch stats: {stats}")
        elif queue.backend_name == "memory":
            time.sleep(max(0.05, block_ms / 1000.0))
        iterations += 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Redis/Valkey Streams async ingestion worker.")
    parser.add_argument(
        "--consumer",
        default=f"worker-{socket.gethostname()}",
        help="Unique consumer name within the Redis Streams consumer group.",
    )
    parser.add_argument("--batch_size", type=int, default=10, help="Events per XREADGROUP batch.")
    parser.add_argument("--block_ms", type=int, default=2000, help="Blocking timeout in milliseconds.")
    parser.add_argument("--add_summary", action="store_true", help="Enable LLM chunk summaries.")
    args = parser.parse_args()

    run_worker(
        consumer_name=args.consumer,
        batch_size=args.batch_size,
        block_ms=args.block_ms,
        add_summary=args.add_summary,
    )


if __name__ == "__main__":
    main()

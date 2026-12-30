"""
Incremental ingestion handler for document_changed events (message bus or filesystem polling).
"""

import hashlib
import mimetypes
from pathlib import Path
import time
from typing import Any, Dict, Literal, Optional

from pydantic import BaseModel

from config.settings import global_config
from ingestion.chunking.semantic_chunker import semantic_chunk
from ingestion.connectors.filesystem import SUPPORTED_EXTENSIONS
from ingestion.enrichment.metadata_enricher import enrich_metadata
from ingestion.enrichment.summarizer import add_summaries
from ingestion.indexing.bm25_indexer import index_bm25
from ingestion.indexing.metadata_indexer import index_metadata
from ingestion.indexing.vector_indexer import index_vectors
from ingestion.parsers.dispatcher import parse_document
from llm_gateway.router import LLMGateway
from retrieval.base import BaseRetrievalClient
from retrieval.bm25_client import BM25Client
from retrieval.models import RawDocument
from retrieval.vector_client import VectorClient
from shared.logger_util import get_logger

logger = get_logger(__name__)


class DocumentChangeEvent(BaseModel):
    event_type: Literal["created", "updated", "deleted"]
    doc_id: str
    uri: str
    tenant_id: str = "default"
    source: str = "filesystem"
    version: str = "v1"
    subject: Optional[str] = None
    visibility: str = "tenant"
    filename: Optional[str] = None
    uploaded_by: Optional[str] = None
    add_summary: bool = False


def process_change_event(
    event: DocumentChangeEvent,
    llm_gateway: LLMGateway,
    embedding_client: Any,
    vector_client: VectorClient,
    bm25_client: Optional[BM25Client] = None,
    metadata_client: Optional[BaseRetrievalClient] = None,
    add_summary: bool = False,
) -> int:
    """
    Processes a single incremental document_changed event.
    Returns the number of chunks indexed (0 for deleted/unsupported files).
    """
    if event.event_type == "deleted":
        deleted_total = 0
        if hasattr(vector_client, "delete_by_doc_id"):
            deleted_total = int(vector_client.delete_by_doc_id(event.doc_id, event.tenant_id))
        if bm25_client is not None and hasattr(bm25_client, "delete_by_doc_id"):
            bm25_client.delete_by_doc_id(event.doc_id, event.tenant_id)
        if metadata_client is not None and hasattr(metadata_client, "delete_by_doc_id"):
            metadata_client.delete_by_doc_id(event.doc_id, event.tenant_id)
        logger.info(
            f"Deleted {deleted_total} chunk(s) for doc_id='{event.doc_id}' (tenant='{event.tenant_id}')."
        )
        return deleted_total

    path = Path(event.uri)
    if not path.is_file():
        logger.warning(f"Changed document path not found: {event.uri}")
        return 0

    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        return 0

    mime_type, _ = mimetypes.guess_type(str(path))
    doc_meta: Dict[str, Any] = {
        "ext": ext,
        "filename": event.filename or path.name,
        "mime_type": mime_type or "application/octet-stream",
    }
    if event.subject:
        doc_meta["subject"] = event.subject
    if event.uploaded_by:
        doc_meta["uploaded_by"] = event.uploaded_by

    raw_doc = RawDocument(
        doc_id=event.doc_id,
        source=event.source,
        uri=str(path),
        content=path.read_bytes(),
        metadata=doc_meta,
        version=event.version,
        tenant_id=event.tenant_id,
        visibility=event.visibility,
    )

    parsed = parse_document(raw_doc, llm_gateway=llm_gateway)
    if parsed is None:
        return 0

    chunks = [enrich_metadata(ch) for ch in semantic_chunk(parsed)]
    if not chunks:
        return 0

    if add_summary or event.add_summary:
        chunks = list(add_summaries(chunks, llm_gateway))

    index_vectors(chunks, embedding_client, vector_client)
    if bm25_client is not None:
        index_bm25(chunks, bm25_client)
    if metadata_client is not None:
        index_metadata(chunks, metadata_client)

    logger.info(f"Incrementally indexed {len(chunks)} chunks for '{event.doc_id}'.")
    return len(chunks)


def scan_changed_files(
    root_dir: str | Path,
    known_hashes: Dict[str, str],
    tenant_id: str = global_config.default_tenant_id,
) -> list[DocumentChangeEvent]:
    """Computes SHA-256 diffs against known_hashes and returns created/updated/deleted events."""
    root = Path(root_dir)
    events: list[DocumentChangeEvent] = []
    seen: set[str] = set()

    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        rel = str(path.relative_to(root))
        seen.add(rel)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        prev = known_hashes.get(rel)
        if prev is None:
            known_hashes[rel] = digest
            events.append(DocumentChangeEvent(event_type="created", doc_id=rel, uri=str(path), tenant_id=tenant_id))
        elif prev != digest:
            known_hashes[rel] = digest
            events.append(DocumentChangeEvent(event_type="updated", doc_id=rel, uri=str(path), tenant_id=tenant_id))

    for deleted_id in list(known_hashes.keys()):
        if deleted_id not in seen:
            del known_hashes[deleted_id]
            events.append(DocumentChangeEvent(event_type="deleted", doc_id=deleted_id, uri=str(root / deleted_id), tenant_id=tenant_id))

    return events


def watch_directory(
    root_dir: str | Path,
    llm_gateway: LLMGateway,
    embedding_client: Any,
    vector_client: VectorClient,
    bm25_client: Optional[BM25Client] = None,
    metadata_client: Optional[BaseRetrievalClient] = None,
    tenant_id: str = global_config.default_tenant_id,
    poll_interval_seconds: float = 10.0,
    add_summary: bool = False,
) -> None:
    """Polling watcher loop for local directories (drop-in counterpart to Kafka/Service Bus consumer)."""
    known_hashes: Dict[str, str] = {}
    logger.info(f"Watching '{root_dir}' every {poll_interval_seconds}s for tenant '{tenant_id}'...")
    while True:
        for event in scan_changed_files(root_dir, known_hashes, tenant_id=tenant_id):
            process_change_event(
                event=event,
                llm_gateway=llm_gateway,
                embedding_client=embedding_client,
                vector_client=vector_client,
                bm25_client=bm25_client,
                metadata_client=metadata_client,
                add_summary=add_summary,
            )
        time.sleep(poll_interval_seconds)

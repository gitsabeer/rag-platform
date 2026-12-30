"""
HTTP document upload and on-demand ingestion router (`POST /ingest/upload`).
Supports PDF, DOCX, Markdown, HTML, TXT, and images (via Vision LLM).
"""

from functools import lru_cache
import mimetypes
from pathlib import Path
import re
from typing import Any, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import Response

from app.api.routes_rag import get_llm_gateway
from app.core.auth import get_auth_context
from app.core.errors import GuardrailViolationError
from app.core.rate_limit import enforce_rate_limit
from config.settings import global_config
from ingestion.chunking.semantic_chunker import semantic_chunk
from ingestion.connectors.filesystem import SUPPORTED_EXTENSIONS
from ingestion.enrichment.metadata_enricher import enrich_metadata
from ingestion.enrichment.summarizer import add_summaries
from ingestion.indexing.bm25_indexer import index_bm25
from ingestion.indexing.metadata_indexer import index_metadata
from ingestion.indexing.vector_indexer import index_vectors
from ingestion.jobs.event_worker import IngestionEventQueue, build_ingestion_queue
from ingestion.jobs.watch_changes import DocumentChangeEvent
from ingestion.parsers.dispatcher import parse_document
from ingestion.storage.object_store import ObjectStore, build_object_store
from llm_gateway.router import LLMGateway
from retrieval.factory import RetrievalFactory
from retrieval.models import RawDocument
from schemas.api import (
    AuthContext,
    DeleteDocumentResponse,
    DocumentListResponse,
    IndexedDocumentSummary,
    UploadResponse,
)
from shared.logger_util import get_logger

logger = get_logger(__name__)
ingest_router = APIRouter(prefix="/ingest", tags=["ingestion"])

_SAFE_SEGMENT_RE = re.compile(r"[^a-zA-Z0-9._\-]+")


def _sanitize_segment(value: str, fallback: str) -> str:
    cleaned = _SAFE_SEGMENT_RE.sub("_", (value or "").strip()).strip("._-")
    return cleaned or fallback


@lru_cache(maxsize=1)
def get_ingest_clients() -> dict[str, Any]:
    factory = RetrievalFactory()
    vector_client = factory.get_vector_client()
    skip_bm25 = global_config.vector_db_provider == global_config.bm25_db_provider
    bm25_client = None if skip_bm25 else factory.get_bm25_client()
    metadata_client = (
        factory.get_metadata_client(provider="opensearch", index_name="rag_metadata")
        if global_config.vector_db_provider == "opensearch"
        else None
    )
    return {
        "vector_client": vector_client,
        "bm25_client": bm25_client,
        "metadata_client": metadata_client,
    }


@lru_cache(maxsize=1)
def get_ingestion_queue() -> IngestionEventQueue:
    return build_ingestion_queue()


@lru_cache(maxsize=1)
def get_object_store() -> ObjectStore:
    return build_object_store()


def _ingest_single_document(
    raw_doc: RawDocument,
    llm_gateway: LLMGateway,
    clients: dict[str, Any],
    add_summary: bool = False,
    object_store: Optional[ObjectStore] = None,
) -> tuple[int, str]:
    parsed = parse_document(raw_doc, llm_gateway=llm_gateway)
    if parsed is None or not parsed.text.strip():
        raise GuardrailViolationError(
            f"Unable to extract text content from uploaded file '{raw_doc.metadata.get('filename', raw_doc.doc_id)}'."
        )

    if object_store is not None:
        try:
            raw_bytes = raw_doc.content if isinstance(raw_doc.content, (bytes, bytearray)) else str(raw_doc.content).encode("utf-8")
            archive_uri = object_store.put_raw(
                tenant_id=raw_doc.tenant_id,
                doc_id=raw_doc.doc_id,
                content=bytes(raw_bytes),
                content_type=str(raw_doc.metadata.get("mime_type") or "application/octet-stream"),
                metadata={
                    "filename": raw_doc.metadata.get("filename"),
                    "subject": raw_doc.metadata.get("subject"),
                },
            )
            parsed_uri = object_store.put_parsed(
                tenant_id=raw_doc.tenant_id,
                doc_id=raw_doc.doc_id,
                text=parsed.text,
            )
            if archive_uri:
                parsed.metadata["archive_uri"] = archive_uri
            if parsed_uri:
                parsed.metadata["parsed_archive_uri"] = parsed_uri
        except Exception as exc:
            logger.warning(f"ObjectStore archival skipped for '{raw_doc.doc_id}': {exc}")

    chunks = [enrich_metadata(ch) for ch in semantic_chunk(parsed)]
    if not chunks:
        raise GuardrailViolationError("Document produced zero indexable chunks.")

    if add_summary:
        chunks = list(add_summaries(chunks, llm_gateway))

    embedding_client = llm_gateway.get_embedding_client()
    index_vectors(chunks, embedding_client, clients["vector_client"])

    if clients.get("bm25_client") is not None:
        index_bm25(chunks, clients["bm25_client"])

    if clients.get("metadata_client") is not None:
        index_metadata(chunks, clients["metadata_client"])

    doc_type = chunks[0].metadata.get("doc_type", "text")
    return len(chunks), str(doc_type)


@ingest_router.get("/supported-types")
async def supported_types():
    return {
        "extensions": sorted(SUPPORTED_EXTENSIONS),
        "max_upload_size_mb": global_config.max_upload_size_mb,
    }


@ingest_router.post("/upload", response_model=UploadResponse)
async def upload_document(
    file: UploadFile = File(...),
    subject: str = Form("general"),
    visibility: str = Form("tenant"),
    add_summary: bool = Form(False),
    async_ingest: bool = Form(False),
    tenant_id: Optional[str] = Form(None),
    auth: AuthContext = Depends(get_auth_context),
    _rate_limit=Depends(enforce_rate_limit),
    llm_gateway: LLMGateway = Depends(get_llm_gateway),
    clients: dict[str, Any] = Depends(get_ingest_clients),
    queue: IngestionEventQueue = Depends(get_ingestion_queue),
    object_store: ObjectStore = Depends(get_object_store),
):
    """
    Upload and index a document or image directly into the RAG platform.
    """
    raw_filename = Path(file.filename or "uploaded.txt").name
    ext = Path(raw_filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise GuardrailViolationError(
            f"Unsupported file extension '{ext or '(none)'}'. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    content = await file.read()
    if not content:
        raise GuardrailViolationError("Uploaded file is empty.")

    max_bytes = global_config.max_upload_size_mb * 1024 * 1024
    if len(content) > max_bytes:
        raise GuardrailViolationError(
            f"Uploaded file exceeds maximum allowed size of {global_config.max_upload_size_mb} MB."
        )

    resolved_tenant = auth.tenant_id if auth.auth_method == "jwt" else (tenant_id or auth.tenant_id)
    resolved_subject = _sanitize_segment(subject.lower(), "general")
    safe_filename = _sanitize_segment(raw_filename, f"upload{ext}")
    resolved_visibility = visibility if visibility in {"public", "tenant", "restricted"} else "tenant"

    mime_type = file.content_type or mimetypes.guess_type(raw_filename)[0] or "application/octet-stream"
    doc_id = f"{resolved_subject}/{safe_filename}"

    if async_ingest:
        safe_tenant_dir = _sanitize_segment(resolved_tenant, "default")
        staging_dir = Path(global_config.upload_staging_dir) / safe_tenant_dir / resolved_subject
        staging_dir.mkdir(parents=True, exist_ok=True)
        staged_path = staging_dir / safe_filename
        staged_path.write_bytes(content)

        event = DocumentChangeEvent(
            event_type="created",
            doc_id=doc_id,
            uri=str(staged_path),
            tenant_id=resolved_tenant,
            source="upload",
            version="v1",
            subject=resolved_subject,
            visibility=resolved_visibility,
            filename=raw_filename,
            uploaded_by=auth.user_id,
            add_summary=add_summary,
        )
        job_id = await run_in_threadpool(queue.enqueue, event)
        logger.info(
            f"Queued async upload '{doc_id}' for tenant='{resolved_tenant}' (job_id={job_id})"
        )
        return UploadResponse(
            status="queued",
            doc_id=doc_id,
            filename=raw_filename,
            subject=resolved_subject,
            tenant_id=resolved_tenant,
            doc_type=ext.lstrip(".") or "file",
            chunks_indexed=0,
            job_id=job_id,
            message=f"Queued '{raw_filename}' for async ingestion (job {job_id}).",
        )

    raw_doc = RawDocument(
        doc_id=doc_id,
        source="upload",
        uri=f"upload://{resolved_tenant}/{doc_id}",
        content=content,
        metadata={
            "ext": ext,
            "filename": raw_filename,
            "subject": resolved_subject,
            "mime_type": mime_type,
            "uploaded_by": auth.user_id,
        },
        version="v1",
        tenant_id=resolved_tenant,
        visibility=resolved_visibility,
    )

    chunks_indexed, doc_type = await run_in_threadpool(
        _ingest_single_document,
        raw_doc,
        llm_gateway,
        clients,
        add_summary,
        object_store,
    )

    logger.info(
        f"Uploaded & indexed '{doc_id}' ({doc_type}, {chunks_indexed} chunks) for tenant='{resolved_tenant}'"
    )

    return UploadResponse(
        status="indexed",
        doc_id=doc_id,
        filename=raw_filename,
        subject=resolved_subject,
        tenant_id=resolved_tenant,
        doc_type=doc_type,
        chunks_indexed=chunks_indexed,
        message=f"Indexed {chunks_indexed} chunk(s) from '{raw_filename}' under subject '{resolved_subject}'.",
    )


def _resolve_tenant(tenant_id: Optional[str], auth: AuthContext) -> str:
    if auth.auth_method == "jwt":
        return auth.tenant_id
    return tenant_id or auth.tenant_id


def _delete_document_across_stores(
    doc_id: str,
    tenant_id: str,
    clients: dict[str, Any],
) -> int:
    deleted = 0
    vector_client = clients.get("vector_client")
    if vector_client is not None and hasattr(vector_client, "delete_by_doc_id"):
        deleted = int(vector_client.delete_by_doc_id(doc_id=doc_id, tenant_id=tenant_id))

    bm25_client = clients.get("bm25_client")
    if bm25_client is not None and hasattr(bm25_client, "delete_by_doc_id"):
        bm25_client.delete_by_doc_id(doc_id=doc_id, tenant_id=tenant_id)

    metadata_client = clients.get("metadata_client")
    if metadata_client is not None and hasattr(metadata_client, "delete_by_doc_id"):
        metadata_client.delete_by_doc_id(doc_id=doc_id, tenant_id=tenant_id)

    return deleted


@ingest_router.get("/documents", response_model=DocumentListResponse)
async def list_indexed_documents(
    subject: Optional[str] = Query(default=None),
    tenant_id: Optional[str] = Query(default=None),
    limit: int = Query(default=200, ge=1, le=1000),
    auth: AuthContext = Depends(get_auth_context),
    _rate_limit=Depends(enforce_rate_limit),
    clients: dict[str, Any] = Depends(get_ingest_clients),
):
    """
    Lists indexed documents for the authenticated tenant (optionally filtered by subject).
    """
    resolved_tenant = _resolve_tenant(tenant_id, auth)
    resolved_subject = subject.strip().lower() if subject and subject.strip() else None

    vector_client = clients.get("vector_client")
    raw_docs = await run_in_threadpool(
        vector_client.list_documents,
        resolved_tenant,
        resolved_subject,
        limit,
    )
    docs = [IndexedDocumentSummary(**d) for d in raw_docs]
    return DocumentListResponse(
        tenant_id=resolved_tenant,
        subject=resolved_subject,
        total_documents=len(docs),
        documents=docs,
    )


@ingest_router.get("/documents/{doc_id:path}/download")
async def download_archived_document(
    doc_id: str,
    tenant_id: Optional[str] = Query(default=None),
    auth: AuthContext = Depends(get_auth_context),
    _rate_limit=Depends(enforce_rate_limit),
    object_store: ObjectStore = Depends(get_object_store),
):
    """Downloads the archived raw document bytes scoped to the authenticated tenant."""
    cleaned_doc_id = (doc_id or "").strip().lstrip("/")
    if not cleaned_doc_id:
        raise GuardrailViolationError("Document ID must not be empty.")

    resolved_tenant = _resolve_tenant(tenant_id, auth)
    result = await run_in_threadpool(object_store.get_raw, resolved_tenant, cleaned_doc_id)
    if result is None:
        raise HTTPException(
            status_code=404,
            detail=f"Archived document '{cleaned_doc_id}' not found for tenant '{resolved_tenant}'.",
        )

    data, meta = result
    content_type = str(meta.get("content_type") or "application/octet-stream")
    filename = str(meta.get("filename") or Path(cleaned_doc_id).name)
    return Response(
        content=data,
        media_type=content_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@ingest_router.delete("/documents/{doc_id:path}", response_model=DeleteDocumentResponse)
async def delete_indexed_document(
    doc_id: str,
    tenant_id: Optional[str] = Query(default=None),
    auth: AuthContext = Depends(get_auth_context),
    _rate_limit=Depends(enforce_rate_limit),
    clients: dict[str, Any] = Depends(get_ingest_clients),
    object_store: ObjectStore = Depends(get_object_store),
):
    """
    Deletes all indexed chunks belonging to (tenant_id, doc_id) across vector, BM25,
    metadata stores, and archived object storage.
    """
    cleaned_doc_id = (doc_id or "").strip().lstrip("/")
    if not cleaned_doc_id:
        raise GuardrailViolationError("Document ID must not be empty.")

    resolved_tenant = _resolve_tenant(tenant_id, auth)
    deleted_chunks = await run_in_threadpool(
        _delete_document_across_stores,
        cleaned_doc_id,
        resolved_tenant,
        clients,
    )
    await run_in_threadpool(object_store.delete_doc, resolved_tenant, cleaned_doc_id)
    logger.info(
        f"Deleted doc_id='{cleaned_doc_id}' ({deleted_chunks} chunk(s)) for tenant='{resolved_tenant}'"
    )
    return DeleteDocumentResponse(
        status="deleted",
        doc_id=cleaned_doc_id,
        tenant_id=resolved_tenant,
        deleted_chunks=deleted_chunks,
        message=(
            f"Deleted {deleted_chunks} chunk(s) for '{cleaned_doc_id}'."
            if deleted_chunks > 0
            else f"No chunks found for '{cleaned_doc_id}' in tenant '{resolved_tenant}'."
        ),
    )

"""
HTTP API request/response DTOs and authentication context schemas.
"""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field


class AuthContext(BaseModel):
    user_id: str = "anonymous"
    tenant_id: str = "default"
    groups: List[str] = Field(default_factory=list)
    auth_method: str = "none"  # "none" | "api_key" | "jwt"
    claims: Dict[str, Any] = Field(default_factory=dict)


class APIChatRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "query": "What is the Enterprise monthly price and uptime SLA?",
                "tenant_id": "default",
                "debug": True,
            }
        }
    )

    query: str
    session_id: Optional[str] = None
    tenant_id: Optional[str] = None
    user_id: Optional[str] = None
    user_groups: List[str] = Field(default_factory=list)
    filters: Optional[Dict[str, Any]] = None
    top_k: Optional[int] = Field(default=None, ge=1, le=50)
    debug: bool = False


class APIChatResponse(BaseModel):
    request_id: str
    session_id: Optional[str] = None
    answer: str
    confidence: float = 0.0
    sources: List[str] = Field(default_factory=list)
    citations: List[Dict[str, Any]] = Field(default_factory=list)
    debug: Dict[str, Any] = Field(default_factory=dict)


class FeedbackRequest(BaseModel):
    request_id: str
    feedback: int  # e.g., 1 or -1
    notes: Optional[str] = None


class UploadResponse(BaseModel):
    status: str = "indexed"  # "indexed" | "queued"
    doc_id: str
    filename: str
    subject: str
    tenant_id: str
    doc_type: str
    chunks_indexed: int
    job_id: Optional[str] = None
    message: str


class IndexedDocumentSummary(BaseModel):
    doc_id: str
    chunk_count: int
    filename: str
    title: str
    subject: str = "general"
    doc_type: str = "text"
    source: str = "unknown"
    visibility: str = "tenant"
    version: str = "v1"


class DocumentListResponse(BaseModel):
    tenant_id: str
    subject: Optional[str] = None
    total_documents: int
    documents: List[IndexedDocumentSummary] = Field(default_factory=list)


class DeleteDocumentResponse(BaseModel):
    status: str = "deleted"
    doc_id: str
    tenant_id: str
    deleted_chunks: int
    message: str


class URLIngestRequest(BaseModel):
    urls: List[str] = Field(min_length=1)
    subject: str = "web"
    visibility: str = "tenant"
    max_depth: int = Field(default=0, ge=0, le=2)
    max_pages: int = Field(default=10, ge=1, le=50)
    same_host_only: bool = True
    add_summary: bool = False
    tenant_id: Optional[str] = None


class APIIngestRequest(BaseModel):
    endpoint_url: str
    items_path: Optional[str] = None
    next_page_path: Optional[str] = None
    id_field: str = "id"
    title_field: str = "title"
    bearer_token: Optional[str] = None
    api_key: Optional[str] = None
    max_pages: int = Field(default=5, ge=1, le=25)
    subject: str = "api"
    visibility: str = "tenant"
    add_summary: bool = False
    tenant_id: Optional[str] = None


class BatchIngestResponse(BaseModel):
    status: str = "indexed"
    source: str
    tenant_id: str
    subject: str
    documents_indexed: int
    chunks_indexed: int
    doc_ids: List[str] = Field(default_factory=list)
    message: str


class AccessedChunkAudit(BaseModel):
    doc_id: str = ""
    chunk_id: str = ""
    source: str = ""
    page: Optional[int] = None
    score: Optional[float] = None


class AuditLogEntry(BaseModel):
    request_id: str
    timestamp: str
    tenant_id: str
    user_id: str
    query: str
    accessed_chunks: List[AccessedChunkAudit] = Field(default_factory=list)
    models_used: List[str] = Field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    total_latency_ms: Optional[float] = None
    user_feedback: Optional[int] = None


class AuditLogResponse(BaseModel):
    tenant_id: str
    total_entries: int
    entries: List[AuditLogEntry] = Field(default_factory=list)


class TenantUsageSummary(BaseModel):
    tenant_id: str
    total_requests: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    tokens_by_model: Dict[str, int] = Field(default_factory=dict)
    p50_latency_ms: Dict[str, float] = Field(default_factory=dict)
    p95_latency_ms: Dict[str, float] = Field(default_factory=dict)
    positive_feedback: int = 0
    negative_feedback: int = 0

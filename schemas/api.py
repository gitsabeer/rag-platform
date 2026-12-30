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
    status: str = "indexed"
    doc_id: str
    filename: str
    subject: str
    tenant_id: str
    doc_type: str
    chunks_indexed: int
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

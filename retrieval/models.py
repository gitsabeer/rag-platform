
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel

class RawDocument(BaseModel):
    doc_id: str
    source: str
    uri: str
    content: bytes | str
    metadata: Dict[str, Any] = {}
    version: str = "v1"
    tenant_id: str
    visible_to: List[str] = []          # user IDs / groups
    visibility: str = "tenant"          # "public" | "tenant" | "restricted"


class ParsedDocument(BaseModel):
    doc_id: str
    source: str
    uri: str
    text: str
    metadata: Dict[str, Any] = {}
    version: str = "v1"
    tenant_id: str
    visible_to: List[str] = []
    visibility: str = "tenant"


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    text: str
    metadata: Dict[str, Any] = {}
    order: int
    version: str = "v1"
    tenant_id: str
    visible_to: List[str] = []
    visibility: str = "tenant"

class RAGChunk(BaseModel):
    text: str
    doc_id: str
    tenant_id: str
    visibility: str
    visible_to: List[str] = []
    metadata: str
    order: int = 0
    version: str = "v1"



class RetrieveRequest(BaseModel):
    query: str
    tenant_id: Optional[str] = None
    user_id: Optional[str] = None
    user_groups: List[str] = []          # roles/groups
    filters: Dict[str, Any] | None = None
    top_k: int = 5
    vector_k: int = 20
    bm25_k: int = 20
    strategy: Literal["hybrid", "vector", "bm25"] = "hybrid"


class RetrievedChunk(BaseModel):
    chunk_id: str
    doc_id: str
    text: str
    metadata: Dict[str, Any]
    score: float
    source: str  # "vector" | "bm25" | "hybrid"


class RetrieveResult(BaseModel):
    query_used: str
    chunks: List[RetrievedChunk]
    debug: Dict[str, Any] = {}
    confidence: float


class FeedbackRequest(BaseModel):
    request_id: str
    feedback: int  # e.g., 1 or -1
    notes: str | None = None



class ChatMessage(BaseModel):
    role: str  # "system" | "user" | "assistant"
    content: str


class ChatRequest(BaseModel):
    messages: List[ChatMessage]
    model: Optional[str] = None
    temperature: float = 0.2
    max_tokens: Optional[int] = None
    metadata: Dict[str, Any] = {}


class TokenUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ChatResponse(BaseModel):
    content: str
    raw: Any
    model: str
    usage: Optional[TokenUsage] = None


class EmbeddingRequest(BaseModel):
    texts: List[str]
    model: Optional[str] = None
    metadata: Dict[str, Any] = {}


class EmbeddingResponse(BaseModel):
    embeddings: List[List[float]]
    model: str


class VisionRequest(BaseModel):
    image_bytes: bytes
    mime_type: str = "image/png"
    prompt: str
    model: Optional[str] = None
    temperature: float = 0.0
    max_tokens: Optional[int] = None
    metadata: Dict[str, Any] = {}


class VisionResponse(BaseModel):
    content: str
    raw: Any = None
    model: str

class RerankRequest(BaseModel):
    query: str
    chunks: List[RetrievedChunk]
    top_k: int = 5

class RerankResult(BaseModel):
    query_used: str
    chunks: List[RetrievedChunk]
    top_k_selected: int
    debug: Dict[str, Any] = {}

class SelfCheckResponse(BaseModel):
    is_grounded: bool = False
    reasoning: str = ""
    needs_rerun: bool = True
    confidence: float = 0.0

class SearchFilter(BaseModel):
    filters: Dict[str, Any] = {}

class Citation(BaseModel):
    chunk_id: str
    source: str
    page: int
    offset: int
